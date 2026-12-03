#!/usr/bin/env python3
"""Inference settings of a trained panoptic checkpoint, compared on the same forward passes (20 Oct).

Runs the model once per val sample, in order (online test mode), and decodes it once per setting: a
JSON dict merged into the instance head's test_cfg, whose 'pts' entry (23 Oct) is merged into the
trunk's test_cfg instead (padding, occupancy, ...). The first setting should be the trained one, as a
check. Each setting's panoptic metrics accumulate sample by sample, so full val needs no stored
predictions. --breakdown also counts, per setting, where the true objects at 0 s go
(tools/panoptic/error_breakdown.py: found, bloated, ...). --miou (27 Oct) also accumulates, per setting and horizon,
the mIoU and occupancy IoU of the panoptic output and the trunk's own mIoU (camera mask, as quick_eval.py), so a full-val
score needs neither val.py's stored predictions (killed for RAM beside trainings) nor a second pass. --save-dir DIR (28 Oct)
also writes the first setting's output, one <token>.npz per sample in val.py's --save-preds format, for the tools that
read a --pred-dir (forecast_misses.py, baselines.py ub). --save-trunk (30 Oct) writes the trunk's own forecast instead
(its decoding for the first setting: its voxels and classes, no IDs), as E0's val.py --save-preds, for a fine-tuned
trunk's forecast-miss split. --save-all (7 Nov) also writes setting k >= 1 to DIR_s<k>. --full-horizons (7 Nov) scores
only the samples with every forecast frame in their scene, PanoBench's sample set (eval_panoptic.py --full-horizons);
the model still runs on, and --save-dir still writes, every sample. A range a:b in place of N (7 Nov) runs samples a to
b - 1, to split val over GPUs (score the saved outputs with eval_panoptic.py). In online mode the loader skips a sample's
earlier frames and the trunk reads them from its cache of image features, so a range first runs the earlier samples of
a's scene, unscored and unsaved; its outputs then match a run from the start. --infos PKL (10 Nov) runs the samples of
another infos file in place of the config's val set (whole scenes, e.g. data/panobench/splits/infos_val_dev.pkl, the
scenes decode options are chosen on). --no-score (10 Nov) only saves: no metrics are accumulated (a third of a
sample's time with several settings); score the saved outputs with eval_panoptic.py. --patch MODULE (12 Nov) calls
MODULE.patch(model, cfg) on the built model, for offline checks that change what a setting decodes
(tools.panoptic.analysis.motion_oracle). Run from the repo root:
  python tools/panoptic/infer_sweep.py <config> <checkpoint> <N, a:b or all> [--breakdown] [--miou] [--full-horizons] [--infos PKL] [--no-score] [--patch MODULE] [--save-dir DIR [--save-trunk | --save-all]] '{}' '{"pts": {"padding": false}}' ...
"""
import contextlib
import copy
import importlib
import io
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint

sys.path.insert(0, '.')
sys.path.insert(0, 'tools/panoptic')
from mmdet3d.datasets import build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402
from error_breakdown import MISSES, frame_counts  # noqa: E402
from eval_panoptic import (KEYFRAME_DT, frame_targets, in_protocol, load_gt, pred_from_sparse,  # noqa: E402
                           sample_range, scene_start)
from panoptic_metrics import PanopticForecastEvaluator  # noqa: E402
from loaders.old_metrics import Metric_mIoU  # noqa: E402

GT_ROOT = 'data/nuscenes/occ3d_panoptic_tc'  # a config's pb_root (PanoBench, 3 Nov) replaces it


def save_sample(out_dir, token, results):
    """One sample's frames as <token>.npz in val.py's --save-preds format (eval_panoptic.py's --pred-dir)."""
    arrays = {}
    for k, r in enumerate(results):
        arrays[f'occ_loc_{k}'] = np.asarray(r['occ_loc']).astype(np.int16)
        arrays[f'sem_pred_{k}'] = np.asarray(r['sem_pred']).astype(np.uint8)
        if r.get('inst_pred') is not None:
            arrays[f'inst_pred_{k}'] = np.asarray(r['inst_pred']).astype(np.uint16)
    scores = results[0].get('inst_scores')
    if scores:
        arrays['score_ids'] = np.array(list(scores.keys()), dtype=np.int64)
        arrays['score_vals'] = np.array(list(scores.values()), dtype=np.float32)
    np.savez_compressed(os.path.join(out_dir, token + '.npz'), **arrays)


def main(argv):
    save_dir = None
    if '--save-dir' in argv:
        j = argv.index('--save-dir')
        save_dir = argv[j + 1]
        argv = argv[:j] + argv[j + 2:]
        os.makedirs(save_dir, exist_ok=True)
    infos_file = None
    if '--infos' in argv:
        j = argv.index('--infos')
        infos_file = argv[j + 1]
        argv = argv[:j] + argv[j + 2:]
    patch = None
    if '--patch' in argv:  # an analysis module's patch(model, cfg), applied to the built model (an oracle, ...)
        j = argv.index('--patch')
        patch = argv[j + 1]
        argv = argv[:j] + argv[j + 2:]
    no_score = '--no-score' in argv
    assert not no_score or save_dir, '--no-score needs --save-dir'
    breakdown, with_miou, save_trunk = '--breakdown' in argv, '--miou' in argv, '--save-trunk' in argv
    full_horizons, save_all = '--full-horizons' in argv, '--save-all' in argv
    assert not (save_all and (save_trunk or not save_dir)), '--save-all needs --save-dir and no --save-trunk'
    argv = [a for a in argv if a not in ('--breakdown', '--miou', '--save-trunk', '--full-horizons', '--save-all',
                                         '--no-score')]
    config, checkpoint, num = argv[:3]
    settings = [json.loads(s) for s in argv[3:]] or [{}]
    importlib.import_module('models')
    importlib.import_module('loaders')
    cfg = Config.fromfile(config)
    if infos_file:
        cfg.data.val.ann_file = infos_file
    model = build_model(cfg.model)
    load_checkpoint(model, checkpoint, map_location='cpu', strict=True)
    model.cuda().eval()
    if patch:
        importlib.import_module(patch).patch(model, cfg)
    head, trunk = model.instances(), model.pts_bbox_head
    predict, base = head.predict, dict(head.test_cfg)
    get_occ, trunk_base = trunk.get_occ, dict(trunk.test_cfg)
    occupied, captured = [], []

    def get_occ_all(pred_dicts, img_metas, rescale=False):
        """The trunk's decoding once per setting; the model goes on with the first."""
        occupied.clear()
        done = {}  # one decoding per distinct trunk setting
        for s in settings:
            key = json.dumps(s.get('pts', {}), sort_keys=True)
            if key not in done:
                trunk.test_cfg = {**trunk_base, **s.get('pts', {})}
                done[key] = get_occ(pred_dicts, img_metas, rescale)
            occupied.append(done[key])
        trunk.test_cfg = trunk_base
        return copy.deepcopy(occupied[0])   # the model may refine its copy in place (VoxelMaskHead)

    # a voxel refiner (models/panoptic/voxel_refiner.py) refines each setting's output with that setting's 'refine' options
    # (a head on the refined voxels, needs_refined, keeps the model's refiner: each setting's copy is refined before it)
    refiner = getattr(model, 'voxel_refiner', None)
    on_refined = getattr(head, 'needs_refined', False)
    if refiner is not None and not on_refined:
        model.voxel_refiner = None
        refine_base = dict(refiner.test_cfg)

    def predict_all(outs, results, steps, **kw):
        """The head's predict once per setting, on that setting's trunk decoding."""
        captured.clear()
        for s, occ in zip(settings, occupied):
            head.test_cfg = {**base, **{k: v for k, v in s.items() if k not in ('pts', 'refine')}}
            occ = copy.deepcopy(occ)
            for r in occ:
                r['sem_pred_trunk'] = r['sem_pred'].copy()
            if on_refined:
                if getattr(model, 'canvas_stage', None) is not None:  # this setting's canvas_arm (design 6's test)
                    outs['refined'] = model.refined_for(outs)
                occ = refiner.refine_occupancy(occ, outs['refined'])
            res = predict(outs, occ, steps, **kw)
            if refiner is not None and not on_refined:
                refiner.test_cfg = {**refine_base, **s.get('refine', {})}
                res = refiner.refine(outs, res)
            captured.append(res)
        head.test_cfg = base
        if refiner is not None and not on_refined:
            refiner.test_cfg = refine_base
        return captured[0]

    trunk.get_occ, head.predict = get_occ_all, predict_all
    ds = build_dataset(cfg.data.val)
    infos = [dict(scene_name=i['scene_name'], token=i['token']) for i in ds.data_infos]
    steps = cfg.future_frames
    lo, n = sample_range(num, len(ds))
    evs = [PanopticForecastEvaluator() for _ in settings]
    mets = [[dict(sem=Metric_mIoU(use_image_mask=True), occ=Metric_mIoU(num_classes=2, use_image_mask=True),
                  trunk=Metric_mIoU(use_image_mask=True)) for _ in steps] for _ in settings]
    counts = [Counter() for _ in settings]
    if save_all:
        for k in range(1, len(settings)):
            os.makedirs(f'{save_dir}_s{k}', exist_ok=True)
    first = scene_start(infos, lo)  # the trunk's cache needs the scene's earlier frames
    if first < lo:
        print(f'from sample {first}, the start of sample {lo}\'s scene (unscored)', flush=True)
    t0, scored = time.time(), 0
    for i in range(first, n):
        if i > lo and i % 500 == 0:
            print(f'{i}/{n} samples, {time.time() - t0:.0f}s', flush=True)
        data = scatter(collate([ds[i]], samples_per_gpu=1), [0])[0]
        model.sample_token = infos[i]['token']  # for a --patch that looks the sample up (the metas hold no token)
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        if i < lo:
            continue  # filling the trunk's cache
        if save_dir:
            save_sample(save_dir, infos[i]['token'], [dict(occ_loc=r['occ_loc'], sem_pred=r['sem_pred'])
                                                      for r in occupied[0]] if save_trunk else captured[0])
            if save_all:
                for k in range(1, len(settings)):
                    save_sample(f'{save_dir}_s{k}', infos[i]['token'], captured[k])
        if no_score:
            continue
        targets = frame_targets(infos, i, steps)
        if full_horizons and not in_protocol(infos, i, steps):
            continue   # not in PanoBench's sample set
        scored += 1
        gts = [load_gt(cfg.get('pb_root', GT_ROOT), infos[j]) for _, j in targets]
        if with_miou:
            lidar = [np.load(f'{GT_ROOT}/{infos[j]["scene_name"]}/{infos[j]["token"]}/labels.npz')['mask_lidar'].astype(bool)
                     for _, j in targets]
        for ev, cnt, results, met in zip(evs, counts, captured, mets):
            preds = [pred_from_sparse(results[k]) for k, _ in targets]
            if with_miou:
                for (k, _), p, g, ml in zip(targets, preds, gts, lidar):
                    masks = g[0], ml, g[2]
                    met[k]['sem'].add_batch(p[0].astype(np.uint8), *masks)
                    met[k]['occ'].add_batch(p[0].astype(np.uint8), *masks)
                    r = results[k]
                    trunk_sem = pred_from_sparse(dict(occ_loc=r['occ_loc'], sem_pred=r.get('sem_pred_trunk', r['sem_pred'])))[0]
                    met[k]['trunk'].add_batch(trunk_sem.astype(np.uint8), *masks)
            ev.add_sequence([p[0] for p in preds], [p[1] for p in preds], [g[0] for g in gts], [g[1] for g in gts],
                            valid=[g[2] for g in gts], horizons=[steps[k] * KEYFRAME_DT for k, _ in targets],
                            pred_scores=[p[2] for p in preds])
            if breakdown and targets:
                cnt.update(kind for (_, kind), m in frame_counts(preds[0][0], preds[0][1], *gts[0]).items()
                           for _ in range(m))
    if no_score:
        print(f'saved {n - lo} samples ({lo} to {n - 1}), {time.time() - t0:.0f}s', flush=True)
        return
    print(f'scored {scored} of {n - lo} samples ({lo} to {n - 1})' + (" (every forecast frame in the scene: PanoBench's set)" if full_horizons else ''))
    for s, ev, cnt, met in zip(settings, evs, counts, mets):
        r = ev.compute()
        h = r['per_horizon']
        line = (f'RESULT {json.dumps(s)}: object PQ ' + ' / '.join(f'{100 * h[k]["PQ_th"]:.1f}' for k in h)
                + ' | RQ ' + ' / '.join(f'{100 * h[k]["RQ_th"]:.1f}' for k in h)
                + ' | AP ' + ' / '.join(f'{100 * h[k]["AP"]:.1f}' for k in h)
                + f' | stuff PQ {100 * h[0.0]["PQ_st"]:.1f} | VPQ {100 * r["VPQ"]:.1f}'
                + f' | ID switches {r["id_switches"]} ({100 * r["id_switch_rate"]:.1f}%)')
        if 'OccSTQ' in r:   # 6 Nov: the gate's second metric
            line += f' | OccSTQ {100 * r["OccSTQ"]:.1f} (AQ {100 * r["OccAQ"]:.1f}, SQ {100 * r["OccSQ"]:.1f})'
        if breakdown:
            total = sum(cnt[k] for k in ('forecast', 'found') + MISSES)
            line += ' | 0 s objects: ' + ', '.join(f'{k} {100 * cnt[k] / max(total, 1):.1f}%'
                                                   for k in ('found', 'bloated', 'partial', 'unclaimed', 'split'))
            line += f'; false positives on / off {100 * cnt["on"] / max(total, 1):.1f} / {100 * cnt["off"] / max(total, 1):.1f}'
        if with_miou:
            with contextlib.redirect_stdout(io.StringIO()):   # count_miou prints a table per call
                scores = [(m['sem'].count_miou(), m['occ'].count_miou(), m['trunk'].count_miou()) for m in met]
            line += (' | mIoU ' + ' / '.join(f'{a:.1f}' for a, _, _ in scores) + ' | IoU ' + ' / '.join(f'{b:.1f}' for _, b, _ in scores)
                     + ' | trunk mIoU ' + ' / '.join(f'{c:.1f}' for _, _, c in scores))
        print(line, flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])

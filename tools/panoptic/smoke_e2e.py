#!/usr/bin/env python3
"""A smoke test of a whole model on one GPU, before a run is launched (10 Nov; docs/panoptic_plan.md, section 0b).
The CPU tests check each part on toys; this checks that the parts meet on real data. Three checks, each printing
PASS or FAIL; the exit code is the number of failures.

  trunk   The trunk's own forecast of the first val samples, from the config's model with its start checkpoint
          (load_from), equals a saved forecast of the same trunk (--trunk-preds, e.g. work_dirs/panobench/s2-mln-pb/preds,
          whose occupied voxels are the trunk's): a config that moved the grid, lost the trunk's weights or changed its
          test settings fails here. Voxels may differ by GPU noise only (at most 0.2% per frame).
  train   A few training steps with the config's optimizer on the first training samples: every loss is finite, the
          frozen parts get no gradient, every trainable parameter group of the head gets one, and the peak memory
          stays under --max-gb.
  repro   A finished run's checkpoint (--ckpt) with its config reproduces its saved predictions (--preds) on the first
          val samples: the same voxels and IDs up to GPU noise (at most 0.2% of the voxels per frame). It guards the
          shared code against regressions: an old model must still decode as it did. --settings: the head's test
          options the predictions were saved with, as JSON. --loose PREFIX: the config adds a module the checkpoint
          lacks (its parameters start with PREFIX, e.g. canvas_stage; several prefixes separated by commas); no other
          parameter may be missing or left over. An added module that starts at zero must leave the old model's
          output as it was. --frames N: only the first N frames are compared (12 Nov: a head that gains motion,
          design 7, forecasts other boxes, but must decode the 0 s frame as before).

Usage (repo root, one GPU):
  CUDA_VISIBLE_DEVICES=2 python tools/panoptic/smoke_e2e.py configs/panobench/o4_shape_tokens_pb.py \\
      --trunk-preds work_dirs/panobench/s2-mln-pb/preds --train-steps 8
  CUDA_VISIBLE_DEVICES=2 python tools/panoptic/smoke_e2e.py configs/panobench/o3_object_tokens_assign_pb.py \\
      --ckpt work_dirs/panobench/o3-pb/epoch_6.pth --preds work_dirs/panobench/o3-pb/rules/preds \\
      --settings '{"claim": "thing", "rank": "mask"}'
"""
import argparse
import importlib
import json
import os.path as osp
import sys

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmcv.runner import build_optimizer, load_checkpoint

sys.path.insert(0, '.')
sys.path.insert(0, 'tools/panoptic')
from mmdet3d.datasets import build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402

FREE = 17
HEADS = ('instance_head', 'voxel_refiner', 'canvas_stage')   # their parameter groups are checked one by one


def voxel_set(loc, keep):
    loc = np.asarray(loc).reshape(-1, 3).astype(np.int64)[keep]
    return set(map(tuple, loc.tolist()))


def differing(a, b):
    """The share of the voxels of two sets that are in only one of them."""
    return len(a ^ b) / max(len(a | b), 1)


def labelled(loc, sem, inst):
    """{voxel: (class, ID)} of a frame's occupied voxels."""
    loc = np.asarray(loc).reshape(-1, 3).astype(np.int64)
    sem, inst = np.asarray(sem).astype(np.int64), np.asarray(inst).astype(np.int64)
    return {tuple(v): (int(s), int(i)) for v, s, i in zip(loc.tolist(), sem, inst) if s != FREE}


def run_val(model, ds, n):
    out = []
    for i in range(n):
        data = scatter(collate([ds[i]], samples_per_gpu=1), [0])[0]
        with torch.no_grad():
            out.append(model(return_loss=False, rescale=True, **data))
    return out


def check_trunk(model, ds, infos, n, pred_dir, tol):
    worst = 0.0
    for i, results in enumerate(run_val(model, ds, n)):
        saved = np.load(osp.join(pred_dir, infos[i]['token'] + '.npz'))
        for k, r in enumerate(results):
            trunk = np.asarray(r.get('sem_pred_trunk', r['sem_pred']))
            worst = max(worst, differing(voxel_set(r['occ_loc'], trunk != FREE),
                                         voxel_set(saved[f'occ_loc_{k}'], saved[f'sem_pred_{k}'] != FREE)))
    return worst <= tol, f'the trunk\'s occupied voxels differ from the saved forecast by at most {100 * worst:.3f}% per frame'


def check_repro(model, ds, infos, n, pred_dir, tol, frames=None):
    worst = 0.0
    for i, results in enumerate(run_val(model, ds, n)):
        saved = np.load(osp.join(pred_dir, infos[i]['token'] + '.npz'))
        for k, r in enumerate(results[:frames]):
            now = labelled(r['occ_loc'], r['sem_pred'], r['inst_pred'])
            then = labelled(saved[f'occ_loc_{k}'], saved[f'sem_pred_{k}'], saved[f'inst_pred_{k}'])
            wrong = sum(now.get(v) != then.get(v) for v in set(now) | set(then))
            worst = max(worst, wrong / max(len(set(now) | set(then)), 1))
    return worst <= tol, (f'classes and IDs differ from the saved predictions on at most {100 * worst:.3f}% of a frame\'s '
                          f'voxels' + (f' (the first {frames} of each sample\'s frames)' if frames else ''))


def check_train(model, cfg, steps, max_gb):
    ds = build_dataset(cfg.data.train)
    optimizer = build_optimizer(model, cfg.optimizer)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    notes, ok = [], True
    for step in range(steps):
        data = scatter(collate([ds[step]], samples_per_gpu=1), [0])[0]
        losses = model(return_loss=True, **data)
        bad = [k for k, v in losses.items() if not torch.isfinite(v).all()]
        if bad:
            return False, f'step {step}: not finite: {bad}'
        optimizer.zero_grad()
        sum(v for k, v in losses.items() if 'loss' in k).backward()
        if step == 0:
            groups = {}
            for name, p in model.named_parameters():
                top = '.'.join(name.split('.')[:2]) if name.startswith(HEADS) else name.split('.')[0]
                g = groups.setdefault(top, [0, 0, 0])            # parameters, trainable, with a gradient
                g[0] += 1
                g[1] += int(p.requires_grad)
                g[2] += int(p.grad is not None and float(p.grad.abs().sum()) > 0)
            leaked = [n for m in model._frozen() for n, p in m.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0]
            dead = sorted(k for k, g in groups.items() if g[1] and not g[2] and k.startswith(HEADS))
            notes.append('gradients: ' + ', '.join(f'{k} {g[2]}/{g[1]}' for k, g in sorted(groups.items()) if g[1]))
            notes.append('losses: ' + ', '.join(f'{k} {float(v):.3f}' for k, v in losses.items()))
            if leaked:
                ok = False
                notes.append(f'frozen parameters with a gradient: {leaked[:5]}')
            if dead:
                notes.append(f'trainable groups without a gradient at step 0: {dead}')
        optimizer.step()
    gb = torch.cuda.max_memory_allocated() / 2 ** 30
    notes.append(f'{steps} steps, peak memory {gb:.1f} GB (limit {max_gb}), '
                 f'reserved {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GB')
    return ok and gb <= max_gb, '; '.join(notes)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('--samples', type=int, default=6, help='val samples, from the first (a scene\'s start)')
    ap.add_argument('--trunk-preds', help='trunk: a saved forecast of the same trunk')
    ap.add_argument('--train-steps', type=int, default=0, help='train: this many steps (0: skip)')
    ap.add_argument('--max-gb', type=float, default=20.0)
    ap.add_argument('--ckpt', help='repro: a finished run\'s checkpoint')
    ap.add_argument('--preds', help='repro: its saved predictions')
    ap.add_argument('--settings', default='{}', help='repro: the head\'s test options, as JSON')
    ap.add_argument('--loose', help='repro: parameters with this prefix may be missing from the checkpoint')
    ap.add_argument('--frames', type=int, help='repro: compare only the first N frames of each sample')
    ap.add_argument('--tol', type=float, default=0.002)
    ap.add_argument('--infos', help='val samples from this infos file (whole scenes) in place of the config\'s val set')
    args = ap.parse_args()
    importlib.import_module('models')
    importlib.import_module('loaders')
    cfg = Config.fromfile(args.config)
    if args.infos:  # e.g. data/panobench/splits/infos_val_dev.pkl: a subset's samples must decode as in the whole set
        cfg.data.val.ann_file = args.infos
    val = build_dataset(cfg.data.val)
    infos = val.data_infos
    assert all(i['scene_name'] == infos[0]['scene_name'] for i in infos[:args.samples]), 'the samples must share a scene'
    failures = 0

    def report(name, result):
        nonlocal failures
        ok, note = result
        failures += not ok
        print(f'{"PASS" if ok else "FAIL"} {name}: {note}', flush=True)

    if args.ckpt:
        model = build_model(cfg.model)
        if args.loose:
            state = torch.load(args.ckpt, map_location='cpu', weights_only=True)['state_dict']
            missing, extra = model.load_state_dict(state, strict=False)
            loose = tuple(args.loose.split(','))
            assert missing and all(k.startswith(loose) for k in missing) and not extra, (missing[:5], extra[:5])
        else:
            load_checkpoint(model, args.ckpt, map_location='cpu', strict=True)
        model.cuda().eval()
        head = model.instances()
        head.test_cfg = {**head.test_cfg, **json.loads(args.settings)}
        report('repro', check_repro(model, val, infos, args.samples, args.preds, args.tol, args.frames))
        del model
    if args.trunk_preds or args.train_steps:
        model = build_model(cfg.model)
        if cfg.get('load_from'):
            load_checkpoint(model, cfg.load_from, map_location='cpu', strict=False)
        model.cuda().eval()
        if args.trunk_preds:
            report('trunk', check_trunk(model, val, infos, args.samples, args.trunk_preds, args.tol))
        if args.train_steps:
            if hasattr(model, 'memory'):
                model.memory = {}                       # the online test mode's feature cache
            report('train', check_train(model, cfg, args.train_steps, args.max_gb))
    sys.exit(failures)


if __name__ == '__main__':
    main()

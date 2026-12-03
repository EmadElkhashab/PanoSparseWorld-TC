#!/usr/bin/env python3
"""Detection quality of the object tokens (design 3, models/panoptic/object_token_head.py; milestone 1's gate is
mAP >= 0.30 at 0 s; 2 Nov).

Runs a checkpoint over the first N val samples in order (as infer_sweep.py) and scores the tokens' 0 s boxes
(results[0]['obj_boxes']) against tools/panoptic/gen_object_targets.py's boxes as nuScenes' detection mAP does: per
class, the predictions ranked by score each take the nearest unmatched true box within 0.5 / 1 / 2 / 4 m (BEV centre
distance), the precision is interpolated at 101 recall levels, and AP averages the precision above 0.1 over the recall
above 0.1. True boxes need a LiDAR or radar point (nuScenes' filter); true and predicted boxes count within the class's
nuScenes range, cut to the 40 m grid. Everything is in the ego frame rather than the global one, which keeps the
distances. Also: the mean centre error of the true positives at 2 m (mATE), and for those, the forecast centres' mean
error at each future frame against the same object's box there (moved into the current ego frame). For a head with
following layers (design 5) the boxes are the corrected ones, and the decoder's own are scored after them.

  python tools/panoptic/eval_boxes.py <config> <checkpoint> <N or all> [--save PREDS.pkl] [--infos INFOS.pkl]
"""
import importlib
import os.path as osp
import pickle
import sys
import time

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint

sys.path.insert(0, '.')
from mmdet3d.datasets import build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402

GT_ROOT = 'data/nuscenes/occ3d_panoptic_tc'
NAMES = {1: 'barrier', 2: 'bicycle', 3: 'bus', 4: 'car', 5: 'construction_vehicle', 6: 'motorcycle', 7: 'pedestrian',
         8: 'traffic_cone', 9: 'trailer', 10: 'truck'}
RANGE = {1: 30, 2: 40, 3: 50, 4: 50, 5: 50, 6: 40, 7: 40, 8: 30, 9: 50, 10: 50}  # nuScenes' class ranges (m)
THRESHOLDS = (0.5, 1.0, 2.0, 4.0)
GRID = 40.0


def in_range(xy, cls):
    """Boxes [n, 2] of classes [n] within their class's range and the grid."""
    r = np.array([RANGE[int(c)] for c in cls]) if len(cls) else np.zeros(0)
    return (np.linalg.norm(xy, axis=1) < r) & (np.abs(xy) < GRID).all(1)


def load_boxes(scene, token):
    return dict(np.load(osp.join(GT_ROOT, scene, token, 'boxes.npz')))


def average_precision(preds, gts, thr, min_recall=0.1, min_precision=0.1):
    """nuScenes' accumulate and calc_ap for one class: preds [(sample, score, xy)], gts {sample: [n, 2]}. Also the
    matches (pred index, sample, true box index, distance)."""
    n_gt = sum(len(g) for g in gts.values())
    if not n_gt:
        return None, []
    order = sorted(range(len(preds)), key=lambda k: -preds[k][1])
    taken = {s: np.zeros(len(g), bool) for s, g in gts.items()}
    tp, matches = [], []
    for k in order:
        s, _, xy = preds[k]
        g = gts.get(s)
        if g is None or not len(g):
            tp.append(0)
            continue
        d = np.linalg.norm(g - xy, axis=1)
        d[taken[s]] = np.inf
        j = int(np.argmin(d))
        hit = d[j] < thr
        tp.append(int(hit))
        if hit:
            taken[s][j] = True
            matches.append((k, s, j, float(d[j])))
    if not tp:
        return 0.0, matches
    tp = np.cumsum(tp).astype(float)
    fp = np.arange(1, len(tp) + 1) - tp
    prec = np.interp(np.linspace(0, 1, 101), tp / n_gt, tp / (tp + fp), right=0)
    prec = prec[round(100 * min_recall) + 1:] - min_precision
    return float(np.mean(np.clip(prec, 0, None))) / (1 - min_precision), matches


def score(preds, gts, futs, steps):
    """mAP, mATE and the forecast centres' errors from each sample's predicted boxes (predict's obj_boxes and fut2cur),
    true boxes at 0 s (boxes.npz) and true boxes at each future frame. Returns the per-class lines, the classes' mean
    APs, the true positives' centre distances at 2 m (mATE is their mean) and, per future frame, the distances between
    the forecast centres and the same objects' true centres moved into the current ego frame."""
    n = len(preds)
    lines, aps, ate, fut_err = [], [], [], [[] for _ in steps[1:]]
    for c in NAMES:
        cp, cg = [], {}
        for i in range(n):
            b, g = preds[i]['boxes'], gts[i]
            keep = (b['classes'] == c) & in_range(b['centres'][:, :2], b['classes'])
            cp += [(i, float(s), xy, k) for s, xy, k in zip(b['scores'][keep], b['centres'][keep, :2],
                                                             np.nonzero(keep)[0])]
            gk = (g['classes'] == c) & (g['num_pts'] >= 1) & in_range(g['centres'][:, :2], g['classes'])
            cg[i] = (g['centres'][gk, :2], np.nonzero(gk)[0])
        res = [average_precision([p[:3] for p in cp], {i: v[0] for i, v in cg.items()}, thr) for thr in THRESHOLDS]
        if res[0][0] is None:
            continue
        ap = [r[0] for r in res]
        aps.append(np.mean(ap))
        for k, i, j, d in res[2][1]:                                  # true positives at 2 m
            ate.append(d)
            b, g = preds[i]['boxes'], gts[i]
            tok, gid = cp[k][3], g['ids'][cg[i][1][j]]
            for s, fb in enumerate(futs[i]):
                hit = np.nonzero(fb['ids'] == gid)[0]
                if not len(hit):
                    continue
                m = preds[i]['fut2cur'][s + 1]
                true = fb['centres'][hit[0]] @ m[:3, :3].T + m[:3, 3]
                fut_err[s].append(float(np.linalg.norm(b['future_centres'][tok, s, :2] - true[:2])))
        lines.append(f'{NAMES[c]:22s} AP ' + ' / '.join(f'{100 * a:.1f}' for a in ap) + f'  mean {100 * np.mean(ap):.1f}')
    return lines, aps, ate, fut_err


RAW = ('centres', 'yaw', 'future_centres', 'future_yaw')


def raw_boxes(preds):
    """The predictions with the decoder's own boxes (raw_centres, ...; a head with following layers, design 5, saves
    them beside the corrected ones) in place of the corrected ones, or None if there are none."""
    if not preds or 'raw_centres' not in preds[0]['boxes']:
        return None
    return [dict(p, boxes={**p['boxes'], **{k: p['boxes']['raw_' + k] for k in RAW}}) for p in preds]


def summary(aps, ate, fut_err, n, steps):
    return (f'mAP {100 * np.mean(aps):.1f} over {len(aps)} classes, {n} samples | mATE {np.mean(ate):.2f} m '
            f'({len(ate)} true positives at 2 m) | future centre error ' +
            ' / '.join(f'{np.mean(e):.2f}' if e else '-' for e in fut_err) + ' m at ' +
            ' / '.join(f'{s / 2:g} s' for s in steps[1:]))


def main(argv):
    save = None
    if '--save' in argv:
        j = argv.index('--save')
        save, argv = argv[j + 1], argv[:j] + argv[j + 2:]
    infos_file = None
    if '--infos' in argv:  # the samples of another infos file (whole scenes), as infer_sweep.py's --infos
        j = argv.index('--infos')
        infos_file, argv = argv[j + 1], argv[:j] + argv[j + 2:]
    config, checkpoint, num = argv[:3]
    importlib.import_module('models')
    importlib.import_module('loaders')
    cfg = Config.fromfile(config)
    if infos_file:
        cfg.data.val.ann_file = infos_file
    model = build_model(cfg.model)
    load_checkpoint(model, checkpoint, map_location='cpu', strict=False)
    model.cuda().eval()
    head = model.instances()
    captured, predict = [], head.predict

    def capture(outs, results, steps, **kw):
        res = predict(outs, results, steps, **kw)
        captured.append(res[0]['obj_boxes'])
        return res

    head.predict = capture
    ds = build_dataset(cfg.data.val)
    infos = ds.data_infos
    index = {info['token']: i for i, info in enumerate(infos)}
    steps = list(cfg.future_frames)
    n = len(ds) if num == 'all' else min(int(num), len(ds))
    preds, t0 = [], time.time()
    for i in range(n):
        data = scatter(collate([ds[i]], samples_per_gpu=1), [0])[0]
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        fut2cur = [np.asarray(m[0].cpu() if torch.is_tensor(m) else m[0]) for m in data['fut2cur'][0]] \
            if isinstance(data['fut2cur'][0], (list, tuple)) else [np.asarray(m.cpu())[0] for m in data['fut2cur']]
        preds.append(dict(token=infos[i]['token'], boxes=captured.pop(), fut2cur=fut2cur))
        if (i + 1) % 500 == 0:
            print(f'{i + 1}/{n} samples, {time.time() - t0:.0f}s', flush=True)
    if save:
        with open(save, 'wb') as f:
            pickle.dump(preds, f)

    # the true boxes per sample at 0 s, and at each future frame (the loader's frame chain: steps keyframes ahead,
    # the last keyframe repeated at a scene's end)
    gts, futs = [], []
    for i in range(n):
        info = infos[i]
        chain, j = [], i
        for k in range(1, steps[-1] + 1):
            nxt = infos[j].get('next', '')
            j = index.get(nxt, j) if nxt else j
            if k in steps:
                chain.append(load_boxes(infos[j]['scene_name'], infos[j]['token']))
        gts.append(load_boxes(info['scene_name'], info['token']))
        futs.append(chain)

    lines, aps, ate, fut_err = score(preds, gts, futs, steps)
    print('\n'.join(lines))
    print(summary(aps, ate, fut_err, n, steps))
    raw = raw_boxes(preds)
    if raw is not None:  # design 5's stop rule: the corrected boxes against the decoder's, on the same samples
        _, aps_r, ate_r, fut_r = score(raw, gts, futs, steps)
        print("the decoder's boxes, before the following layers: " + summary(aps_r, ate_r, fut_r, n, steps))
        cut = 100 * (1 - np.mean(ate) / np.mean(ate_r))
        print(f'FOLLOW mATE {np.mean(ate_r):.3f} -> {np.mean(ate):.3f} m ({cut:+.1f}% cut)')


if __name__ == '__main__':
    main(sys.argv[1:])

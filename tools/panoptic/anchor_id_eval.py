#!/usr/bin/env python3
"""Anchors as instances, without training (19 Oct): two ways to give the frozen trunk's own
voxels instance IDs straight from its anchors, written in the --pred-dir format of
eval_panoptic.py.

Each anchor takes one class, the majority of its confident points' classes, and every occupied
voxel takes the anchor most of its points come from. Stuff anchors keep the trunk's per-point
classes (one class for them cost stuff PQ 23 -> 14 on 20 samples: boundaries such as sidewalk and
terrain flip). The voxels of a thing anchor take its class and an ID:
- index:  the anchor's index + 1, the same index in every frame (identity by index, variant A);
- oracle: the true object most of the anchor's points fall on (perfect grouping of anchors,
          the ceiling of any per-anchor embedding, variant B).

Runs the frozen model on consecutive val samples (online test mode).
Usage: python tools/panoptic/anchor_id_eval.py --out work_dirs/anchor-ids
then:  python tools/panoptic/eval_panoptic.py --pred-dir work_dirs/anchor-ids/index/preds --workers 16
"""
import argparse
import importlib
import os
import os.path as osp
import sys

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint

sys.path.insert(0, '.')
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_panoptic import frame_targets  # noqa: E402

PC_MIN, VOXEL, GRID = np.array([-40.0, -40.0, -1.0]), 0.4, np.array([200, 200, 16])
THINGS = np.arange(1, 11)  # Occ3D classes 1-10 get instance IDs


def anchor_ids(occ_loc, sem_pred, points, scores, ok, gt_inst):
    """One frame: class and IDs of the trunk's voxels from its anchors. points [A, P, 3] in
    metres, scores [A, P, C] (sigmoid), ok [A, P] the trunk's own point filter."""
    A, P, C = scores.shape
    cls = scores.argmax(-1)
    anchor_cls = np.array([np.bincount(cls[a][ok[a]], minlength=C).argmax() if ok[a].any() else 0 for a in range(A)])
    vox = np.floor((points.reshape(-1, 3) - PC_MIN) / VOXEL).astype(np.int64)
    keep = ok.reshape(-1) & np.all((vox >= 0) & (vox < GRID), axis=1)
    anchor = np.repeat(np.arange(A), P)[keep]
    lin = np.ravel_multi_index(tuple(vox[keep].T), GRID)
    # the true object each anchor's points mostly fall on (0 = none)
    gt = gt_inst.reshape(-1)[lin]
    pairs, counts = np.unique(np.stack([anchor[gt > 0], gt[gt > 0]]), axis=1, return_counts=True)
    anchor_gt = np.zeros(A, np.int64)
    best = np.zeros(A, np.int64)
    for (a, g), c in zip(pairs.T.tolist(), counts.tolist()):
        if c > best[a]:
            best[a], anchor_gt[a] = c, g
    # the anchor most of each voxel's points come from
    pairs, counts = np.unique(np.stack([lin, anchor]), axis=1, return_counts=True)
    order = np.lexsort((-counts, pairs[0]))
    first = np.unique(pairs[0][order], return_index=True)[1]
    voxel_anchor = dict(zip(pairs[0][order][first].tolist(), pairs[1][order][first].tolist()))
    occ_lin = np.ravel_multi_index(tuple(occ_loc.T), GRID)
    va = np.array([voxel_anchor.get(v, -1) for v in occ_lin.tolist()])
    # stuff anchors keep the trunk's per-point classes; a thing anchor gives all its voxels its one class
    thing = (va >= 0) & np.isin(anchor_cls[np.maximum(va, 0)], THINGS)
    sem = sem_pred.copy()
    sem[thing] = anchor_cls[va[thing]]
    by_index = np.where(thing, va + 1, 0)
    by_oracle = np.where(thing, anchor_gt[np.maximum(va, 0)], 0)
    conf = np.where(ok, scores.max(-1), 0).sum(1) / np.maximum(ok.sum(1), 1)   # mean confident score per anchor
    return sem, by_index, by_oracle, conf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default='configs/sw-tc.py')
    ap.add_argument('--weights', default='configs/sw-tc-small.pth')
    ap.add_argument('--gt-root', default='data/nuscenes/occ3d_panoptic_tc')
    ap.add_argument('--out', default='work_dirs/anchor-ids')
    ap.add_argument('--num', type=int, default=None, help='first N val samples, in order (default: all)')
    ap.add_argument('--ctr-dist-thr', type=float, default=3.0)
    args = ap.parse_args(argv)

    importlib.import_module('models')
    importlib.import_module('loaders')
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model

    cfg = Config.fromfile(args.config)
    model = build_model(cfg.model)
    load_checkpoint(model, args.weights, map_location='cpu')
    model.cuda().eval()
    captured = {}
    model.pts_bbox_head.register_forward_hook(lambda m, i, o: captured.update(outs=o))
    ds = build_dataset(cfg.data.val)
    head = model.pts_bbox_head
    lo, hi = head.pc_range[:3].cpu().numpy(), head.pc_range[3:].cpu().numpy()
    score_thr = head.test_cfg.get('score_thr', 0.0) if head.test_cfg else 0.0
    steps = cfg.future_frames
    for mode in ('index', 'oracle'):
        os.makedirs(osp.join(args.out, mode, 'preds'), exist_ok=True)

    n = len(ds) if args.num is None else min(args.num, len(ds))
    for i in range(n):
        data = scatter(collate([ds[i]], samples_per_gpu=1), [0])[0]
        with torch.no_grad():
            results = model(return_loss=False, rescale=True, **data)
        pts = captured['outs']['all_refine_pts'][-1].float().cpu().numpy() * (hi - lo) + lo         # [T, A, P, 3]
        scores = captured['outs']['all_cls_scores'][-1].float().sigmoid().cpu().numpy()           # [T, A, P, C]
        files = {mode: {} for mode in ('index', 'oracle')}
        scored = {mode: {} for mode in ('index', 'oracle')}
        targets = dict(frame_targets(ds.data_infos, i, steps))
        for k in range(len(steps)):
            r = results[k]
            ok = (np.linalg.norm(pts[k] - pts[k].mean(1, keepdims=True), axis=-1) < args.ctr_dist_thr) \
                & (scores[k] > score_thr).any(-1)
            j = targets.get(k, i)
            info = ds.data_infos[j]
            gt = np.load(osp.join(args.gt_root, info['scene_name'], info['token'], 'labels.npz'))['instances'].astype(np.int64)
            sem, by_index, by_oracle, conf = anchor_ids(r['occ_loc'], r['sem_pred'], pts[k], scores[k], ok, gt)
            for mode, ids in (('index', by_index), ('oracle', by_oracle)):
                files[mode].update({f'occ_loc_{k}': r['occ_loc'], f'sem_pred_{k}': sem, f'inst_pred_{k}': ids})
                if mode == 'index':
                    for a in np.unique(ids[ids > 0]) - 1:
                        scored[mode][int(a) + 1] = max(scored[mode].get(int(a) + 1, 0.0), float(conf[a]))
                else:
                    for g in np.unique(ids[ids > 0]):
                        scored[mode][int(g)] = 1.0
        for mode in ('index', 'oracle'):
            ids = np.array(sorted(scored[mode]), np.int64)
            np.savez_compressed(osp.join(args.out, mode, 'preds', ds.data_infos[i]['token'] + '.npz'),
                                score_ids=ids, score_vals=np.array([scored[mode][d] for d in ids.tolist()], np.float64),
                                **files[mode])
        if (i + 1) % 500 == 0:
            print(f'{i + 1}/{n} samples', flush=True)


if __name__ == '__main__':
    main()

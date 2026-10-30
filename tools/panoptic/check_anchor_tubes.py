#!/usr/bin/env python3
"""Check C1 (docs/panoptic_plan.md, WP5): does an anchor index of the released SparseWorld-TC
follow its object through the forecast?

For each GT object present at 0 s and 3 s, the anchors covering it are the anchors with
predicted points in the object's voxels. The dominant anchor covers the most points. The
check reports how many anchors cover an object, how often the 0 s dominant anchor is still
dominant at 1, 2 and 3 s (static and moving objects apart; moving = centroid moves more
than 1 m in the global frame), and which share of the object's points at 3 s come from it.

Runs the frozen model on consecutive val samples (online test mode).
Usage: python tools/panoptic/check_anchor_tubes.py --num 1500
"""
import argparse
import importlib
import os.path as osp
import sys

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint

sys.path.insert(0, '.')
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from baselines import quat_to_mat  # noqa: E402
from eval_panoptic import frame_targets  # noqa: E402

PC_MIN, VOXEL, GRID = np.array([-40.0, -40.0, -1.0]), 0.4, np.array([200, 200, 16])


def anchor_counts(points, inst_grid, min_points):
    """{instance ID: {anchor: points of that anchor in the instance's voxels}} for one frame.
    points [A, P, 3] in metres."""
    A, P, _ = points.shape
    vox = np.floor((points.reshape(-1, 3) - PC_MIN) / VOXEL).astype(np.int64)
    ok = np.all((vox >= 0) & (vox < GRID), axis=1)
    ids = np.zeros(len(vox), np.int64)
    ids[ok] = inst_grid[tuple(vox[ok].T)]
    anchors = np.repeat(np.arange(A), P)
    sel = ids > 0
    keys, counts = np.unique(np.stack([ids[sel], anchors[sel]]), axis=1, return_counts=True)
    out = {}
    for (i, a), c in zip(keys.T.tolist(), counts.tolist()):
        if c >= min_points:
            out.setdefault(i, {})[a] = c
    return out


def global_centroid(inst_grid, iid, info):
    idx = np.argwhere(inst_grid == iid)
    centre = PC_MIN + (idx.mean(0) + 0.5) * VOXEL
    return quat_to_mat(info['ego2global_rotation']) @ centre + np.asarray(info['ego2global_translation'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default='configs/sw-tc.py')
    ap.add_argument('--weights', default='configs/sw-tc-small.pth')
    ap.add_argument('--gt-root', default='data/nuscenes/occ3d_panoptic_tc')
    ap.add_argument('--num', type=int, default=1500, help='first N val samples, in order')
    ap.add_argument('--min-points', type=int, default=3, help='points an anchor needs on an object to cover it')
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
    steps = cfg.future_frames

    n_anchors, same, share3 = [], {s: [] for s in ('static', 'moving')}, []
    for i in range(min(args.num, len(ds))):
        data = scatter(collate([ds[i]], samples_per_gpu=1), [0])[0]
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        targets = frame_targets(ds.data_infos, i, steps)
        if len(targets) < len(steps):
            continue                                                  # horizon crosses the scene end
        pts = captured['outs']['all_refine_pts'][-1].float().cpu().numpy() * (hi - lo) + lo  # [T, A, P, 3]
        grids, counts = [], []
        for t, (k, j) in enumerate(targets):
            info = ds.data_infos[j]
            grid = np.load(osp.join(args.gt_root, info['scene_name'], info['token'], 'labels.npz'))['instances']
            grids.append(grid.astype(np.int64))
            counts.append(anchor_counts(pts[t], grids[-1], args.min_points))
        for iid, c0 in counts[0].items():
            if iid not in counts[-1]:
                continue
            first = max(c0, key=c0.get)
            n_anchors.append(len(c0))
            moved = np.linalg.norm(global_centroid(grids[-1], iid, ds.data_infos[targets[-1][1]])
                                   - global_centroid(grids[0], iid, ds.data_infos[targets[0][1]]))
            kind = 'moving' if moved > 1.0 else 'static'
            same[kind].append([iid in counts[t] and max(counts[t][iid], key=counts[t][iid].get) == first
                               for t in range(1, len(targets))])
            share3.append(counts[-1][iid].get(first, 0) / sum(counts[-1][iid].values()))

    n = {k: len(v) for k, v in same.items()}
    print(f'{n["static"] + n["moving"]} objects present at 0 s and 3 s ({n["static"]} static, {n["moving"]} moving), '
          f'from the first {args.num} val samples')
    print(f'anchors covering an object at 0 s: mean {np.mean(n_anchors):.1f}, median {np.median(n_anchors):.0f}')
    for kind in ('static', 'moving'):
        if n[kind]:
            frac = np.mean(same[kind], axis=0) * 100
            print(f'{kind}: the 0 s dominant anchor is still dominant at '
                  + ', '.join(f'{steps[t + 1] * 0.5:g} s {f:.0f}%' for t, f in enumerate(frac)))
    print(f'share of an object\'s points at 3 s that come from its 0 s dominant anchor: '
          f'mean {np.mean(share3) * 100:.0f}%')


if __name__ == '__main__':
    main()

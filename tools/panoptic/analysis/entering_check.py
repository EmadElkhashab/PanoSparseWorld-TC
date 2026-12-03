#!/usr/bin/env python3
"""Where the objects that enter the forecast after 0 s were at 0 s (13 Nov; docs/panoptic_plan.md 0b, the moving
breakdown). The object tokens are detected in the grid at 0 s and claim voxels in the later frames, so an object that
is not in the 0 s labels has no token: at 3 s r1's tube queries find 15.0% of the standing vehicles that entered,
the token models 2.8%. Whether tokens could cover them depends on where these objects were at 0 s.

For every sample of PanoBench's set and every forecast frame after 0 s, each labelled object absent from the 0 s
labels is matched to an annotated box of its frame (data/nuscenes/occ3d_panoptic_tc/<scene>/<token>/boxes.npz, which
hold every annotation, also beyond the grid): the box of its class whose centre is nearest to the centroid of the
object's voxels, within 4 m (a centroid is pulled inwards when the object is cut by the grid's edge). The box's ID
is then looked up in the 0 s boxes:
  outside   annotated at 0 s with its centre beyond the grid (|x| or |y| of 40 m or more), by distance band
  inside    annotated at 0 s inside the grid, though not in the 0 s labels (PanoBench leaves out an object no camera
            sees any voxel of)
  absent    not annotated at 0 s (no LiDAR or radar point then)
  unmatched no box of its class within 4 m in its own frame
Read-only, CPU. Usage: python tools/panoptic/analysis/entering_check.py [--workers 12]
"""
import argparse
import multiprocessing as mp
import os.path as osp
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), '..'))
from eval_panoptic import _single_thread, frame_targets, in_protocol, load_gt  # noqa: E402
from analysis.moving_breakdown import GROUPS, GT_ROOT, LO, VOXEL, load_poses  # noqa: E402

BOX_ROOT = 'data/nuscenes/occ3d_panoptic_tc'
GRID = 40.0
BANDS = ((40.0, 48.0), (48.0, 56.0), (56.0, 1e9))
RADIUS = 4.0
_JOB = None


def all_centroids(inst):
    """{ID: BEV centroid (x, y) in metres} of every labelled object of a frame, cut ones too."""
    idx = np.nonzero(inst > 0)
    if not len(idx[0]):
        return {}
    uniq, inv = np.unique(inst[idx], return_inverse=True)
    n = np.bincount(inv)
    cx = LO + (np.bincount(inv, weights=idx[0]) / n + 0.5) * VOXEL
    cy = LO + (np.bincount(inv, weights=idx[1]) / n + 0.5) * VOXEL
    return {int(u): np.array([x, y]) for u, x, y in zip(uniq, cx, cy)}


def where_at_0s(centroid, cls, boxes, boxes0):
    """Where an object of class cls whose centroid is given (its frame's ego frame) was at 0 s: 'outside <band>',
    'inside', 'absent' or 'unmatched'. boxes, boxes0: boxes.npz of its frame and of 0 s."""
    same = np.nonzero(boxes['classes'] == cls)[0]
    if not len(same):
        return 'unmatched'
    d = np.linalg.norm(boxes['centres'][same, :2] - centroid, axis=1)
    if d.min() > RADIUS:
        return 'unmatched'
    gid = boxes['ids'][same[int(d.argmin())]]
    hit = np.nonzero(boxes0['ids'] == gid)[0]
    if not len(hit):
        return 'absent'
    reach = float(np.abs(boxes0['centres'][hit[0], :2]).max())
    if reach < GRID:
        return 'inside'
    for lo, hi in BANDS:
        if lo <= reach < hi:
            return f'outside {lo:g}-{hi:g} m' if hi < 1e9 else f'outside {lo:g}+ m'
    return 'unmatched'


def sample_rows(indices):
    infos, steps = _JOB
    out = Counter()
    for i in indices:
        if not in_protocol(infos, i, steps):
            continue
        targets = frame_targets(infos, i, steps)
        ids0 = set(np.unique(load_gt(GT_ROOT, infos[i])[1]).tolist()) - {0}
        boxes0 = dict(np.load(osp.join(BOX_ROOT, infos[i]['scene_name'], infos[i]['token'], 'boxes.npz')))
        for k, j in targets[1:]:
            _, inst, valid = load_gt(GT_ROOT, infos[j])
            seen = set(np.unique(inst[valid & (inst > 0)]).tolist())        # scored objects: a visible voxel
            later = seen - ids0
            if not later:
                continue
            cents = all_centroids(inst)
            boxes = dict(np.load(osp.join(BOX_ROOT, infos[j]['scene_name'], infos[j]['token'], 'boxes.npz')))
            for u in later:
                cls = u // 1000
                out[(k, cls, where_at_0s(cents[u], cls, boxes, boxes0))] += 1
    return out


def main(argv=None):
    global _JOB
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--infos', default='data/nuscenes/nuscenes_infos_val_sweep_occ.pkl')
    ap.add_argument('--future-frames', type=int, nargs='+', default=[0, 2, 4, 6])
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args(argv)
    infos = load_poses(args.infos)
    _JOB = (infos, args.future_frames)
    idx = list(range(len(infos)))
    total = Counter()
    with mp.get_context('fork').Pool(args.workers, initializer=_single_thread) as pool:
        for part in pool.imap_unordered(sample_rows, [idx[a:a + 25] for a in range(0, len(idx), 25)]):
            total.update(part)
    places = ['outside ' + (f'{lo:g}-{hi:g} m' if hi < 1e9 else f'{lo:g}+ m') for lo, hi in BANDS] + \
        ['inside', 'absent', 'unmatched']
    print('Objects absent from the 0 s labels, by where they were at 0 s (share of them).')
    print('| Classes | Horizon | Objects | ' + ' | '.join(places) + ' |')
    print('|---|---|---|' + '---|' * len(places))
    for group, classes in list(GROUPS.items()) + [('all objects', tuple(range(1, 11)))]:
        for k, step in enumerate(args.future_frames):
            n = sum(total[(k, c, p)] for c in classes for p in places)
            if n:
                print(f'| {group} | {step * 0.5:g} s | {n} | ' + ' | '.join(
                    f'{100 * sum(total[(k, c, p)] for c in classes) / n:.1f}%' for p in places) + ' |', flush=True)


if __name__ == '__main__':
    main()

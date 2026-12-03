#!/usr/bin/env python3
"""Moving and standing objects, per model and horizon (13 Nov; docs/panoptic_plan.md 0b, after design 7's verdict).

The aggregate scores weigh moving objects by their share, about a quarter of the objects; design 7 (motion) aimed at
them and the canvas (design 6) may help them most. So, for every sample of PanoBench's set and every forecast frame,
each true object lands in error_breakdown's groups (frame_objects: forecast, found, unclaimed, ...) and has a best
IoU with a predicted object segment of its class, and the objects are split by their motion over the sample's window,
taken from the labels themselves: the centroid of all of the object's voxels (visible or not) in global coordinates
(the grids are in each frame's ego frame; the ego poses are the infos'), in the first and the last forecast frame it
is in; moving if its mean speed between them is at least 0.5 m/s, standing if below, 'once' if it is in only one
frame. A frame where the object touches the grid's edge is left out of its motion (its centroid is cut).
Checked on val (13 Nov): barriers and cones, which never move, shift by 0.07 m (median) and 0.29 m (99th percentile)
between keyframes 0.5 s apart by this measure; the forecast frames are 1 s apart, where the threshold is 0.5 m.

  python tools/panoptic/analysis/moving_breakdown.py NAME=PRED_DIR [NAME=PRED_DIR ...] [--workers 12] [--infos PKL]
"""
import argparse
import multiprocessing as mp
import os.path as osp
import pickle
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), '..'))
from error_breakdown import MISSES, frame_objects  # noqa: E402
from eval_panoptic import KEYFRAME_DT, _single_thread, frame_targets, in_protocol, load_gt, preds_from_file  # noqa: E402

GT_ROOT = 'data/panobench/canonical_occ/panobench_nuscenes/vs_0.4'
LO, VOXEL = -40.0, 0.4          # the grid's x and y start (metres) and voxel size
MOVING = 0.5                     # m/s
KINDS = ('forecast', 'found') + MISSES
MOTIONS = {False: ('moving', 'standing', 'once'),
           True: ('moving', 'moving, later', 'standing', 'standing, later', 'once', 'once, later')}
GROUPS = {'vehicles': (3, 4, 5, 9, 10), 'riders and pedestrians': (2, 6, 7), 'barriers and cones': (1, 8)}
_JOB = None


def rotation(q):
    """The rotation matrix of a quaternion (w, x, y, z), nuScenes' convention."""
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load_poses(path):
    """The infos in eval_panoptic's order (by time): scene, token and the ego pose (rotation [3, 3], translation [3])."""
    with open(path, 'rb') as f:
        infos = sorted(pickle.load(f)['infos'], key=lambda e: e['timestamp'])
    return [dict(scene_name=e['scene_name'], token=e['token'], R=rotation(e['ego2global_rotation']),
                 t=np.asarray(e['ego2global_translation'], np.float64)) for e in infos]


def frame_centroids(inst):
    """{ID: BEV centroid (x, y) in metres in the frame's ego frame} of a frame's labelled objects ([X, Y, Z] IDs, 0 =
    none), and the set of every ID; objects that touch the grid's edge in x or y have no centroid."""
    idx = np.nonzero(inst > 0)
    if not len(idx[0]):
        return {}, set()
    uniq, inv = np.unique(inst[idx], return_inverse=True)
    n = np.bincount(inv)
    out = {}
    X, Y = inst.shape[:2]
    lo_x = np.full(len(uniq), X)
    hi_x = np.full(len(uniq), -1)
    lo_y, hi_y = lo_x.copy(), hi_x.copy()
    np.minimum.at(lo_x, inv, idx[0])
    np.maximum.at(hi_x, inv, idx[0])
    np.minimum.at(lo_y, inv, idx[1])
    np.maximum.at(hi_y, inv, idx[1])
    cx = LO + (np.bincount(inv, weights=idx[0]) / n + 0.5) * VOXEL
    cy = LO + (np.bincount(inv, weights=idx[1]) / n + 0.5) * VOXEL
    inside = (lo_x > 0) & (lo_y > 0) & (hi_x < X - 1) & (hi_y < Y - 1)
    for k in np.nonzero(inside)[0]:
        out[int(uniq[k])] = np.array([cx[k], cy[k]])
    return out, set(int(u) for u in uniq)


def motion_flags(cents, poses, times, ids):
    """{ID: 'moving' | 'standing' | 'once'} for the IDs of a sample's window: cents per frame {ID: (x, y) in that
    frame's ego frame}, poses per frame (R, t: ego to global), times per frame (seconds from 0 s)."""
    flags = {}
    for u in ids:
        seen = [(f, cents[f][u]) for f in range(len(cents)) if u in cents[f]]
        if len(seen) < 2:
            flags[u] = 'once'
            continue
        ends = []
        for f, c in (seen[0], seen[-1]):
            R, t = poses[f]
            ends.append((R @ np.array([c[0], c[1], 0.0]) + t)[:2])
        speed = np.linalg.norm(ends[1] - ends[0]) / (times[seen[-1][0]] - times[seen[0][0]])
        flags[u] = 'moving' if speed >= MOVING else 'standing'
    return flags


def sample_rows(indices):
    """For each model, Counters of (model, k, class, motion, kind) objects and of their best IoUs' sums. With
    entering, an object absent from the 0 s labels has its motion marked ', later'."""
    infos, names, dirs, steps, entering = _JOB
    counts, ious = Counter(), Counter()
    for i in indices:
        if not in_protocol(infos, i, steps):
            continue
        targets = frame_targets(infos, i, steps)
        gts = [load_gt(GT_ROOT, infos[j]) for _, j in targets]
        parts = [frame_centroids(g[1]) for g in gts]
        ids = set().union(*(p[1] for p in parts))
        flags = motion_flags([p[0] for p in parts], [(infos[j]['R'], infos[j]['t']) for _, j in targets],
                             [steps[k] * KEYFRAME_DT for k, _ in targets], ids)
        for name, d in zip(names, dirs):
            preds = preds_from_file(osp.join(d, infos[i]['token'] + '.npz'), [k for k, _ in targets])
            for (k, _), (sem_p, inst_p, _), (sem_g, inst_g, valid) in zip(targets, preds, gts):
                objects, _ = frame_objects(sem_p, inst_p, sem_g, inst_g, valid)
                for c, u, kind, best in objects:
                    m = flags.get(u, 'once')
                    if entering and u not in parts[0][1]:
                        m += ', later'
                    counts[(name, k, c, m, kind)] += 1
                    ious[(name, k, c, m)] += best
    return counts, ious


def main(argv=None):
    global _JOB
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', help='NAME=PRED_DIR')
    ap.add_argument('--infos', default='data/nuscenes/nuscenes_infos_val_sweep_occ.pkl')
    ap.add_argument('--future-frames', type=int, nargs='+', default=[0, 2, 4, 6])
    ap.add_argument('--max-samples', type=int, default=None)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--kinds', action='store_true', help='also every group of error_breakdown, per model')
    ap.add_argument('--entering', action='store_true', help='split off the objects absent from the 0 s labels')
    args = ap.parse_args(argv)
    names, dirs = zip(*(r.split('=', 1) for r in args.runs))
    infos = load_poses(args.infos)
    steps = args.future_frames
    idx = list(range(min(len(infos), args.max_samples or len(infos))))
    _JOB = (infos, names, dirs, steps, args.entering)
    counts, ious = Counter(), Counter()
    with mp.get_context('fork').Pool(args.workers, initializer=_single_thread) as pool:
        for c, s in pool.imap_unordered(sample_rows, [idx[a:a + 25] for a in range(0, len(idx), 25)]):
            counts.update(c)
            ious.update(s)
    print('Per group, motion and horizon: true objects, then per model the share found (a true positive of PQ), the '
          'share the forecast misses, and the mean best IoU with a predicted object segment of its class.')
    head = ' | '.join(f'{n} found / forecast miss / IoU' for n in names)
    print(f'| Classes | Motion | Horizon | Objects | {head} |')
    print('|---|---|---|---|' + '---|' * len(names))
    for group, classes in list(GROUPS.items()) + [('all objects', tuple(range(1, 11)))]:
        for m in MOTIONS[args.entering]:
            for k, step in enumerate(steps):
                n = sum(counts[(names[0], k, c, m, kind)] for c in classes for kind in KINDS)
                if n == 0:
                    continue
                cells = []
                for name in names:
                    get = lambda kind: sum(counts[(name, k, c, m, kind)] for c in classes)
                    iou = sum(ious[(name, k, c, m)] for c in classes) / n
                    cells.append(f'{100 * get("found") / n:.1f}% / {100 * get("forecast") / n:.1f}% / {100 * iou:.1f}')
                print(f'| {group} | {m} | {step * KEYFRAME_DT:g} s | {n} | ' + ' | '.join(cells) + ' |', flush=True)
    if not args.kinds:
        return
    print()
    print('Every group of error_breakdown (share of the true objects), per model.')
    print('| Classes | Motion | Horizon | Model | ' + ' | '.join(KINDS) + ' |')
    print('|---|---|---|---|' + '---|' * len(KINDS))
    for group, classes in list(GROUPS.items()) + [('all objects', tuple(range(1, 11)))]:
        for m in MOTIONS[args.entering]:
            for k, step in enumerate(steps):
                n = sum(counts[(names[0], k, c, m, kind)] for c in classes for kind in KINDS)
                if n == 0:
                    continue
                for name in names:
                    shares = [100 * sum(counts[(name, k, c, m, kind)] for c in classes) / n for kind in KINDS]
                    print(f'| {group} | {m} | {step * KEYFRAME_DT:g} s | {name} | '
                          + ' | '.join(f'{v:.1f}%' for v in shares) + ' |', flush=True)


if __name__ == '__main__':
    main()

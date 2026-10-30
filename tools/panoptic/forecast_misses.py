#!/usr/bin/env python3
"""Why a forecast loses its objects before any instance head (27 Oct). Every true object of a frame is either
coverable (the forecast's object voxels on it cover more than half of it, mostly with its class: a perfect instance
head finds it, as in error_breakdown.py) or lost to the forecast, as one of:
  near     at most half of it is occupied in the forecast, but more than half lies within one voxel of the
           forecast's occupancy (imprecise surfaces);
  absent   at most half occupied, and no occupancy near most of it;
  stuff    more than half occupied, but at most half with an object class (labelled stuff or 'others');
  class    mostly object voxels, but most of them of another object class.
The released forecast (work_dirs/e0/preds), full val: 0 s 38.0% coverable, 27.1% near, 22.8% absent, 10.1% stuff,
1.9% class. --per-class (30 Oct) adds a row per object class: the released trunk's Chamfer weights the true points of
bicycles, construction vehicles and cones 10x, and they are absent half as often as pedestrians and motorcycles.
Usage:
  python tools/panoptic/forecast_misses.py --pred-dir work_dirs/e0/preds --workers 16 [--per-class]
"""
import argparse
import multiprocessing as mp
import os.path as osp
import sys
from collections import Counter

import numpy as np
from scipy.ndimage import binary_dilation

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_panoptic import _single_thread, frame_targets, load_gt, load_infos, preds_from_file  # noqa: E402
from panoptic_metrics import FREE_CLASS, THING_CLASSES  # noqa: E402

KINDS = ('coverable', 'near', 'absent', 'stuff', 'class')
GROUPS = {'objects': THING_CLASSES, 'car': (4,), 'pedestrian': (7,)}
CLASS_NAMES = ('barrier', 'bicycle', 'bus', 'car', 'construction_vehicle', 'motorcycle', 'pedestrian', 'traffic_cone',
               'trailer', 'truck')   # THING_CLASSES 1-10
CUBE = np.ones((3, 3, 3), bool)
_JOB = None


def frame_kinds(sem_p, sem_g, inst_g, valid):
    """Counter of (Occ3D class, kind) for the true objects of one frame."""
    things = np.asarray(THING_CLASSES)
    occ_p = sem_p != FREE_CLASS
    thing_p = np.isin(sem_p, things)
    obj = valid & np.isin(sem_g, things) & (inst_g > 0)
    near_occ = None
    out = Counter()
    for g in np.unique(inst_g[obj]):
        on = obj & (inst_g == g)
        area, c = int(on.sum()), int(np.bincount(sem_g[on]).argmax())
        cls_on = sem_p[on & thing_p]
        if len(cls_on) * 2 > area and np.bincount(cls_on).argmax() == c:
            kind = 'coverable'
        elif occ_p[on].sum() * 2 <= area:
            if near_occ is None:
                near_occ = binary_dilation(occ_p, CUBE)
            kind = 'near' if near_occ[on].sum() * 2 > area else 'absent'
        elif len(cls_on) * 2 <= area:
            kind = 'stuff'
        else:
            kind = 'class'
        out[(c, kind)] += 1
    return out


def sample_kinds(indices):
    infos, gt_root, pred_dir, steps = _JOB
    out = Counter()
    for i in indices:
        targets = frame_targets(infos, i, steps)
        preds = preds_from_file(osp.join(pred_dir, infos[i]['token'] + '.npz'), [k for k, _ in targets])
        for (k, j), (sem_p, _, _) in zip(targets, preds):
            sem_g, inst_g, valid = load_gt(gt_root, infos[j])
            for (c, kind), n in frame_kinds(sem_p, sem_g, inst_g, valid).items():
                out[(k, c, kind)] += n
    return out


def main(argv=None):
    global _JOB
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred-dir', required=True)
    ap.add_argument('--infos', default='data/nuscenes/nuscenes_infos_val_sweep_occ.pkl')
    ap.add_argument('--gt-root', default='data/nuscenes/occ3d_panoptic_tc')
    ap.add_argument('--future-frames', type=int, nargs='+', default=[0, 2, 4, 6])
    ap.add_argument('--max-samples', type=int, default=None)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--per-class', action='store_true', help='a row per object class after the groups')
    args = ap.parse_args(argv)
    infos = load_infos(args.infos)
    n = min(len(infos), args.max_samples or len(infos))
    _JOB = (infos, args.gt_root, args.pred_dir, args.future_frames)
    chunks = [list(range(i, min(i + 25, n))) for i in range(0, n, 25)]
    total = Counter()
    with mp.get_context('fork').Pool(args.workers, initializer=_single_thread) as pool:
        for c in pool.imap_unordered(sample_kinds, chunks):
            total.update(c)
    print('| Classes | Horizon | Objects | ' + ' | '.join(k.capitalize() for k in KINDS) + ' |')
    print('|---|---|---|' + '---|' * len(KINDS))
    groups = dict(GROUPS, **({n: (c,) for n, c in zip(CLASS_NAMES, THING_CLASSES)} if args.per_class else {}))
    for name, classes in groups.items():
        for k, step in enumerate(args.future_frames):
            counts = [sum(total[(k, c, kind)] for c in classes) for kind in KINDS]
            objects = sum(counts)
            print(f'| {name} | {step * 0.5:g} s | {objects} | '
                  + ' | '.join(f'{100 * x / max(objects, 1):.1f}%' for x in counts) + ' |')


if __name__ == '__main__':
    main()

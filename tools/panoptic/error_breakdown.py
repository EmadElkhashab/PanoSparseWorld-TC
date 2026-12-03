#!/usr/bin/env python3
"""Where a panoptic forecast loses its objects (20 Oct). Every true object of every frame lands in one
group, judged by the evaluator's own segments and matching (panoptic_metrics: IoU > 0.5, same class,
void-aware):

  forecast   no instance head could find it: the forecast's object voxels on it cover at most half of
             it, or most of them carry another class (the perfect head of `baselines.py ub` misses it);
  found      a predicted segment of its class matches it (a true positive of PQ).
The rest the perfect head finds and the model does not; by the predicted object segments on it:
  unclaimed  predicted IDs cover at most half of its voxels;
  split      they cover more, but no one ID covers more than half;
  class      the ID that covers most of it matches by IoU but has another class;
  merged     that ID covers more than half of it, but at most half of the ID lies on it, and most of
             the rest lies on other true objects;
  bloated    the same, but most of the rest lies off the true objects (the forecast's padding around
             the object, stuff or free space): object voxels without an ID cost nothing, so these
             IDs only had to leave such voxels out;
  partial    the rest: coverage and purity both above half, IoU still at or below 0.5.
Every unmatched predicted object segment that is not mostly void is a false positive:
  on         more than half of it lies on one true object (a split piece, a second ID on the object,
             or a copy with the wrong class);
  off        it lies mostly off the true objects (on stuff, free space or several objects).

Per horizon, for all object classes and for cars, pedestrians and barriers. Reads the --pred-dir
format of eval_panoptic.py. Usage:
  python tools/panoptic/error_breakdown.py --pred-dir work_dirs/s2-mln/preds --workers 16
"""
import argparse
import multiprocessing as mp
import os.path as osp
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_panoptic import _single_thread, frame_targets, load_gt, load_infos, preds_from_file  # noqa: E402
from panoptic_metrics import THING_CLASSES, _overlaps, extract_segments  # noqa: E402

GROUPS = {'objects': THING_CLASSES, 'car': (4,), 'pedestrian': (7,), 'barrier': (1,)}
MISSES = ('unclaimed', 'split', 'class', 'merged', 'bloated', 'partial')
_JOB = None


def frame_objects(sem_p, inst_p, sem_g, inst_g, valid):
    """One frame's true objects and false positives (13 Nov: split out of frame_counts, which counts them, for
    analysis/moving_breakdown.py): per true object (class, ID, group, best IoU), the best IoU being that of the
    predicted object segment of its class that overlaps it most (0 if none); per false positive (class, 'on' or
    'off')."""
    gt = extract_segments(sem_g, inst_g, valid, is_gt=True)
    pr = extract_segments(sem_p, inst_p, valid, is_gt=False)
    gi, pi, iou, void_overlap = _overlaps(gt, pr)
    inter = np.zeros((len(gt.cls), len(pr.cls)), np.int64)   # voxels shared by each true and predicted segment
    both = (gt.seg > 0) & (pr.seg > 0)
    np.add.at(inter, (gt.seg[both], pr.seg[both]), 1)
    iou_m = np.zeros(inter.shape)
    iou_m[gi, pi] = iou
    same = gt.cls[:, None] == pr.cls[None, :]
    matched = (iou_m > 0.5) & same
    matched[0, :] = matched[:, 0] = False
    things = np.asarray(THING_CLASSES)
    sem_flat = np.asarray(sem_p).reshape(-1)
    forecast_thing = np.isin(sem_flat, things)
    objects, fps = [], []
    for g in np.nonzero(gt.is_thing)[0]:
        c = int(gt.cls[g])
        best = float((iou_m[g] * (same[g] & pr.is_thing)).max()) if len(pr.cls) else 0.0
        on = gt.seg == g
        cls_on = sem_flat[on & forecast_thing]
        if len(cls_on) * 2 <= gt.area[g] or np.bincount(cls_on).argmax() != c:
            kind = 'forecast'
        elif matched[g].any():
            kind = 'found'
        else:
            row = inter[g] * pr.is_thing
            p = int(row.argmax())
            if row.sum() * 2 <= gt.area[g]:
                kind = 'unclaimed'
            elif row[p] * 2 <= gt.area[g]:
                kind = 'split'
            elif iou_m[g, p] > 0.5:
                kind = 'class'
            elif row[p] * 2 <= pr.area[p] - void_overlap[p]:
                others = (inter[:, p] * gt.is_thing).sum() - row[p]           # its voxels on other true objects
                extra = pr.area[p] - void_overlap[p] - row[p]
                kind = 'merged' if others * 2 > extra else 'bloated'
            else:
                kind = 'partial'
        objects.append((c, int(gt.inst[g]), kind, best))
    for p in np.nonzero(pr.is_thing)[0]:
        if matched[:, p].any() or pr.area[p] == 0 or void_overlap[p] * 2 > pr.area[p]:
            continue
        col = inter[:, p] * gt.is_thing
        fps.append((int(pr.cls[p]), 'on' if col.max() * 2 > pr.area[p] - void_overlap[p] else 'off'))
    return objects, fps


def frame_counts(sem_p, inst_p, sem_g, inst_g, valid):
    """Counter of (class, group) for one frame: the true objects' groups and the false positives'."""
    objects, fps = frame_objects(sem_p, inst_p, sem_g, inst_g, valid)
    out = Counter((c, kind) for c, _, kind, _ in objects)
    out.update(fps)
    return out


def sample_counts(indices):
    infos, gt_root, pred_dir, steps = _JOB
    out = Counter()
    for i in indices:
        targets = frame_targets(infos, i, steps)
        preds = preds_from_file(osp.join(pred_dir, infos[i]['token'] + '.npz'), [k for k, _ in targets])
        for (k, j), (sem_p, inst_p, _) in zip(targets, preds):
            sem_g, inst_g, valid = load_gt(gt_root, infos[j])
            for (c, kind), n in frame_counts(sem_p, inst_p, sem_g, inst_g, valid).items():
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
    args = ap.parse_args(argv)

    infos = load_infos(args.infos)
    idx = list(range(min(len(infos), args.max_samples or len(infos))))
    _JOB = (infos, args.gt_root, args.pred_dir, args.future_frames)
    chunks = [idx[a:a + 50] for a in range(0, len(idx), 50)]
    total = Counter()
    with mp.get_context('fork').Pool(args.workers, initializer=_single_thread) as pool:
        for part in pool.imap_unordered(sample_counts, chunks):
            total.update(part)

    print('| Classes | Horizon | Objects | Forecast misses | Found | Unclaimed | Split | Class | Merged | Bloated | Partial '
          '| False positives on / off objects (per 100 objects) |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for name, classes in GROUPS.items():
        for k, step in enumerate(args.future_frames):
            get = lambda kind: sum(total[(k, c, kind)] for c in classes)
            n = sum(get(kind) for kind in ('forecast', 'found') + MISSES)
            if n == 0:
                continue
            pct = lambda kind: f'{100 * get(kind) / n:.1f}%'
            print(f'| {name} | {step * 0.5:g} s | {n} | ' + ' | '.join(pct(kind) for kind in ('forecast', 'found') + MISSES)
                  + f' | {100 * get("on") / n:.1f} / {100 * get("off") / n:.1f} |', flush=True)


if __name__ == '__main__':
    main()

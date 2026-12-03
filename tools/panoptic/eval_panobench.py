#!/usr/bin/env python3
"""PanoBench's official 4D occupancy forecasting metric on a --pred-dir (3 Nov).

A port of PanoBench's evaluator (github.com/fengyi233/PanoBench, MIT: evaluator/occ4d_metric.py and semantic.py). Per
horizon, one confusion matrix is summed over all samples, each frame scored inside its own valid_mask. mIoU averages the
per-class IoU of the 16 classes, over those present in the ground truth; IoU is occupied against free. The averages take
1-3 s (0 s is perception). Samples whose scene ends before the last horizon are dropped, as PanoBenchNuScenes4DDataset
drops them. Predictions use our classes: 1-16 are PanoBench's, and 'others' (0) and free (17) both count as PanoBench's
free (0).
Usage:
  python tools/panoptic/eval_panobench.py --pred-dir work_dirs/pb-trunk/preds --workers 12
"""
import argparse
import multiprocessing as mp
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_panoptic import _single_thread, frame_targets, load_gt, load_infos, preds_from_file  # noqa: E402
from panoptic_metrics import FREE_CLASS  # noqa: E402

PB_ROOT = 'data/panobench/canonical_occ/panobench_nuscenes/vs_0.4'
NAMES = ('free', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle', 'motorcycle', 'pedestrian',
         'traffic_cone', 'trailer', 'truck', 'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade',
         'vegetation')  # PanoBench's class ids, free = 0
C = len(NAMES)
_JOB = None


def to_panobench(sem):
    """Our classes to PanoBench's: 1-16 kept, 'others' (0) and free (17) to free (0)."""
    return np.where(sem == FREE_CLASS, 0, sem).astype(np.int64)


def confusion(sem_p, sem_g, valid):
    """PanoBench's semantic_confusion_matrix: rows ground truth, columns prediction, inside valid."""
    g, p = to_panobench(sem_g)[valid], to_panobench(sem_p)[valid]
    return np.bincount(C * g + p, minlength=C * C).reshape(C, C)


def summarize(hist):
    """PanoBench's summarize_iou: per-class IoU (NaN for classes absent from the ground truth), mIoU over the non-free
    classes, and the geometric IoU of occupied against free."""
    inter = np.diag(hist).astype(np.float64)
    gt, pred = hist.sum(1), hist.sum(0)
    union = gt + pred - inter
    iou = np.where(gt > 0, inter / np.maximum(union, 1), np.nan)
    occ = np.arange(len(hist)) != 0
    both = hist[occ][:, occ].sum()
    geo = both / max(hist[occ, :].sum() + hist[:, occ].sum() - both, 1)
    return iou, float(geo), float(np.nanmean(iou[occ]))


def sample_confusions(indices):
    infos, gt_root, pred_dir, steps = _JOB
    out = np.zeros((len(steps), C, C), dtype=np.int64)
    for i in indices:
        targets = frame_targets(infos, i, steps)
        preds = preds_from_file(osp.join(pred_dir, infos[i]['token'] + '.npz'), [k for k, _ in targets])
        for (k, j), (sem_p, _, _) in zip(targets, preds):
            sem_g, _, valid = load_gt(gt_root, infos[j])
            out[k] += confusion(sem_p, sem_g, valid)
    return out


def main(argv=None):
    global _JOB
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred-dir', required=True)
    ap.add_argument('--infos', default='data/nuscenes/nuscenes_infos_val_sweep_occ.pkl')
    ap.add_argument('--gt-root', default=PB_ROOT)
    ap.add_argument('--future-frames', type=int, nargs='+', default=[0, 2, 4, 6])
    ap.add_argument('--max-samples', type=int, default=None)
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args(argv)
    infos = load_infos(args.infos)
    steps = args.future_frames
    n = min(len(infos), args.max_samples or len(infos))
    idx = [i for i in range(n) if len(frame_targets(infos, i, steps)) == len(steps)]
    _JOB = (infos, args.gt_root, args.pred_dir, steps)
    chunks = [idx[a:a + 25] for a in range(0, len(idx), 25)]
    total = np.zeros((len(steps), C, C), dtype=np.int64)
    with mp.get_context('fork').Pool(args.workers, initializer=_single_thread) as pool:
        for part in pool.imap_unordered(sample_confusions, chunks):
            total += part
    rows = [summarize(h) for h in total]
    tags = [f'{s * 0.5:g}s' for s in steps]
    print(f'[forecast] {len(idx)} samples of {n} (every horizon in its scene) | Avg over 1-3 s')
    print('Horizon'.ljust(16) + ''.join(t.rjust(9) for t in tags) + 'Avg'.rjust(9))
    for name, k in (('Geometric IoU', 1), ('Semantic mIoU', 2)):
        vals = [100 * r[k] for r in rows]
        print(name.ljust(16) + ''.join(f'{v:9.2f}' for v in vals) + f'{np.mean(vals[1:]):9.2f}')
    print('per class IoU at ' + ' / '.join(tags))
    for c in range(1, C):
        print(f'  {NAMES[c]:22s}' + ' / '.join('nan' if np.isnan(r[0][c]) else f'{100 * r[0][c]:.1f}' for r in rows))


if __name__ == '__main__':
    main()

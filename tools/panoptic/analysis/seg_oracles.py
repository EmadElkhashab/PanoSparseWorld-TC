"""Segment oracles on a model's saved output (CPU): what a second stage that rescores or reclassifies the head's
segments could reach. Per frame, the evaluator's own matching (panoptic_metrics: same class, void-aware IoU > 0.5)
decides which predicted thing segments are true positives.
  real         the saved output as is
  drop_fp      every unmatched thing segment loses its ID (perfect rejection)
  drop_off     only unmatched segments touching no true object (IoU < 0.1 with every true thing) lose it
  fix_cls      a segment whose IoU with a true object of another class is > 0.5 takes that class
  fix_drop     fix_cls, then drop_fp (a perfect second stage on the head's segments)
  trim         each segment keeps only the voxels of its best true object (IoU >= 0.1): perfect trimming
  trim_drop    trim, then drop_fp
  b6_real      b6's proposals (the head's segments plus components of >= 10 object voxels without an ID)
  b6_fix_drop  fix_drop on b6's proposals
usage (repo root): python seg_oracles.py PRED_DIR WORKERS VARIANT [VARIANT ...]"""
import sys

import numpy as np

sys.path[:0] = ['tools/panoptic']
from baselines import head_plus_components, load_infos_with_poses  # noqa: E402
from eval_panoptic import evaluate, load_gt, preds_from_file  # noqa: E402
from panoptic_metrics import FREE_CLASS, _overlaps, extract_segments, format_results  # noqa: E402

GT_ROOT, FF = 'data/nuscenes/occ3d_panoptic_tc', [0, 2, 4, 6]


def oracle(base, infos, mode):
    def get_pred(i, ks):
        out = []
        for (sem, inst, scores), k in zip(base(i, ks), ks):
            gt_sem, gt_inst, mask = load_gt(GT_ROOT, infos[i + FF[k]])
            sem, inst = sem.copy(), inst.copy()
            gt = extract_segments(gt_sem, gt_inst, mask, is_gt=True)
            pr = extract_segments(sem, inst, mask, is_gt=False)
            gi, pi, iou, void = _overlaps(gt, pr)
            thing = gt.is_thing[gi] & pr.is_thing[pi]
            flat_sem = sem.reshape(-1)
            if 'fix' in mode:   # a segment over a true object of another class takes that class
                for g, p in zip(gi[thing & (iou > 0.5)], pi[thing & (iou > 0.5)]):
                    if gt.cls[g] != pr.cls[p]:
                        flat_sem[pr.seg == p] = gt.cls[g]
                pr = extract_segments(sem, inst, mask, is_gt=False)
                gi, pi, iou, void = _overlaps(gt, pr)
                thing = gt.is_thing[gi] & pr.is_thing[pi]
            if 'trim' in mode:   # each segment keeps only the voxels of its best true object (IoU >= 0.1)
                best = np.zeros(len(pr.cls))
                obj = np.zeros(len(pr.cls), np.int64)
                for g, p, v in zip(gi[thing], pi[thing], iou[thing]):
                    if v > best[p]:
                        best[p], obj[p] = v, g
                off = (pr.seg > 0) & (best[pr.seg] >= 0.1) & (gt.seg != obj[pr.seg])
                gs = gt_sem.reshape(-1)
                if mode.startswith('trim-free'):   # only the extra voxels that are truly free
                    off &= gs == FREE_CLASS
                elif mode.startswith('trim-stuff'):   # only those truly stuff (or others)
                    off &= (gs != FREE_CLASS) & ((gs == 0) | (gs >= 11))
                elif mode.startswith('trim-obj'):   # only those on another object (or void)
                    off &= (gs >= 1) & (gs <= 10)
                inst.reshape(-1)[off] = 0
                pr = extract_segments(sem, inst, mask, is_gt=False)
                gi, pi, iou, void = _overlaps(gt, pr)
                thing = gt.is_thing[gi] & pr.is_thing[pi]
            if 'drop' in mode:
                hit = np.zeros(len(pr.cls), bool)
                if mode.endswith('off'):   # unmatched but touching a true object: kept
                    hit[pi[thing & (iou >= 0.1)]] = True
                else:
                    hit[pi[thing & (iou > 0.5) & (gt.cls[gi] == pr.cls[pi])]] = True
                mostly_void = void / np.maximum(pr.area, 1) > 0.5
                drop = pr.is_thing & ~hit & ~mostly_void & (pr.area > 0)
                inst.reshape(-1)[drop[np.maximum(pr.seg, 0)] & (pr.seg > 0)] = 0
            out.append((sem, inst, scores))
        return out
    return get_pred


def main(pred_dir, workers, *variants):
    infos = load_infos_with_poses('data/nuscenes/nuscenes_infos_val_sweep_occ.pkl')

    def plain(i, ks):
        return preds_from_file(f'{pred_dir}/{infos[i]["token"]}.npz', ks)
    b6 = head_plus_components(infos, pred_dir, FF, min_voxels=10)
    for v in variants:
        base = b6 if v.startswith('b6') else plain
        mode = v[3:] if v.startswith('b6') else v
        get_pred = base if mode == 'real' else oracle(base, infos, mode)
        res = evaluate(infos, GT_ROOT, FF, get_pred, log_every=0, workers=int(workers))
        print(f'== {v}: VPQ {100 * res["VPQ"]:.2f}', flush=True)
        print(format_results(res), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])

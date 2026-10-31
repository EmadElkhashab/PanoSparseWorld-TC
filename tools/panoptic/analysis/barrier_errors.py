"""How the head's IDs fail on one thing class at 0 s (camera mask), on saved predictions.
usage: python barrier_errors.py PRED_DIR [CLASS=1] [EVERY=20]"""
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, "/home/alkhashe/SparseWorld-TC/tools/panoptic")
from baselines import load_infos_with_poses  # noqa: E402
from eval_panoptic import load_gt, preds_from_file  # noqa: E402

pred_dir = sys.argv[1]
cls = int(sys.argv[2]) if len(sys.argv) > 2 else 1
every = int(sys.argv[3]) if len(sys.argv) > 3 else 20
infos = load_infos_with_poses("/home/alkhashe/SparseWorld-TC/data/nuscenes/nuscenes_infos_val_sweep_occ.pkl")


def length(idx):
    """Extent in metres along the principal axis of the voxels' xy positions."""
    xy = idx[:, :2] * 0.4
    if len(xy) < 2:
        return 0.4
    c = xy - xy.mean(0)
    axis = np.linalg.svd(c, full_matrices=False)[2][0]
    p = c @ axis
    return float(p.max() - p.min() + 0.4)


cats = dict(matched=0, merged=0, split=0, no_id=0, uncovered=0, other=0)
gt_len, gt_n, pred_len, pred_n, gt_per_pred = [], [], [], [], []
for i in range(0, len(infos), every):
    sem_gt, inst_gt, mask = load_gt("/home/alkhashe/SparseWorld-TC/data/nuscenes/occ3d_panoptic_tc", infos[i])
    sem, inst, _ = preds_from_file(osp.join(pred_dir, infos[i]["token"] + ".npz"), [0])[0]
    inst = np.where(mask & (sem != 17), inst, 0)
    ids = [n for n in np.unique(inst_gt[mask & (sem_gt == cls)]) if n > 0]
    # the class of a predicted segment is its majority class, as in the metric
    segs = {}
    for n in np.unique(inst[inst > 0]):
        m = inst == n
        if np.bincount(sem[m]).argmax() == cls:
            segs[n] = m
            pred_n.append(int(m.sum()))
            pred_len.append(length(np.argwhere(m)))
            gt_per_pred.append(sum((inst_gt[m & mask] == g).sum() >= 0.2 * (inst_gt[mask] == g).sum() for g in ids))
    for g in ids:
        gm = mask & (inst_gt == g) & (sem_gt == cls)
        gt_n.append(int(gm.sum()))
        gt_len.append(length(np.argwhere(gm)))
        occ = gm & (sem != 17)
        if occ.sum() < 0.5 * gm.sum():
            cats["uncovered"] += 1
            continue
        best, over = 0.0, []
        for n, m in segs.items():
            inter = (m & gm).sum()
            if inter:
                best = max(best, inter / (m | gm).sum())
                if inter >= 0.2 * gm.sum():
                    over.append(n)
        if best > 0.5:
            cats["matched"] += 1
        elif (inst[occ] == 0).mean() > 0.5:
            cats["no_id"] += 1
        elif len(over) >= 2:
            cats["split"] += 1
        elif any((inst_gt[segs[n] & mask] > 0).sum() and
                 sum((inst_gt[segs[n] & mask] == h).sum() >= 0.2 * (inst_gt[mask] == h).sum() for h in ids) >= 2
                 for n in over):
            cats["merged"] += 1
        else:
            cats["other"] += 1

tot = sum(cats.values())
print(f"class {cls}: {tot} true objects at 0 s in {len(range(0, len(infos), every))} samples")
print("  " + ", ".join(f"{k} {100 * v / tot:.1f}%" for k, v in cats.items()))
q = lambda a: " / ".join(f"{np.percentile(a, p):.1f}" for p in (10, 50, 90))
print(f"  true:      voxels {q(gt_n)}  length m {q(gt_len)}  (p10 / median / p90)")
print(f"  predicted: voxels {q(pred_n)}  length m {q(pred_len)}  ({len(pred_n)} segments)")
print(f"  true objects per predicted segment (>= 20% of each): {q(gt_per_pred)}, share >= 2: "
      f"{100 * np.mean(np.array(gt_per_pred) >= 2):.1f}%, share 0: {100 * np.mean(np.array(gt_per_pred) == 0):.1f}%")

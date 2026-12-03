"""Voxel-level association of the saved PanoBench predictions (inside the valid masks), every 5th val sample with all
horizons. GT side, per object: its voxels predicted as a thing class, and of those, with the ID that covers most of the
object, another ID, or no ID. Prediction side, per predicted ID: its voxels on its main GT object, on other objects, or
off objects. Usage (repo root): python tools/panoptic/analysis/voxel_assoc.py <model under work_dirs/panobench> ... (6 Nov,
docs/panoptic_plan.md section 0, step 4: why design 3 trails r1 on OccAQ)"""
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, 'tools/panoptic')   # run from the repo root
from eval_panoptic import frame_targets, load_gt, load_infos, preds_from_file  # noqa: E402

GT = 'data/panobench/canonical_occ/panobench_nuscenes/vs_0.4'
FF = [0, 2, 4, 6]
infos = load_infos('data/nuscenes/nuscenes_infos_val_sweep_occ.pkl')


def thing(s):
    return (s >= 1) & (s <= 10)


def one(args):
    m, i = args
    targets = frame_targets(infos, i, FF)
    if len(targets) != len(FF):
        return None
    preds = preds_from_file(f'work_dirs/panobench/{m}/preds/{infos[i]["token"]}.npz', [k for k, _ in targets])
    out = np.zeros((len(FF), 9))
    for h, ((_, j), p) in enumerate(zip(targets, preds)):
        sem, inst, valid = load_gt(GT, infos[j])
        psem, pinst = p[0], p[1]
        obj = valid & (inst > 0) & thing(sem)
        g, q, qt = inst[obj], pinst[obj], thing(psem[obj])
        out[h, 0] += obj.sum()
        out[h, 1] += qt.sum()
        for o in np.unique(g):
            sel = g == o
            ids = q[sel & qt]
            ids = ids[ids > 0]
            if len(ids):
                u, c = np.unique(ids, return_counts=True)
                out[h, 2] += c.max()
                out[h, 3] += len(ids) - c.max()
            out[h, 4] += (sel & qt).sum() - len(ids)
        pv = valid & (pinst > 0)
        pi, gi = pinst[pv], np.where(thing(sem[pv]), inst[pv], 0)
        out[h, 5] += pv.sum()
        for o in np.unique(pi):
            sel = pi == o
            gg = gi[sel]
            on = gg[gg > 0]
            main = np.unique(on, return_counts=True)[1].max() if len(on) else 0
            out[h, 6] += main
            out[h, 7] += len(on) - main
            out[h, 8] += (gg == 0).sum()
    return out


if __name__ == '__main__':
    idx = list(range(0, len(infos), 5))
    for m in sys.argv[1:]:
        with Pool(12) as pool:
            res = [r for r in pool.map(one, [(m, i) for i in idx], chunksize=8) if r is not None]
        t = np.sum(res, 0)
        print(f'== {m} ({len(res)} samples)')
        for h in range(len(FF)):
            n, qt, best, other, noid, pv, main, oth, off = t[h]
            print(f'{h} s: object voxels predicted as things {100 * qt / n:.1f}%: best ID {100 * best / n:.1f}%, '
                  f'other IDs {100 * other / n:.1f}%, no ID {100 * noid / n:.1f}% | ID voxels on their main object '
                  f'{100 * main / pv:.1f}%, other objects {100 * oth / pv:.1f}%, off objects {100 * off / pv:.1f}%')

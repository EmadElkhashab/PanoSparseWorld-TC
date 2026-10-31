"""Where are the extra voxels of the predicted object segments that nearly match a true object? On every STEP-th val
sample, all frames: each predicted thing segment's best true object (any class, IoU >= 0.1, camera mask); its voxels
off that object, by what the labels say they are (free, stuff, another object), where they lie (above or below the
object's height range, else on its side toward the ego, away from it, or across) and how far (1, 2, 3+ voxels).
Then, per IoU band, how many segments would pass IoU 0.5 if a whole category of their extra voxels were removed.
usage (repo root): python shell_check.py PRED_DIR [STEP] [WORKERS]"""
import multiprocessing as mp
import sys
from collections import Counter

import numpy as np
from scipy import ndimage

sys.path[:0] = ['tools/panoptic']
from eval_panoptic import frame_targets, load_gt, load_infos, preds_from_file  # noqa: E402

GT_ROOT, FF, FREE = 'data/nuscenes/occ3d_panoptic_tc', [0, 2, 4, 6], 17
JOB = None


def sample(i):
    infos, pred_dir = JOB
    tg = frame_targets(infos, i, FF)
    cnt, cross = Counter(), Counter()
    for (sem, inst, _), (k, j) in zip(preds_from_file(f'{pred_dir}/{infos[i]["token"]}.npz', [k for k, _ in tg]), tg):
        gs, gi, mask = load_gt(GT_ROOT, infos[j])
        thing = (sem >= 1) & (sem <= 10) & (inst > 0) & mask
        gthing = (gs >= 1) & (gs <= 10) & (gi > 0) & mask
        if not gthing.any():
            continue
        gsize = np.bincount(gi[gthing])
        for g_id in np.unique(inst[thing]):
            P = thing & (inst == g_id)
            n_p = int(P.sum())
            hits = Counter(gi[P & gthing].tolist())
            if not hits:
                continue
            obj = max(hits, key=lambda o: hits[o] / (n_p + gsize[o] - hits[o]))
            inter, n_g = hits[obj], int(gsize[obj])
            iou = inter / (n_p + n_g - inter)
            if iou < 0.1:
                continue
            band = 'tp' if iou > 0.5 else 'near' if iou >= 0.3 else 'low'
            G = gthing & (gi == obj)
            pos = np.argwhere(P | G)
            lo, hi = np.maximum(pos.min(0) - 4, 0), pos.max(0) + 5
            box = tuple(slice(a, b) for a, b in zip(lo, hi))
            Pb, Gb = P[box], G[box]
            fz = np.argwhere(Pb & ~Gb)
            cnt[band, 'segments'] += 1
            if not len(fz):
                continue
            gpos = np.argwhere(Gb)
            zlo, zhi = gpos[:, 2].min(), gpos[:, 2].max()
            dist, near = ndimage.distance_transform_edt(~Gb, return_indices=True)
            d = dist[tuple(fz.T)]
            nb = near[:, fz[:, 0], fz[:, 1], fz[:, 2]].T + lo
            lab = gs[box][tuple(fz.T)]
            fz = fz + lo
            what = np.where(lab == FREE, 'free', np.where((lab >= 1) & (lab <= 10), 'object', 'stuff'))
            v = (fz - nb)[:, :2].astype(float)
            ego = np.array([99.5, 99.5]) - nb[:, :2]
            cosang = (v * ego).sum(1) / np.maximum(np.linalg.norm(v, axis=1) * np.linalg.norm(ego, axis=1), 1e-9)
            side = np.where(fz[:, 2] > zhi, 'above', np.where(fz[:, 2] < zlo, 'below',
                            np.where(cosang > 0.5, 'toward ego', np.where(cosang < -0.5, 'away', 'across'))))
            ring = np.where(d <= 1.0, '1', np.where(d <= 2.0, '2', '3+'))
            for key in zip(what, side, ring):
                cnt[(band,) + key] += 1
            for cat, sel in (('above', side == 'above'), ('toward ego', side == 'toward ego'), ('away', side == 'away'),
                             ('across', side == 'across'), ('free', what == 'free'), ('ring 1', ring == '1'),
                             ('all', np.ones(len(fz), bool))):
                if iou <= 0.5 and inter / (n_p - sel.sum() + n_g - inter) > 0.5:
                    cross[band, cat] += 1
    return cnt, cross


def main(pred_dir, step=10, workers=16):
    global JOB
    infos = load_infos('data/nuscenes/nuscenes_infos_val_sweep_occ.pkl')
    JOB = (infos, pred_dir)
    cnt, cross = Counter(), Counter()
    with mp.get_context('fork').Pool(int(workers)) as pool:
        for a, b in pool.imap(sample, range(0, len(infos), int(step)), chunksize=4):
            cnt.update(a)
            cross.update(b)
    for band in ('tp', 'near', 'low'):
        tot = sum(v for k, v in cnt.items() if k[0] == band and len(k) == 4)
        print(f'\n{band}: {cnt[band, "segments"]} segments, {tot} extra voxels')
        for axis, vals in ((1, ('free', 'stuff', 'object')), (2, ('above', 'below', 'toward ego', 'away', 'across')),
                           (3, ('1', '2', '3+'))):
            print('  ' + ', '.join(f'{v} {100 * sum(n for k, n in cnt.items() if k[0] == band and len(k) == 4 and k[axis] == v) / max(tot, 1):.1f}%'
                                   for v in vals))
        if band != 'tp':
            print('  pass IoU 0.5 if removed: ' + ', '.join(f'{c} {100 * cross[band, c] / max(cnt[band, "segments"], 1):.1f}%'
                                                             for c in ('above', 'toward ego', 'away', 'across', 'free',
                                                                       'ring 1', 'all')))
    free_side = Counter()
    for k, n in cnt.items():
        if len(k) == 4 and k[0] in ('near', 'low') and k[1] == 'free':
            free_side[k[2]] += n
    print('\nnear and low bands, extra voxels that are free, by side: ' +
          ', '.join(f'{s} {100 * n / max(sum(free_side.values()), 1):.1f}%' for s, n in free_side.most_common()))


if __name__ == '__main__':
    main(*sys.argv[1:])

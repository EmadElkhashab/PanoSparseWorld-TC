"""One-off (29 Oct): bloated true objects at 0 s in the 25% refiner's saved output (error_breakdown.py's rule: the ID
covering most of the object covers more than half of it, at most half of the ID lies on it, and most of the rest lies
off the true objects): what the rest of the ID is in the labels, and the object's IoU with the ID."""
import multiprocessing as mp, os.path as osp, sys
from collections import Counter
import numpy as np
sys.path.insert(0, 'tools/panoptic')
from eval_panoptic import _single_thread, frame_targets, load_gt, load_infos, preds_from_file
from panoptic_metrics import FREE_CLASS, THING_CLASSES
infos = load_infos('data/nuscenes/nuscenes_infos_val_sweep_occ.pkl')

def job(idx):
    parts, ious, n = Counter(), [], Counter()
    things = np.asarray(THING_CLASSES)
    for i in idx:
        (k, j), = frame_targets(infos, i, [0, 2, 4, 6])[:1]
        (sem_p, inst_p, _), = preds_from_file(osp.join('work_dirs/r1-voxel-refiner/preds', infos[i]['token'] + '.npz'), [k])
        sem_g, inst_g, valid = load_gt('data/nuscenes/occ3d_panoptic_tc', infos[j])
        obj = valid & np.isin(sem_g, things) & (inst_g > 0)
        for g in np.unique(inst_g[obj]):
            on = obj & (inst_g == g)
            c = int(np.bincount(sem_g[on]).argmax())
            ids = inst_p[on]; ids = ids[ids > 0]
            if len(ids) * 2 <= on.sum():
                continue
            p = int(np.bincount(ids).argmax())
            seg = valid & (inst_p == p)
            hit = int((seg & on).sum())
            if hit * 2 <= on.sum() or hit * 2 > seg.sum():
                continue
            rest = seg & ~on
            other_obj = int((rest & obj).sum())
            if other_obj * 2 > rest.sum():
                continue                                   # merged, not bloated
            n[c] += 1
            free = int((rest & (sem_g == FREE_CLASS)).sum())
            stuff = int((rest & ~obj & (sem_g != FREE_CLASS)).sum())
            parts[(c, 'free')] += free; parts[(c, 'stuff')] += stuff; parts[(c, 'objects')] += other_obj
            parts[(c, 'object voxels')] += int(on.sum()); parts[(c, 'segment voxels')] += int(seg.sum())
            ious.append((c, hit / (on.sum() + seg.sum() - hit)))
    return parts, ious, n

if __name__ == '__main__':
    chunks = [list(range(i, min(i + 50, len(infos)))) for i in range(0, len(infos), 50)]
    parts, ious, n = Counter(), [], Counter()
    with mp.get_context('fork').Pool(16, initializer=_single_thread) as pool:
        for a, b, c in pool.imap_unordered(job, chunks):
            parts.update(a); ious += b; n.update(c)
    names = {1: 'barrier', 4: 'car', 7: 'pedestrian', 8: 'cone', 10: 'truck'}
    for c in [None, 4, 7, 1, 8, 10]:
        sel = [x for cc, x in ious if c is None or cc == c]
        get = lambda key: sum(v for (cc, kk), v in parts.items() if kk == key and (c is None or cc == c))
        rest = get('free') + get('stuff') + get('objects')
        print(f"{names.get(c, 'all objects'):11s} bloated {len(sel):6d}: rest of the ID free {100 * get('free') / rest:.0f}%, "
              f"stuff {100 * get('stuff') / rest:.0f}%, other objects {100 * get('objects') / rest:.0f}%; "
              f"segment / object size {get('segment voxels') / max(get('object voxels'), 1):.2f}; "
              f"IoU median {np.median(sel):.2f}, IoU > 0.4: {100 * np.mean(np.array(sel) > 0.4):.0f}%")

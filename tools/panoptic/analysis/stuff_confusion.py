"""One-off (29 Oct): for true objects in the 'stuff' bucket of forecast_misses.py (more than half occupied, at most half
with an object class) in the 25% refiner's saved output, which class their occupied voxels get; and the voxel-level
class confusion of true object voxels that are occupied."""
import multiprocessing as mp, os.path as osp, sys
from collections import Counter
import numpy as np
sys.path.insert(0, 'tools/panoptic')
from eval_panoptic import _single_thread, frame_targets, load_gt, load_infos, preds_from_file
from panoptic_metrics import FREE_CLASS, THING_CLASSES
PRED = sys.argv[1] if len(sys.argv) > 1 else 'work_dirs/r1-voxel-refiner/preds'
infos = load_infos('data/nuscenes/nuscenes_infos_val_sweep_occ.pkl')

def job(idx):
    obj_major, vox = Counter(), Counter()
    things = np.asarray(THING_CLASSES)
    for i in idx:
        targets = frame_targets(infos, i, [0, 2, 4, 6])[:1]          # 0 s only
        preds = preds_from_file(osp.join(PRED, infos[i]['token'] + '.npz'), [k for k, _ in targets])
        for (k, j), (sem_p, _, _) in zip(targets, preds):
            sem_g, inst_g, valid = load_gt('data/nuscenes/occ3d_panoptic_tc', infos[j])
            obj = valid & np.isin(sem_g, things) & (inst_g > 0)
            occ = sem_p != FREE_CLASS
            for c_true, c_pred in zip(sem_g[obj & occ], sem_p[obj & occ]):
                pass
            pairs = np.stack([sem_g[obj & occ], sem_p[obj & occ]], 1)
            for (a, b), n in zip(*np.unique(pairs, axis=0, return_counts=True)):
                vox[(int(a), int(b))] += int(n)
            for g in np.unique(inst_g[obj]):
                on = obj & (inst_g == g)
                area = int(on.sum()); c = int(np.bincount(sem_g[on]).argmax())
                cls_on = sem_p[on & occ]
                if occ[on].sum() * 2 > area and np.isin(cls_on, things).sum() * 2 <= area:
                    obj_major[(c, int(np.bincount(cls_on).argmax()))] += 1
    return obj_major, vox

if __name__ == '__main__':
    n = len(infos)
    chunks = [list(range(i, min(i + 50, n))) for i in range(0, n, 50)]
    om, vx = Counter(), Counter()
    with mp.get_context('fork').Pool(16, initializer=_single_thread) as pool:
        for a, b in pool.imap_unordered(job, chunks):
            om.update(a); vx.update(b)
    names = ['others', 'barrier', 'bicycle', 'bus', 'car', 'constr', 'motorcycle', 'pedestrian', 'cone', 'trailer', 'truck',
             'driveable', 'other_flat', 'sidewalk', 'terrain', 'manmade', 'vegetation', 'free']
    print('stuff-bucket objects at 0 s by true class -> majority predicted class (top 4):')
    for c in THING_CLASSES:
        row = {b: m for (a, b), m in om.items() if a == c}
        tot = sum(row.values())
        if tot:
            print(f'  {names[c]:11s} {tot:6d}: ' + ', '.join(f'{names[b]} {100 * m / tot:.0f}%' for b, m in sorted(row.items(), key=lambda x: -x[1])[:4]))
    print('occupied true object voxels at 0 s by true class -> predicted class (top 4):')
    for c in THING_CLASSES:
        row = {b: m for (a, b), m in vx.items() if a == c}
        tot = sum(row.values())
        if tot:
            print(f'  {names[c]:11s} {tot:8d}: ' + ', '.join(f'{names[b]} {100 * m / tot:.0f}%' for b, m in sorted(row.items(), key=lambda x: -x[1])[:4]))

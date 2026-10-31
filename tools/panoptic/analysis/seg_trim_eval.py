"""VPQ of a model's saved output with every predicted object segment trimmed, per frame; trimmed voxels keep their
class and lose the ID (no semantic change). Rules:
  lcc         only the segment's largest 26-connected component keeps the ID
  core:S      only the voxels within S times the class's radius (p95 over train labels, horizontal, from the median
              centre) of the segment's core keep it; the core is the voxel column with the most segment voxels within
              that radius
  lcc+core:S  both
usage (repo root): python seg_trim_eval.py PRED_DIR WORKERS RULE [RULE ...] [--infos PKL]"""
import sys

import numpy as np
from scipy import ndimage

sys.path[:0] = ['tools/panoptic']
from eval_panoptic import evaluate, load_infos, preds_from_file  # noqa: E402
from panoptic_metrics import format_results  # noqa: E402

GT_ROOT, FF = 'data/nuscenes/occ3d_panoptic_tc', [0, 2, 4, 6]
# barrier, bicycle, bus, car, construction vehicle, motorcycle, pedestrian, cone, trailer, truck (train labels, 30 Oct)
RADIUS = dict(zip(range(1, 11), (4.6, 3.2, 27.7, 9.3, 19.1, 4.1, 2.2, 1.4, 37.6, 16.8)))
CONN = np.ones((3, 3, 3), bool)


def trim(sem, inst, rule):
    inst = inst.copy()
    on = (inst > 0) & (sem >= 1) & (sem <= 10)
    pos = np.argwhere(on)
    if not len(pos):
        return inst
    ids = inst[on]
    order = np.argsort(ids, kind='stable')
    pos, ids = pos[order], ids[order]
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    scale = float(rule.split(':')[1]) if 'core' in rule else 0.0
    for a, b in zip(starts, np.r_[starts[1:], len(ids)]):
        v = pos[a:b]
        keep = np.ones(len(v), bool)
        if 'lcc' in rule and len(v) > 1:
            lo = v.min(0)
            box = np.zeros(tuple(v.max(0) - lo + 1), bool)
            box[tuple((v - lo).T)] = True
            lab, n = ndimage.label(box, CONN)
            if n > 1:
                comp = lab[tuple((v - lo).T)]
                keep &= comp == np.bincount(comp).argmax()
        if scale > 0 and keep.sum() > 1:
            cls = np.bincount(sem[tuple(v[keep].T)], minlength=11)[1:].argmax() + 1
            r = scale * RADIUS[cls]
            cols, w = np.unique(v[keep][:, :2], axis=0, return_counts=True)
            if len(cols) > 1:
                d2 = ((cols[:, None, :] - cols[None, :, :]) ** 2).sum(-1)
                core = cols[((d2 <= r * r) * w[None, :]).sum(1).argmax()]
                keep &= ((v[:, :2] - core) ** 2).sum(1) <= r * r
        if not keep.all():
            inst[tuple(v[~keep].T)] = 0
    return inst


def main(pred_dir, workers, *rules):
    rules = list(rules)
    infos_path = 'data/nuscenes/nuscenes_infos_val_sweep_occ.pkl'
    if '--infos' in rules:
        j = rules.index('--infos')
        infos_path = rules[j + 1]
        rules = rules[:j] + rules[j + 2:]
    infos = load_infos(infos_path)
    for rule in rules:
        def get_pred(i, ks):
            return [(sem, inst if rule == 'none' else trim(sem, inst, rule), scores)
                    for sem, inst, scores in preds_from_file(f'{pred_dir}/{infos[i]["token"]}.npz', ks)]
        res = evaluate(infos, GT_ROOT, FF, get_pred, workers=int(workers))
        print(f'== {rule}: VPQ {100 * res["VPQ"]:.2f} | per class ' +
              ' '.join(f'{k[:5]} {100 * v:.1f}' for k, v in res['VPQ_per_class'].items()), flush=True)
        print(format_results(res), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])

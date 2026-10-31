"""VPQ of a model's saved output with the segments a rejector scores below TAU dropped (their voxels lose the ID).
PROBS.npz from seg_cv.py (i, k, id, p per segment and frame).
usage (repo root): python seg_drop_eval.py PRED_DIR PROBS.npz WORKERS TAU [TAU ...]"""
import sys

import numpy as np

sys.path[:0] = ['tools/panoptic']
from eval_panoptic import evaluate, load_infos, preds_from_file  # noqa: E402
from panoptic_metrics import format_results  # noqa: E402

GT_ROOT, FF = 'data/nuscenes/occ3d_panoptic_tc', [0, 2, 4, 6]


def main(pred_dir, probs, workers, *taus):
    infos = load_infos('data/nuscenes/nuscenes_infos_val_sweep_occ.pkl')
    d = np.load(probs)
    for tau in map(float, taus):
        low = {}
        for i, k, g in zip(d['i'][d['p'] < tau], d['k'][d['p'] < tau], d['id'][d['p'] < tau]):
            low.setdefault((int(i), int(k)), []).append(int(g))

        def get_pred(i, ks):
            out = []
            for (sem, inst, scores), k in zip(preds_from_file(f'{pred_dir}/{infos[i]["token"]}.npz', ks), ks):
                drop = low.get((i, k))
                out.append((sem, np.where(np.isin(inst, drop), 0, inst) if drop else inst, scores))
            return out
        res = evaluate(infos, GT_ROOT, FF, get_pred, workers=int(workers))
        print(f'== tau {tau}: VPQ {100 * res["VPQ"]:.2f}', flush=True)
        print(format_results(res), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])

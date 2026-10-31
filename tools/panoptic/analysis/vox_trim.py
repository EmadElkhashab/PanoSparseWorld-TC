"""A learned trim of the predicted object segments: per voxel of a thing segment, does it belong to the segment's
true object? Features from the prediction alone (where the voxel lies in its segment along the ego ray, across it,
in height and from its core; its neighbours; the segment's class, size and score); target from the labels (on the
segment's best true object, IoU >= 0.1, camera mask; segments with none: every voxel 0; outside the mask: unscored).
Gradient boosting, trained on one set of predictions, applied to another: voxels below TAU lose their ID.
usage (repo root):
  python vox_trim.py feats PRED_DIR INFOS STEP OUT.npz WORKERS      voxel rows of every STEP-th sample
  python vox_trim.py eval PRED_DIR MODEL_ROWS.npz WORKERS TAU [TAU ...] [--folds]
      --folds: MODEL_ROWS are val's own rows; 2-fold scene split, each half trimmed by the model of the other"""
import multiprocessing as mp
import pickle
import sys

import numpy as np

sys.path[:0] = ['tools/panoptic']
from eval_panoptic import evaluate, frame_targets, load_gt, load_infos, preds_from_file  # noqa: E402
from panoptic_metrics import FREE_CLASS, format_results  # noqa: E402

GT_ROOT, FF = 'data/nuscenes/occ3d_panoptic_tc', [0, 2, 4, 6]
VAL = 'data/nuscenes/nuscenes_infos_val_sweep_occ.pkl'
RADIUS = np.array([1.0, 4.6, 3.2, 27.7, 9.3, 19.1, 4.1, 2.2, 1.4, 37.6, 16.8])   # p95, train labels; index = class
N26 = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
N6 = [d for d in N26 if sum(map(abs, d)) == 1]
COLS = ['cls', 'n', 'score', 'k', 'r', 'r_rel', 'r_near', 'r_far', 'lat', 'd_core', 'z_lo', 'z_hi', 'col_n',
        'nb_same', 'nb_other', 'nb_free6', 'nb_stuff6', 'own_cls']
JOB = None


def voxel_features(sem, inst, scores, k):
    """Rows for every voxel of every thing segment of one frame: (positions, segment IDs, features)."""
    on = (inst > 0) & (sem >= 1) & (sem <= 10)
    pos = np.argwhere(on)
    if not len(pos):
        return pos, np.zeros(0, np.int64), np.zeros((0, len(COLS)), np.float32)
    ids = inst[on]
    uid, inv = np.unique(ids, return_inverse=True)
    S = len(uid)
    n = np.bincount(inv, minlength=S).astype(np.float64)
    cls = np.bincount(inv * 11 + np.minimum(sem[on], 10), minlength=S * 11).reshape(S, 11)[:, 1:].argmax(1) + 1
    xy = pos[:, :2] + 0.5 - 100.0                       # ego at the grid centre
    r = np.hypot(xy[:, 0], xy[:, 1])
    rmin, rmax = np.full(S, 1e9), np.full(S, -1e9)
    np.minimum.at(rmin, inv, r)
    np.maximum.at(rmax, inv, r)
    zmin, zmax = np.full(S, 99), np.full(S, -1)
    np.minimum.at(zmin, inv, pos[:, 2])
    np.maximum.at(zmax, inv, pos[:, 2])
    core = np.zeros((S, 2))
    order = np.argsort(inv, kind='stable')
    starts = np.r_[0, np.cumsum(np.bincount(inv, minlength=S))]
    for s in range(S):
        v = xy[order[starts[s]:starts[s + 1]]]
        cols, w = np.unique(v, axis=0, return_counts=True)
        rad = RADIUS[cls[s]]
        if len(cols) > 1:
            d2 = ((cols[:, None] - cols[None]) ** 2).sum(-1)
            core[s] = cols[((d2 <= rad * rad) * w[None]).sum(1).argmax()]
        else:
            core[s] = cols[0]
    c = core[inv]
    ray = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-6)
    off = xy - c
    lat = np.abs(off[:, 0] * ray[:, 1] - off[:, 1] * ray[:, 0]) / RADIUS[cls[inv]]
    d_core = np.linalg.norm(off, axis=1) / RADIUS[cls[inv]]
    colkey = (pos[:, 0] * 200 + pos[:, 1]) * 4096 + inv
    _, cinv, ccount = np.unique(colkey, return_inverse=True, return_counts=True)
    ps = np.pad(sem, 1, constant_values=FREE_CLASS)
    pi = np.pad(inst, 1, constant_values=0)
    nb = np.zeros((len(pos), 4))
    p1 = pos + 1
    for d in N26:
        q = p1 + d
        t = pi[q[:, 0], q[:, 1], q[:, 2]]
        nb[:, 0] += t == ids
        nb[:, 1] += (t > 0) & (t != ids)
    for d in N6:
        q = p1 + d
        s_ = ps[q[:, 0], q[:, 1], q[:, 2]]
        nb[:, 2] += s_ == FREE_CLASS
        nb[:, 3] += (s_ == 0) | ((s_ >= 11) & (s_ < FREE_CLASS))
    feats = np.stack([cls[inv], n[inv], np.array([scores.get(int(g), -1.0) for g in uid])[inv],
                      np.full(len(pos), k), r, (r - rmin[inv]) / np.maximum(rmax[inv] - rmin[inv], 1.0),
                      r - rmin[inv], rmax[inv] - r, lat, d_core, pos[:, 2] - zmin[inv], zmax[inv] - pos[:, 2],
                      ccount[cinv], nb[:, 0], nb[:, 1], nb[:, 2], nb[:, 3], sem[on] == cls[inv]], 1)
    return pos, ids, feats.astype(np.float32)


def voxel_targets(pos, ids, gt_sem, gt_inst, mask):
    """1 on the segment's best true object (IoU >= 0.1), 0 elsewhere in the camera mask, -1 outside it."""
    m = mask[tuple(pos.T)]
    g = np.where((gt_sem[tuple(pos.T)] >= 1) & (gt_sem[tuple(pos.T)] <= 10), gt_inst[tuple(pos.T)], 0)
    y = np.where(m, 0, -1).astype(np.int8)
    gsize = np.bincount(gt_inst[(gt_sem >= 1) & (gt_sem <= 10) & (gt_inst > 0) & mask])
    for s in np.unique(ids):
        sel = (ids == s) & m
        hits = np.bincount(g[sel][g[sel] > 0]) if (g[sel] > 0).any() else None
        if hits is None:
            continue
        cand = np.flatnonzero(hits)
        iou = hits[cand] / (sel.sum() + gsize[cand] - hits[cand])
        if iou.max() >= 0.1:
            y[sel & (g == cand[iou.argmax()])] = 1
    return y


def sample_rows(i):
    infos, pred_dir = JOB
    tg = frame_targets(infos, i, FF)
    out = []
    for (sem, inst, scores), (k, j) in zip(preds_from_file(f'{pred_dir}/{infos[i]["token"]}.npz', [k for k, _ in tg]), tg):
        pos, ids, f = voxel_features(sem, inst, dict(scores), k)
        gs, gi, mask = load_gt(GT_ROOT, infos[j])
        y = voxel_targets(pos, ids, gs, gi, mask)
        keep = y >= 0
        out.append((f[keep], y[keep], np.full(keep.sum(), i, np.int32)))
    return out


def feats(pred_dir, infos_path, step, out, workers):
    global JOB
    infos = load_infos(infos_path)
    JOB = (infos, pred_dir)
    with mp.get_context('fork').Pool(int(workers)) as pool:
        parts = [p for ps in pool.imap(sample_rows, range(0, len(infos), int(step)), chunksize=4) for p in ps]
    f = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    i = np.concatenate([p[2] for p in parts])
    np.savez_compressed(out, x=f, y=y, i=i, scenes=np.asarray([inf['scene_name'] for inf in infos]))
    print(f'{len(y)} voxel rows, {100 * y.mean():.1f}% on the true object')


def fit(x, y, max_rows=3_000_000, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    if len(y) > max_rows:
        sel = np.random.default_rng(seed).choice(len(y), max_rows, replace=False)
        x, y = x[sel], y[sel]
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=100,
                                         categorical_features=[0], random_state=seed)
    return clf.fit(x, y)


def eval_(pred_dir, rows, workers, *taus):
    taus = list(taus)
    folds = '--folds' in taus
    taus = [float(t) for t in taus if t != '--folds']
    infos = load_infos(VAL)
    d = np.load(rows)
    if folds:
        scenes = d['scenes']
        uniq = np.unique(scenes)
        half = set(uniq[np.random.default_rng(0).permutation(len(uniq))[:len(uniq) // 2]])
        in_half = np.array([s in half for s in scenes[d['i']]])
        models = {True: fit(d['x'][~in_half], d['y'][~in_half]), False: fit(d['x'][in_half], d['y'][in_half])}
        model_of = lambda i: models[infos[i]['scene_name'] in half]   # noqa: E731
    else:
        m = fit(d['x'], d['y'])
        model_of = lambda i: m   # noqa: E731
    for tau in taus:
        def get_pred(i, ks):
            out = []
            for (sem, inst, scores), k in zip(preds_from_file(f'{pred_dir}/{infos[i]["token"]}.npz', ks), ks):
                pos, ids, f = voxel_features(sem, inst, dict(scores), k)
                if len(pos):
                    p = model_of(i).predict_proba(f)[:, 1]
                    inst = inst.copy()
                    low = pos[p < tau]
                    inst[tuple(low.T)] = 0
                out.append((sem, inst, scores))
            return out
        res = evaluate(infos, GT_ROOT, FF, get_pred, workers=int(workers))
        print(f'== tau {tau}: VPQ {100 * res["VPQ"]:.2f} | per class ' +
              ' '.join(f'{k[:5]} {100 * v:.1f}' for k, v in res['VPQ_per_class'].items()), flush=True)
        print(format_results(res), flush=True)


if __name__ == '__main__':
    {'feats': feats, 'eval': eval_}[sys.argv[1]](*sys.argv[2:])

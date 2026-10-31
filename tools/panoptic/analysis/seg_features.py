"""Per-segment features and targets on a model's saved output, for a second stage that rejects false-positive thing
segments. One row per (sample, frame, predicted thing segment): features from the prediction alone (shape, position,
class purity, the head's score, the voxels around it, the same ID in the other frames); the target from the
evaluator's own matching against the labels (1 true positive, 0 false positive, -1 mostly void or outside the camera
mask: not scored either way).
usage (repo root): python seg_features.py PRED_DIR OUT.npz WORKERS [INFOS]"""
import multiprocessing as mp
import sys

import numpy as np

sys.path[:0] = ['tools/panoptic']
from eval_panoptic import frame_targets, load_gt, load_infos, preds_from_file  # noqa: E402
from panoptic_metrics import FREE_CLASS, _overlaps, extract_segments  # noqa: E402

GT_ROOT, FF = 'data/nuscenes/occ3d_panoptic_tc', [0, 2, 4, 6]
COLS = ['i', 'k', 'id', 'target', 'max_iou', 'cls', 'purity', 'n', 'dx', 'dy', 'dz', 'fill', 'cx', 'cy', 'cz', 'zmin',
        'dist', 'score', 'nb_free', 'nb_stuff', 'nb_thing_noid', 'nb_other_id', 'nb_same', 'n_frames', 'n_first',
        'size_ratio', 'disp', 'n_segs', 'cls_frac_2nd']
SHIFTS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
JOB = None


def frame_rows(sem, inst, scores):
    """Features of every thing segment (ID > 0 on an object class) of one dense frame, keyed by ID."""
    on = (inst > 0) & (sem >= 1) & (sem <= 10)
    pos = np.argwhere(on)
    if not len(pos):
        return {}
    ids, inv = np.unique(inst[on], return_inverse=True)
    S, n = len(ids), np.bincount(inv, minlength=len(ids)).astype(np.float64)
    lo = np.full((S, 3), 1e9)
    hi = np.full((S, 3), -1e9)
    np.minimum.at(lo, inv, pos)
    np.maximum.at(hi, inv, pos)
    mean = np.stack([np.bincount(inv, pos[:, a], S) for a in range(3)], 1) / n[:, None]
    hist = np.bincount(inv * 18 + sem[on], minlength=S * 18).reshape(S, 18).astype(np.float64)
    top2 = -np.sort(-hist, 1)[:, :2] / n[:, None]
    ps = np.pad(sem, 1, constant_values=FREE_CLASS)
    pi = np.pad(inst, 1, constant_values=0)
    nb = np.zeros((S, 5))
    for d in SHIFTS:
        q = pos + 1 + np.asarray(d)
        s, t = ps[q[:, 0], q[:, 1], q[:, 2]], pi[q[:, 0], q[:, 1], q[:, 2]]
        cat = np.select([t == inst[on], t > 0, s == FREE_CLASS, (s >= 1) & (s <= 10)], [4, 3, 0, 2], 1)
        np.add.at(nb, (inv, cat), 1)
    nb /= 6 * n[:, None]
    ext = hi - lo + 1
    out = {}
    for a, g in enumerate(ids):
        out[int(g)] = dict(cls=hist[a].argmax(), purity=top2[a, 0], n=n[a], dx=ext[a, 0], dy=ext[a, 1], dz=ext[a, 2],
                           fill=n[a] / ext[a].prod(), cx=mean[a, 0], cy=mean[a, 1], cz=mean[a, 2], zmin=lo[a, 2],
                           dist=np.hypot(mean[a, 0] - 99.5, mean[a, 1] - 99.5), score=scores.get(int(g), -1.0),
                           nb_free=nb[a, 0], nb_stuff=nb[a, 1], nb_thing_noid=nb[a, 2], nb_other_id=nb[a, 3],
                           nb_same=nb[a, 4], cls_frac_2nd=top2[a, 1], n_segs=S)
    return out


def targets(sem, inst, gt_sem, gt_inst, mask):
    """Per predicted ID: 1 / 0 / -1 (see the module docstring) and the best IoU with any true object."""
    gt = extract_segments(gt_sem, gt_inst, mask, is_gt=True)
    pr = extract_segments(sem, inst, mask, is_gt=False)
    gi, pi, iou, void = _overlaps(gt, pr)
    thing = gt.is_thing[gi] & pr.is_thing[pi]
    hit = np.zeros(len(pr.cls), bool)
    hit[pi[thing & (iou > 0.5) & (gt.cls[gi] == pr.cls[pi])]] = True
    best = np.zeros(len(pr.cls))
    np.maximum.at(best, pi[thing], iou[thing])
    out = {}
    for p in range(1, len(pr.cls)):
        if pr.is_thing[p]:
            skip = pr.area[p] == 0 or void[p] / pr.area[p] > 0.5
            out[int(pr.inst[p])] = (-1 if skip else int(hit[p]), best[p])
    return out


def sample_rows(i):
    infos, pred_dir = JOB
    tg = frame_targets(infos, i, FF)
    ks = [k for k, _ in tg]
    preds = preds_from_file(f'{pred_dir}/{infos[i]["token"]}.npz', ks)
    frames = []
    for (sem, inst, scores), (k, j) in zip(preds, tg):
        gt_sem, gt_inst, mask = load_gt(GT_ROOT, infos[j])
        feats, tgt = frame_rows(sem, inst, dict(scores)), targets(sem, inst, gt_sem, gt_inst, mask)
        frames.append((k, feats, tgt))
    rows, prev = [], {}
    for k, feats, tgt in frames:
        for g, f in feats.items():
            seen = [fr[1][g] for fr in frames if g in fr[1]]
            p = prev.get(g)
            t, b = tgt.get(g, (-1, 0.0))
            f = dict(f, i=i, k=k, id=g, target=t, max_iou=b, n_frames=len(seen), n_first=seen[0]['n'],
                     size_ratio=f['n'] / p['n'] if p else 1.0,
                     disp=np.hypot(f['cx'] - p['cx'], f['cy'] - p['cy']) if p else 0.0)
            rows.append([f[c] for c in COLS])
        prev = feats
    return rows


def main(pred_dir, out, workers, infos_path='data/nuscenes/nuscenes_infos_val_sweep_occ.pkl'):
    global JOB
    infos = load_infos(infos_path)
    JOB = (infos, pred_dir)
    with mp.get_context('fork').Pool(int(workers)) as pool:
        rows = [r for part in pool.imap(sample_rows, range(len(infos)), chunksize=20) for r in part]
    np.savez_compressed(out, x=np.asarray(rows, np.float64), cols=np.asarray(COLS),
                        scenes=np.asarray([inf['scene_name'] for inf in infos]))
    print(len(rows), 'rows')


if __name__ == '__main__':
    main(*sys.argv[1:])

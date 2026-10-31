"""Is r5's 2D head the limit, or the lift of its classes into the voxels? On every STEP-th val sample: the 2D head's
per-class recall against the labels rendered into the views; then, per true class at 0 s, the refiner's class
(saved preds) against the 2D head's class lifted only onto the voxel each image cell shows (z-buffer: of the true
voxels, and of the refined prediction's voxels, as inference could do), per voxel and per object (majority class).
usage (repo root): CUDA_VISIBLE_DEVICES=1 python lift_check.py CONFIG CKPT PRED_DIR [STEP]"""
import importlib
import sys
import time

import numpy as np
import torch

sys.path[:0] = ['.', 'tools/panoptic']
from mmcv import Config  # noqa: E402
from mmcv.parallel import collate, scatter  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402
from mmdet3d.datasets import build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402
from eval_panoptic import load_gt, pred_from_sparse  # noqa: E402
from loaders.pipelines.render_labels import CORNERS, render_labels  # noqa: E402

NAMES = ['others', 'barrier', 'bicycle', 'bus', 'car', 'constr', 'moto', 'ped', 'cone', 'trailer', 'truck', 'road',
         'flat', 'sidewalk', 'terrain', 'manmade', 'veg']
PC, FREE, S = (-40.0, -40.0, -1.0, 40.0, 40.0, 5.4), 17, 17


def render_index(idx, occ2img, img_hw, stride=4, voxel_size=0.4, max_cells=24):
    """render_labels' z-buffer: per cell the index into idx of the nearest voxel covering it, -1 where none."""
    V, (h, w) = len(occ2img), (int(img_hw[0]) // stride, int(img_hw[1]) // stride)
    out = np.full((V, h, w), -1, np.int64)
    lo = np.asarray(PC[:3], np.float32)
    corners = lo + (idx[:, None, :].astype(np.float32) + CORNERS) * voxel_size
    centres = lo + (idx.astype(np.float32) + 0.5) * voxel_size
    M = np.asarray(occ2img, np.float32)
    cam = np.einsum('vij,pkj->vpki', M[:, :3, :3], corners) + M[:, None, None, :3, 3]
    depth = centres @ M[:, 2, :3].T + M[:, 2, 3]
    front = (cam[..., 2] > 0.1).all(-1)
    uv = cam[..., :2] / np.where(front[..., None], cam[..., 2], 1.0)[..., None] / stride
    first = np.floor(uv.min(2)).astype(np.int64)
    last = np.maximum(first, np.ceil(uv.max(2)).astype(np.int64) - 1)
    mid = (first + last) // 2
    first = np.maximum(np.maximum(first, mid - max_cells // 2), 0)
    last = np.minimum(np.minimum(last, mid + max_cells // 2), [w - 1, h - 1])
    v_i, p_i = np.nonzero(front & (first <= last).all(-1))
    u0, v0 = first[v_i, p_i, 0], first[v_i, p_i, 1]
    cw = last[v_i, p_i, 0] - u0 + 1
    area = cw * (last[v_i, p_i, 1] - v0 + 1)
    rep = np.repeat(np.arange(len(v_i)), area)
    off = np.arange(len(rep)) - np.repeat(np.cumsum(area) - area, area)
    pix = (v_i[rep] * h + v0[rep] + off // cw[rep]) * w + u0[rep] + off % cw[rep]
    order = np.lexsort((depth[p_i, v_i][rep], pix))
    keep = np.ones(len(order), bool)
    keep[1:] = pix[order[1:]] != pix[order[:-1]]
    win = order[keep]
    out.reshape(-1)[pix[win]] = p_i[rep[win]]
    return out


def lift(win, seg2d, n):
    """Per voxel (n of them) the majority 2D class over the cells it shows, -1 where it shows none."""
    on = win >= 0
    votes = np.zeros((n, S), np.int64)
    np.add.at(votes, (win[on], seg2d[on]), 1)
    return np.where(votes.sum(1) > 0, votes.argmax(1), -1)


def main(config, ckpt, pred_dir, step=20):
    importlib.import_module('models')
    importlib.import_module('loaders')
    cfg = Config.fromfile(config)

    def offline(ts):  # every sample loads all its frames (the online loader expects the previous sample's in memory)
        for t in ts:
            if t.get('type') == 'LoadMultiViewImageFromMultiSweeps':
                t['force_offline'] = True
            offline(t.get('transforms', []))
    offline(cfg.data.val.pipeline)
    model = build_model(cfg.model)
    load_checkpoint(model, ckpt, map_location='cpu', strict=True)
    model.cuda().eval()
    ref, cap = model.voxel_refiner, {}
    orig = ref._image_maps

    def maps(feat, **kw):
        out = orig(feat, **kw)
        cap['seg'] = out[1]
        return out
    ref._image_maps = maps
    ds = build_dataset(cfg.data.val)
    conf2d = np.zeros((S, S), np.int64)
    # per true class: [all, vis, ref_ok_vis, lift_ok_vis, pvis, ref_ok_pvis, plift_ok_pvis, ref_ok_all, comb_ok_all]
    vox = np.zeros((S, 9), np.int64)
    obj = np.zeros((S, 5), np.int64)   # per true thing class: objects, majority right: refiner, combined, combined
    # with the true z-buffer; refiner majority stuff
    t0 = time.time()
    picks = range(0, len(ds), step)
    for k, i in enumerate(picks):
        info = ds.data_infos[i]
        data = scatter(collate([ds[i]], samples_per_gpu=1), [0])[0]
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        seg2d = cap['seg'][:6].argmax(1).cpu().numpy()
        m = data['img_metas']
        while isinstance(m, (list, tuple)):
            m = m[0]
        occ2img = np.asarray(m['lidar2img'][:6], np.float64) @ np.asarray(m['ego2lidar'])
        hw = m['img_shape'][0][:2]
        sem, inst, mask = load_gt('data/nuscenes/occ3d_panoptic_tc', info)
        p = np.load(f'{pred_dir}/{info["token"]}.npz')
        psem = pred_from_sparse(dict(occ_loc=p['occ_loc_0'], sem_pred=p['sem_pred_0']))[0]
        idx = np.argwhere(mask & (sem != FREE))
        cls = sem[tuple(idx.T)]
        gt2d = render_labels(idx, cls.astype(np.uint8), occ2img, hw)
        lab = gt2d != 255
        np.add.at(conf2d, (gt2d[lab], seg2d[lab]), 1)
        glift = lift(render_index(idx, occ2img, hw), seg2d, len(idx))           # true visibility
        pidx = np.argwhere(psem != FREE)
        plift_dense = np.full(sem.shape, -1, np.int64)
        plift_dense[tuple(pidx.T)] = lift(render_index(pidx, occ2img, hw), seg2d, len(pidx))
        plift = plift_dense[tuple(idx.T)]                                         # predicted visibility
        rcls = psem[tuple(idx.T)]
        comb = np.where(plift >= 0, plift, rcls)
        gcomb = np.where(glift >= 0, glift, rcls)
        vis, pvis = glift >= 0, plift >= 0
        for c in range(S):
            on = cls == c
            vox[c] += [on.sum(), (on & vis).sum(), (on & vis & (rcls == c)).sum(), (on & vis & (glift == c)).sum(),
                       (on & pvis).sum(), (on & pvis & (rcls == c)).sum(), (on & pvis & (plift == c)).sum(),
                       (on & (rcls == c)).sum(), (on & (comb == c)).sum()]
        ids = inst[tuple(idx.T)]
        for g in np.unique(ids[(ids > 0) & (cls >= 1) & (cls <= 10)]):
            on = ids == g
            c = np.bincount(cls[on], minlength=S).argmax()
            r = rcls[on][rcls[on] != FREE]
            rm = np.bincount(r, minlength=S + 1).argmax() if len(r) else FREE
            cm_ = comb[on][comb[on] != FREE]
            cm = np.bincount(cm_, minlength=S + 1).argmax() if len(cm_) else FREE
            gm_ = gcomb[on][gcomb[on] != FREE]
            gm = np.bincount(gm_, minlength=S + 1).argmax() if len(gm_) else FREE
            obj[c] += [1, rm == c, cm == c, gm == c, rm >= 11 and rm != FREE]
        if k % 50 == 0:
            print(f'{k + 1}/{len(picks)} samples, {time.time() - t0:.0f}s', flush=True)
    print(f'\n2D head on the current views, {len(picks)} val samples: per true class, recall and top confusions')
    for c in range(S):
        n = conf2d[c].sum()
        top = np.argsort(-conf2d[c])[:3]
        print(f'  {NAMES[c]:9s} {n:9d} cells: recall {100 * conf2d[c, c] / max(n, 1):5.1f}% | ' +
              ', '.join(f'{NAMES[j]} {100 * conf2d[c, j] / max(n, 1):.0f}%' for j in top if j != c))
    print('\nvoxels at 0 s (camera-visible, occupied), per true class: share shown in a view (true z-buffer) and the'
          '\nrefiner vs the 2D class lifted onto them; then with the refined prediction\'s z-buffer; then all voxels:'
          '\nrefiner vs combined (lifted class where the prediction shows the voxel, the refiner\'s elsewhere)')
    print(f'  {"class":9s} {"voxels":>8s} {"shown":>6s} {"ref":>5s} {"2D":>5s} | {"pshown":>6s} {"ref":>5s} {"2D":>5s} |'
          f' {"ref":>5s} {"comb":>5s}')
    for c in range(S):
        a, v, rv, lv, pv, rpv, lpv, ra, ca = vox[c]
        pct = lambda x, y: 100 * x / max(y, 1)  # noqa: E731
        print(f'  {NAMES[c]:9s} {a:8d} {pct(v, a):5.1f}% {pct(rv, v):5.1f} {pct(lv, v):5.1f} | {pct(pv, a):5.1f}%'
              f' {pct(rpv, pv):5.1f} {pct(lpv, pv):5.1f} | {pct(ra, a):5.1f} {pct(ca, a):5.1f}')
    print('\nobjects at 0 s, per true class: majority class right, refiner vs combined (prediction\'s z-buffer) vs'
          ' combined (true z-buffer); refiner majority stuff')
    rows = [(NAMES[c], obj[c]) for c in range(1, 11)] + [('all', obj[1:11].sum(0))]
    for name, (n, r, cm, gm, st) in rows:
        print(f'  {name:9s} {n:6d}: refiner {100 * r / max(n, 1):5.1f}%  combined {100 * cm / max(n, 1):5.1f}%'
              f'  true-z {100 * gm / max(n, 1):5.1f}%  (refiner stuff {100 * st / max(n, 1):4.1f}%)')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], *[int(a) for a in sys.argv[4:]])

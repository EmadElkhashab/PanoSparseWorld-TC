#!/usr/bin/env python3
"""Can an anchor of the released SparseWorld-TC stand for one class and one object? (19 Oct)

Premises of the "anchors as thing/stuff queries" idea, measured per frame on the frozen trunk:
- class purity: of an anchor's confident points (top class score above --score-thr), the share
  with the anchor's majority class, and how many anchors mix thing and stuff classes;
- instance purity: of an anchor's points that land in GT object voxels, the share on its
  dominant object (for anchors with at least --min-points such points);
- coverage: how many anchors cover an object, and the share of the object's points that
  come from its dominant anchor.

Runs the frozen model on consecutive val samples (online test mode).
Usage: python tools/panoptic/check_anchor_purity.py --num 300
"""
import argparse
import importlib
import os.path as osp
import sys

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint

sys.path.insert(0, '.')
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_panoptic import frame_targets  # noqa: E402

PC_MIN, VOXEL, GRID = np.array([-40.0, -40.0, -1.0]), 0.4, np.array([200, 200, 16])
THINGS = set(range(1, 11))  # Occ3D classes 1-10 get instance IDs


def frame_stats(points, scores, inst_grid, score_thr, min_points):
    """Per-anchor purities and per-object coverage for one frame. points [A, P, 3] in metres,
    scores [A, P, C] (sigmoid)."""
    A, P, _ = points.shape
    top, cls = scores.max(-1), scores.argmax(-1)
    class_purity, mixed = [], []
    for a in range(A):
        c = cls[a][top[a] > score_thr]
        if len(c) < min_points:
            continue
        counts = np.bincount(c, minlength=scores.shape[-1])
        class_purity.append(counts.max() / len(c))
        things = sum(counts[k] for k in THINGS if k < len(counts))
        mixed.append(0.1 < things / len(c) < 0.9)
    vox = np.floor((points.reshape(-1, 3) - PC_MIN) / VOXEL).astype(np.int64)
    ok = np.all((vox >= 0) & (vox < GRID), axis=1)
    ids = np.zeros(len(vox), np.int64)
    ids[ok] = inst_grid[tuple(vox[ok].T)]
    ids = ids.reshape(A, P)
    inst_purity, per_object = [], {}
    for a in range(A):
        on = ids[a][ids[a] > 0]
        if len(on) < min_points:
            continue
        u, n = np.unique(on, return_counts=True)
        inst_purity.append(n.max() / len(on))
        for i, k in zip(u.tolist(), n.tolist()):
            per_object.setdefault(i, []).append(k)
    anchors_per_object = [len(v) for v in per_object.values()]
    dominant_share = [max(v) / sum(v) for v in per_object.values()]
    return class_purity, mixed, inst_purity, anchors_per_object, dominant_share


SHARES = (0.0, 0.05, 0.1, 0.25, 0.5)  # 0 = every anchor with a point on the object
TOP_M = (4, 8, 16)


def two_level_stats(points, inst_grid, sem_grid, min_points, keep=None):
    """Ceiling of instance masks in two levels for one frame (19 Oct): a mask over anchors first,
    then over the selected anchors' points. Per object with at least min_points points: the share
    of its points kept when the anchor level selects every anchor whose share of points on the
    object reaches a threshold, or the top M anchors by that share; how many anchors that takes;
    and the share of the selected anchors' points that are not on the object, which the point
    level must reject. keep [A, P]: only these points count (--kept-only: the trunk's own filter)."""
    A, P, _ = points.shape
    vox = np.floor((points.reshape(-1, 3) - PC_MIN) / VOXEL).astype(np.int64)
    ok = np.all((vox >= 0) & (vox < GRID), axis=1)
    if keep is not None:
        ok &= keep.reshape(-1)
    ids = np.zeros(len(vox), np.int64)
    ids[ok] = inst_grid[tuple(vox[ok].T)]
    ids = ids.reshape(A, P)
    n_a = ok.reshape(A, P).sum(1)
    rows = []
    for g in np.unique(ids[ids > 0]).tolist():
        n_ag = (ids == g).sum(1)
        if n_ag.sum() < min_points:
            continue
        share = n_ag / np.maximum(n_a, 1)
        row = dict(cls=int(np.bincount(sem_grid[inst_grid == g]).argmax()))
        for s in SHARES:
            sel = (n_ag > 0) & (share >= s)
            row[('recall', s)] = n_ag[sel].sum() / n_ag.sum()
            row[('anchors', s)] = sel.sum()
            row[('reject', s)] = 1 - n_ag[sel].sum() / n_a[sel].sum() if sel.any() else np.nan
        top = np.argsort(-share)
        for m in TOP_M:
            row[('top', m)] = n_ag[top[:m]].sum() / n_ag.sum()
        rows.append(row)
    return rows


def print_two_level(rows, step):
    for name, keep in (('all', None), ('car', 4), ('pedestrian', 7), ('barrier', 1)):
        r = [x for x in rows if keep is None or x['cls'] == keep]
        if not r:
            continue
        mean = lambda key: np.nanmean([x[key] for x in r])  # objects without a selected anchor have no reject share
        fmt = lambda kind, scale, f: ' / '.join(f.format(mean((kind, s)) * scale) for s in SHARES)
        print(f'{step * 0.5:g} s {name} ({len(r)} objects) | anchors with share >= 0 / 5 / 10 / 25 / 50%: '
              f'keep {fmt("recall", 100, "{:.0f}")}% of the object, {fmt("anchors", 1, "{:.1f}")} anchors, '
              f'{fmt("reject", 100, "{:.0f}")}% of their points off it | top 4 / 8 / 16 anchors keep '
              + ' / '.join(f'{mean(("top", m)) * 100:.0f}' for m in TOP_M) + '%', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default='configs/sw-tc.py')
    ap.add_argument('--weights', default='configs/sw-tc-small.pth')
    ap.add_argument('--gt-root', default='data/nuscenes/occ3d_panoptic_tc')
    ap.add_argument('--num', type=int, default=300, help='first N val samples, in order')
    ap.add_argument('--score-thr', type=float, default=0.5, help='a point counts when its top class score exceeds this')
    ap.add_argument('--min-points', type=int, default=3)
    ap.add_argument('--two-level', action='store_true', help='the ceiling of masks over anchors, then points')
    ap.add_argument('--kept-only', action='store_true',
                    help='with --two-level: only the points the trunk keeps (score above --score-thr, within 3 m '
                         'of the anchor centre), which alone make voxels')
    args = ap.parse_args(argv)

    importlib.import_module('models')
    importlib.import_module('loaders')
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model

    cfg = Config.fromfile(args.config)
    model = build_model(cfg.model)
    load_checkpoint(model, args.weights, map_location='cpu')
    model.cuda().eval()
    captured = {}
    model.pts_bbox_head.register_forward_hook(lambda m, i, o: captured.update(outs=o))
    ds = build_dataset(cfg.data.val)
    head = model.pts_bbox_head
    lo, hi = head.pc_range[:3].cpu().numpy(), head.pc_range[3:].cpu().numpy()
    steps = cfg.future_frames

    stats = {k: [[] for _ in steps] for k in ('class_purity', 'mixed', 'inst_purity', 'anchors', 'share')}
    two_level = [[] for _ in steps]
    for i in range(min(args.num, len(ds))):
        data = scatter(collate([ds[i]], samples_per_gpu=1), [0])[0]
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        pts = captured['outs']['all_refine_pts'][-1].float().cpu().numpy() * (hi - lo) + lo        # [T, A, P, 3]
        scores = captured['outs']['all_cls_scores'][-1].float().sigmoid().cpu().numpy()          # [T, A, P, C]
        for k, j in frame_targets(ds.data_infos, i, steps):
            info = ds.data_infos[j]
            labels = np.load(osp.join(args.gt_root, info['scene_name'], info['token'], 'labels.npz'))
            grid = labels['instances']
            if args.two_level:
                keep = None
                if args.kept_only:  # the trunk's filter: occupancy (the class sum) with occupancy='anchor'
                    occ_cfg = cfg.model.get('test_cfg', {}).get('pts', {}).get('occupancy')
                    keep = ((scores[k].sum(-1) if occ_cfg == 'anchor' else scores[k].max(-1)) > args.score_thr) \
                        & (np.linalg.norm(pts[k] - pts[k].mean(1, keepdims=True), axis=-1) < 3.0)
                two_level[k].extend(two_level_stats(pts[k], grid.astype(np.int64), labels['semantics'], args.min_points, keep))
                continue
            for key, values in zip(('class_purity', 'mixed', 'inst_purity', 'anchors', 'share'),
                                   frame_stats(pts[k], scores[k], grid.astype(np.int64), args.score_thr, args.min_points)):
                stats[key][k].extend(values)

    if args.two_level:
        for k, step in enumerate(steps):
            print_two_level(two_level[k], step)
        return
    for k, step in enumerate(steps):
        s = {key: np.asarray(v[k], float) for key, v in stats.items()}
        print(f'{step * 0.5:g} s | class purity: mean {s["class_purity"].mean() * 100:.0f}%, '
              f'anchors at >= 90% {np.mean(s["class_purity"] >= 0.9) * 100:.0f}%, mixing things and stuff '
              f'{s["mixed"].mean() * 100:.0f}% | instance purity: mean {s["inst_purity"].mean() * 100:.0f}%, '
              f'anchors at >= 90% {np.mean(s["inst_purity"] >= 0.9) * 100:.0f}% | anchors per object: mean '
              f'{s["anchors"].mean():.1f}, median {np.median(s["anchors"]):.0f} | dominant anchor\'s share of an object: '
              f'mean {s["share"].mean() * 100:.0f}%', flush=True)


if __name__ == '__main__':
    main()

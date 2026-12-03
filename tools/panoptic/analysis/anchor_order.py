#!/usr/bin/env python3
"""Do SparseWorld-TC's queries keep their order over the forecast frames? (18 Nov, the supervisor's note 2.)

The trunk forecasts every frame (0, 1, 2, 3 s) from the same 600 learned anchors, plus the frame's time embedding and
the ego plan; its temporal attention mixes all frames' anchors and nothing ties anchor q of one frame to anchor q of
another. If anchor q still covers the same region, or the same object, in every frame, then a token per anchor and
frame (600 per timestamp) would carry an object's ID for free; if not, IDs need matching.

Two parts:
  patch(model, cfg): for infer_sweep.py --patch tools.panoptic.analysis.anchor_order. After each forward pass it writes
      $ANCHOR_DUMP_DIR/<token>.npz: per layer, frame and anchor the centroid of its points (metres, that frame's ego
      frame) `cent` [L, F, Q, 3], and from the last layer every 8th point `pts` [F, Q, P/8, 3] with its most probable
      class `cls` [F, Q, P/8] (0-based Occ3D classes 0..16, 16 = free).
  main(): reads the dumps beside PanoBench's labels and prints, per pair of consecutive frames,
      - how far each anchor's centroid moves, in the current (0 s) ego frame (a fixed place in the world: about 0) and
        in each frame's own ego frame (a fixed place around the car: about 0);
      - order kept: the share of anchors whose nearest anchor of the previous frame (centroids in the current ego
        frame) is themselves;
      - the same object: of the anchors whose points lie mostly (at least half) on one labelled object in the
        previous frame, the share that lie mostly on that same object (by its ID) in the next frame, beside the share
        for which some other anchor does (the object is still held, by another index).
Usage:
  ANCHOR_DUMP_DIR=DIR python tools/panoptic/infer_sweep.py CONFIG CKPT a:b --infos PKL --no-score \\
      --patch tools.panoptic.analysis.anchor_order --save-dir DIR/preds '{}'
  python tools/panoptic/analysis/anchor_order.py DIR [--infos PKL]
"""
import argparse
import glob
import os
import os.path as osp
import sys

import numpy as np

GT_ROOT = 'data/panobench/canonical_occ/panobench_nuscenes/vs_0.4'
LO = np.array([-40.0, -40.0, -2.0])
VOXEL = 0.4
GRID = (200, 200, 16)


# ---------------------------------------------------------------- the dump (GPU, inside infer_sweep.py)
def patch(model, cfg):
    import torch
    from models.bbox.utils import decode_points

    head = model.pts_bbox_head
    out_dir = os.environ['ANCHOR_DUMP_DIR']
    os.makedirs(out_dir, exist_ok=True)
    pc_range = head.pc_range if torch.is_tensor(getattr(head, 'pc_range', None)) else torch.tensor(cfg.point_cloud_range)
    forward = head.forward

    def wrapped(*args, **kwargs):
        outs = forward(*args, **kwargs)
        token = getattr(model, 'sample_token', None)
        if token is None:
            return outs
        with torch.no_grad():
            pr = pc_range.to(outs['all_refine_pts'][-1].device).float()
            pts = [decode_points(p.float(), pr) for p in outs['all_refine_pts']]           # L x [B*F, Q, P, 3]
            cent = torch.stack([p.mean(2) for p in pts])                                    # [L, F, Q, 3] (B = 1)
            last = pts[-1][:, :, ::8]                                                       # [F, Q, P/8, 3]
            cls = outs['all_cls_scores'][-1][:, :, ::8].argmax(-1)                         # [F, Q, P/8]
        np.savez_compressed(osp.join(out_dir, token + '.npz'), cent=cent.cpu().numpy().astype(np.float32),
                            pts=last.cpu().numpy().astype(np.float16), cls=cls.cpu().numpy().astype(np.uint8))
        return outs

    head.forward = wrapped


# ---------------------------------------------------------------- the measures (CPU)
def to_current(cent, poses):
    """cent [F, Q, 3] in each frame's own ego frame -> [F, Q, 3] in frame 0's; poses: per frame (R [3, 3], t [3]),
    ego to global."""
    R0, t0 = poses[0]
    out = []
    for c, (R, t) in zip(cent, poses):
        g = c @ R.T + t                       # global
        out.append((g - t0) @ R0)             # = R0^T (g - t0), row-wise
    return np.stack(out)


def nearest_is_self(a, b):
    """Anchor centroids a [Q, 3] (previous frame) and b [Q, 3] (next frame), in one frame: for each anchor q of b,
    whether the nearest centroid of a is q's own. Returns a bool [Q]."""
    d = ((b[:, None, :] - a[None, :, :]) ** 2).sum(-1)       # [Q (next), Q (previous)]
    return d.argmin(1) == np.arange(len(b))


def majority_object(pts, inst, min_share=0.5):
    """The labelled object most of an anchor's points lie on: pts [Q, K, 3] (metres, the frame's ego frame), inst
    [X, Y, Z] IDs (0 = none). Returns [Q] IDs, 0 where no object holds at least min_share of its points."""
    idx = np.floor((pts - LO) / VOXEL).astype(np.int64)
    ok = np.all((idx >= 0) & (idx < np.array(inst.shape)), -1)
    ids = np.zeros(pts.shape[:2], np.int64)
    ids[ok] = inst[tuple(idx[ok].T)]
    # per point, how many of its anchor's points share its object (0 for no object); the most shared one wins, the
    # smallest ID on a tie
    counts = ((ids[:, :, None] == ids[:, None, :]) & (ids[:, :, None] > 0)).sum(-1)       # [Q, K]
    k = (counts.astype(np.int64) * 10 ** 6 - ids).argmax(1)
    rows = np.arange(len(pts))
    return np.where(counts[rows, k] >= min_share * pts.shape[1], ids[rows, k], 0)


def sample_stats(dump, poses, insts):
    """Per pair of consecutive frames (k-1, k): lists of anchor values for one sample. dump: the npz arrays; poses and
    insts: per frame of the sample (insts may be None)."""
    cent = dump['cent'][-1].astype(np.float64)                       # [F, Q, 3], last layer
    cur = to_current(cent, poses)
    rows = []
    for k in range(1, len(poses)):
        row = dict(move_world=np.linalg.norm(cur[k] - cur[k - 1], axis=-1),
                   move_ego=np.linalg.norm(cent[k] - cent[k - 1], axis=-1),
                   self_nearest=nearest_is_self(cur[k - 1], cur[k]))
        if insts is not None:
            a = majority_object(dump['pts'][k - 1].astype(np.float64), insts[k - 1])
            b = majority_object(dump['pts'][k].astype(np.float64), insts[k])
            on = a > 0
            row.update(on_object=on, same_object=on & (a == b), held_by_any=on & np.isin(a, b[b > 0]))
        rows.append(row)
    return rows


def main(argv=None):
    sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), '..'))
    from eval_panoptic import frame_targets, load_gt
    from analysis.moving_breakdown import load_poses

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dump_dir')
    ap.add_argument('--infos', default='data/nuscenes/nuscenes_infos_val_sweep_occ.pkl')
    ap.add_argument('--future-frames', type=int, nargs='+', default=[0, 2, 4, 6])
    args = ap.parse_args(argv)
    infos = load_poses(args.infos)
    index = {e['token']: i for i, e in enumerate(infos)}
    acc = {}
    files = sorted(glob.glob(osp.join(args.dump_dir, '*.npz')))
    for f in files:
        i = index[osp.basename(f)[:-4]]
        targets = frame_targets(infos, i, args.future_frames)
        if len(targets) < len(args.future_frames):
            continue
        dump = dict(np.load(f))
        poses = [(infos[j]['R'], infos[j]['t']) for _, j in targets]
        insts = [load_gt(GT_ROOT, infos[j])[1] for _, j in targets]
        for k, row in enumerate(sample_stats(dump, poses, insts), 1):
            for key, v in row.items():
                acc.setdefault((k, key), []).append(v)
    n = len(acc[(1, 'move_world')])
    print(f'{n} samples with all four frames; anchors per frame {acc[(1, "move_world")][0].shape[0]}; last layer.')
    print('| Frames | Centroid move, world (median / 90th pct, m) | Centroid move, own ego frame (median / 90th pct, m) '
          '| Nearest previous anchor is itself | Anchors on an object | Same object next frame | Object held by any anchor |')
    print('|---|---|---|---|---|---|---|')
    for k in range(1, len(args.future_frames)):
        cat = {key: np.concatenate(acc[(k, key)]) for key in ('move_world', 'move_ego', 'self_nearest', 'on_object',
                                                              'same_object', 'held_by_any')}
        on = cat['on_object'].sum()
        print(f'| {k - 1} -> {k} | {np.median(cat["move_world"]):.2f} / {np.percentile(cat["move_world"], 90):.2f} '
              f'| {np.median(cat["move_ego"]):.2f} / {np.percentile(cat["move_ego"], 90):.2f} '
              f'| {100 * cat["self_nearest"].mean():.1f}% | {100 * cat["on_object"].mean():.1f}% '
              f'| {100 * cat["same_object"].sum() / max(on, 1):.1f}% | {100 * cat["held_by_any"].sum() / max(on, 1):.1f}% |',
              flush=True)


if __name__ == '__main__':
    main()

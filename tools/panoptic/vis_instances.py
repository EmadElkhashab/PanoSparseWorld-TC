#!/usr/bin/env python3
"""Bird's-eye renders of the panoptic labels, for the visual check of WP1.

Each PNG shows one val sample's sequence at 0, 1, 2 and 3 s. Stuff is drawn in muted
Occ3D class colours; every instance gets its own strong colour and its ID at its centre,
so an ID can be followed across the frames. Thing voxels without an ID (void) are black,
and columns the cameras don't see are faded. The ego car sits at the centre, facing up.

Usage: python tools/panoptic/vis_instances.py --num 20 [--extent 25] --out work_dirs/labels/vis
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from eval_panoptic import KEYFRAME_DT, frame_targets, load_gt, load_infos  # noqa: E402
from panoptic_metrics import FREE_CLASS, THING_CLASSES  # noqa: E402

# Occ3D palette for classes 0-16 (RGB)
CLASS_RGB = np.array([
    (0, 0, 0), (255, 120, 50), (255, 192, 203), (255, 255, 0), (0, 150, 245), (0, 255, 255),
    (200, 180, 0), (255, 0, 0), (255, 240, 150), (135, 60, 0), (160, 32, 240), (255, 0, 255),
    (139, 137, 137), (75, 0, 75), (150, 240, 80), (230, 230, 250), (0, 175, 0),
], dtype=float) / 255
INSTANCE_RGB = np.concatenate([plt.get_cmap(n).colors for n in ("tab10", "Dark2", "Set1")])  # strong only


def bev(sem: np.ndarray, inst: np.ndarray, cam: np.ndarray):
    """RGB image (rows: x forward, up; columns: y left, left) and instance centres in pixels."""
    occ = sem != FREE_CLASS
    thing = np.isin(sem, THING_CLASSES)
    z = sem.shape[2]
    top = z - 1 - np.argmax(occ[:, :, ::-1], axis=2)               # topmost occupied voxel
    top_thing = z - 1 - np.argmax(thing[:, :, ::-1], axis=2)       # topmost thing voxel
    use = np.where(thing.any(2), top_thing, top)
    xi, yi = np.indices(sem.shape[:2])
    cls, ids, vis = sem[xi, yi, use], inst[xi, yi, use], cam[xi, yi, use]

    rgb = np.ones(sem.shape[:2] + (3,))
    stuff = occ.any(2) & ~np.isin(cls, THING_CLASSES)
    rgb[stuff] = 0.45 * CLASS_RGB[cls[stuff]] + 0.55                 # muted
    has_id = np.isin(cls, THING_CLASSES) & (ids > 0)
    rgb[has_id] = INSTANCE_RGB[(ids[has_id] * 7) % len(INSTANCE_RGB)]
    rgb[np.isin(cls, THING_CLASSES) & (ids == 0)] = 0.0             # void
    rgb[~vis] = 0.5 * rgb[~vis] + 0.5                                # not seen by the cameras
    centres = {int(i): np.argwhere(ids == i).mean(0) for i in np.unique(ids[has_id])}
    n = sem.shape[0] - 1
    return rgb[::-1, ::-1], {i: (n - c[1], n - c[0]) for i, c in centres.items()}  # (col, row)


def render(infos, gt_root, i, future_frames, path, extent=25.0):
    targets = frame_targets(infos, i, future_frames)
    fig, axes = plt.subplots(1, len(targets), figsize=(4.6 * len(targets), 5.0))
    for ax, (k, j) in zip(np.atleast_1d(axes), targets):
        sem, inst, cam = load_gt(gt_root, infos[j])
        img, centres = bev(sem, inst, cam)
        half = int(round(extent / 0.4))                 # crop to +-extent metres around the ego car
        lo, hi = img.shape[0] // 2 - half, img.shape[0] // 2 + half
        ax.imshow(img[lo:hi, lo:hi], interpolation="nearest")
        for iid, (col, row) in centres.items():
            if lo <= col < hi and lo <= row < hi:
                ax.text(col - lo, row - lo, str(iid), fontsize=7, ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
        ax.plot([half - 0.5], [half - 0.5], marker="^", color="k", markersize=6)
        ax.set_title(f"{future_frames[k] * KEYFRAME_DT:g} s", fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"{infos[i]['scene_name']}  {infos[i]['token']}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--infos", default="data/nuscenes/nuscenes_infos_val_sweep_occ.pkl")
    ap.add_argument("--gt-root", default="data/nuscenes/occ3d_panoptic_tc")
    ap.add_argument("--future-frames", type=int, nargs="+", default=[0, 2, 4, 6])
    ap.add_argument("--num", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extent", type=float, default=25.0, help="metres shown around the ego car (max 40)")
    ap.add_argument("--out", default="work_dirs/labels/vis")
    args = ap.parse_args(argv)

    infos = load_infos(args.infos)
    full = [i for i in range(len(infos))
            if len(frame_targets(infos, i, args.future_frames)) == len(args.future_frames)]
    os.makedirs(args.out, exist_ok=True)
    for n, i in enumerate(sorted(random.Random(args.seed).sample(full, args.num))):
        path = osp.join(args.out, f"{n:02d}_{infos[i]['scene_name']}_{infos[i]['token'][:8]}.png")
        render(infos, args.gt_root, i, args.future_frames, path, args.extent)
        print(path, flush=True)


if __name__ == "__main__":
    main()

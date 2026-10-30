#!/usr/bin/env python3
"""Time-consistent panoptic labels for Occ3D-nuScenes.

Every thing-class voxel in Occ3D-nuScenes `semantics` gets the instance ID of the
nuScenes box (same class) that contains its center. IDs come from the box's
`instance_token`, mapped to one integer per scene, so an object keeps the same ID
in every keyframe of its scene. That is what VPQ and tube-query training need.

Assignment follows SparseOcc's gen_instance_info.py, with two changes:
  1. IDs come from instance_token (SparseOcc numbers boxes per frame, so its IDs
     change between frames).
  2. Overlapping boxes: the nearest box center wins (SparseOcc: first box wins).
  Pass 1: voxels inside a same-class box (optionally grown by --margin).
  Pass 2: leftover thing voxels go to the nearest same-class box grown by
          --fallback-enlarge metres in w, l and h (SparseOcc uses 0.8).
Growing a box by g metres adds g/2 per side. On 20 val scenes, pass 1 labels 75%
of the thing voxels and the 0.8 m fallback the rest (tools/panoptic/analyse_labels.py).
Thing voxels still unassigned stay 0 and count as void in evaluation.
Stuff voxels keep instance 0 (the metrics read stuff from `semantics`).

Output per keyframe, mirroring the Occ3D layout:
  <out>/<scene_name>/<sample_token>/labels.npz
      semantics, mask_lidar, mask_camera   (copied from Occ3D)
      instances                            uint16 (200, 200, 16), 0 = none
  <out>/<scene_name>/id_map.json           instance_token -> integer ID
  <out>/stats.jsonl                        one line of label statistics per keyframe;
                                           mean_box_fill = voxels inside each box (pass 1)
                                           x voxel volume / box volume

Frame convention (matches SparseOcc's script): Occ3D-nuScenes voxels live in the
ego frame of the keyframe, range [-40, 40] x [-40, 40] x [-1, 5.4] m, 0.4 m voxels.
Boxes are moved from the global frame into that ego frame with the LIDAR_TOP
sample_data's ego pose.

Usage:
  python tools/panoptic/gen_panoptic_occ3d.py --nusc-root data/nuscenes --occ-root data/nuscenes/gts \
      --out data/nuscenes/occ3d_panoptic_tc --workers 16 [--scenes scene-0061 scene-0103]
Requires: nuscenes-devkit, pyquaternion, numpy.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import os.path as osp
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

OCC3D_CLASSES = (
    "others", "barrier", "bicycle", "bus", "car", "construction_vehicle",
    "motorcycle", "pedestrian", "traffic_cone", "trailer", "truck",
    "driveable_surface", "other_flat", "sidewalk", "terrain", "manmade",
    "vegetation", "free",
)
THING_CLASSES = tuple(range(1, 11))
PC_RANGE = (-40.0, -40.0, -1.0, 40.0, 40.0, 5.4)
GRID = (200, 200, 16)

# nuScenes category -> Occ3D class, i.e. the nuScenes detection mapping that
# SparseOcc gets through mmdet3d's gt_names. Other categories (emergency
# vehicles, animals, debris, ...) get no box here.
CATEGORY_TO_OCC3D = {
    "movable_object.barrier": 1,
    "vehicle.bicycle": 2,
    "vehicle.bus.bendy": 3,
    "vehicle.bus.rigid": 3,
    "vehicle.car": 4,
    "vehicle.construction": 5,
    "vehicle.motorcycle": 6,
    "human.pedestrian.adult": 7,
    "human.pedestrian.child": 7,
    "human.pedestrian.construction_worker": 7,
    "human.pedestrian.police_officer": 7,
    "movable_object.trafficcone": 8,
    "vehicle.trailer": 9,
    "vehicle.truck": 10,
}


@dataclass
class Box3D:
    center: np.ndarray    # (3,) ego frame, metres
    wlh: np.ndarray       # (3,) width, length, height (nuScenes order)
    rotation: np.ndarray  # (3, 3) box-to-ego rotation; box x axis = heading (length)
    cls: int              # Occ3D class index
    inst_id: int          # per-scene integer ID


class TokenMap:
    """instance_token -> stable integer ID (1, 2, ...) within one scene."""

    def __init__(self) -> None:
        self.map: Dict[str, int] = {}

    def __call__(self, token: str) -> int:
        if token not in self.map:
            if len(self.map) >= np.iinfo(np.uint16).max:
                raise OverflowError("more than 65535 instances in one scene")
            self.map[token] = len(self.map) + 1
        return self.map[token]


def voxel_centers(grid: Sequence[int] = GRID, pc_range: Sequence[float] = PC_RANGE) -> np.ndarray:
    """(X, Y, Z, 3) voxel-center coordinates in metres."""
    lo, hi = np.asarray(pc_range[:3], float), np.asarray(pc_range[3:], float)
    size = (hi - lo) / np.asarray(grid, float)
    axes = [lo[d] + (np.arange(grid[d]) + 0.5) * size[d] for d in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def inside_box(points: np.ndarray, box: Box3D, enlarge: float = 0.0) -> np.ndarray:
    """Points (N, 3) inside the box after growing w, l and h by `enlarge` metres."""
    local = (points - box.center) @ box.rotation  # row-wise R^T (p - c)
    w, l, h = np.asarray(box.wlh, float) + enlarge
    return (
        (np.abs(local[:, 0]) <= l / 2)
        & (np.abs(local[:, 1]) <= w / 2)
        & (np.abs(local[:, 2]) <= h / 2)
    )


def _near(points: np.ndarray, box: Box3D, enlarge: float) -> np.ndarray:
    """Cheap pre-filter: points within the box's bounding sphere."""
    r = 0.5 * float(np.linalg.norm(np.asarray(box.wlh, float) + enlarge))
    return np.all(np.abs(points - box.center) <= r, axis=1)


def assign_instances(
    sem: np.ndarray,
    boxes: Sequence[Box3D],
    centers: Optional[np.ndarray] = None,
    margin: float = 0.0,
    fallback_enlarge: float = 0.8,
    thing_classes: Sequence[int] = THING_CLASSES,
    pc_range: Sequence[float] = PC_RANGE,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Instance IDs for the thing voxels of one keyframe, plus label statistics."""
    sem = np.asarray(sem)
    if centers is None:
        centers = voxel_centers(sem.shape, pc_range)
    flat = sem.reshape(-1)
    pts = centers.reshape(-1, 3)
    inst = np.zeros(flat.shape, dtype=np.uint16)
    things = np.nonzero(np.isin(flat, np.asarray(thing_classes)))[0]
    tpts, tcls = pts[things], flat[things]

    # Pass 1: inside a same-class box; nearest center wins on overlap.
    best = np.full(things.shape, np.inf)
    tid = np.zeros(things.shape, dtype=np.uint16)
    for b in boxes:
        cand = np.nonzero((tcls == b.cls) & _near(tpts, b, margin))[0]
        if cand.size == 0:
            continue
        cand = cand[inside_box(tpts[cand], b, margin)]
        d = np.sum((tpts[cand] - b.center) ** 2, axis=1)
        win = d < best[cand]
        best[cand[win]] = d[win]
        tid[cand[win]] = b.inst_id
    pass1 = int(np.count_nonzero(tid))
    in_box = tid.copy()  # pass-1 IDs: the voxels inside each box

    # Pass 2: leftovers go to the nearest same-class box, grown.
    if fallback_enlarge > 0:
        left = np.nonzero(tid == 0)[0]
        best2 = np.full(left.shape, np.inf)
        for b in boxes:
            cand = np.nonzero((tcls[left] == b.cls) & _near(tpts[left], b, fallback_enlarge))[0]
            if cand.size == 0:
                continue
            cand = cand[inside_box(tpts[left][cand], b, fallback_enlarge)]
            d = np.sum((tpts[left][cand] - b.center) ** 2, axis=1)
            win = d < best2[cand]
            best2[cand[win]] = d[win]
            tid[left[cand[win]]] = b.inst_id
    inst[things] = tid

    # Statistics: void share and how much of each box its own voxels fill
    # (pass 1 only: pass-2 voxels lie outside the box and would push fill past 100%).
    voxel_vol = float(np.prod((np.asarray(pc_range[3:]) - np.asarray(pc_range[:3])) / np.asarray(sem.shape)))
    counts = np.bincount(in_box, minlength=max([b.inst_id for b in boxes], default=0) + 1)
    fills = []
    for b in boxes:
        n = counts[b.inst_id] if b.inst_id < len(counts) else 0
        if n > 0:
            fills.append(n * voxel_vol / float(np.prod(b.wlh)))
    n_things = int(things.size)
    n_void = int(np.count_nonzero(tid == 0))
    stats = {
        "thing_voxels": n_things,
        "void_voxels": n_void,
        "void_share": n_void / n_things if n_things else 0.0,
        "pass2_voxels": int(np.count_nonzero(tid)) - pass1,
        "boxes": len(boxes),
        "boxes_with_voxels": len(fills),
        "mean_box_fill": float(np.mean(fills)) if fills else 0.0,
        "instances": int(len(np.unique(tid[tid > 0]))),
    }
    return inst.reshape(sem.shape), stats


def boxes_for_sample(nusc, sample: dict, token_map: TokenMap) -> List[Box3D]:
    """Same-scene boxes of one keyframe, moved into its ego frame."""
    from pyquaternion import Quaternion

    sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    t = np.asarray(pose["translation"], float)
    q_inv = Quaternion(pose["rotation"]).inverse
    out: List[Box3D] = []
    for ann_token in sample["anns"]:
        ann = nusc.get("sample_annotation", ann_token)
        cls = CATEGORY_TO_OCC3D.get(ann["category_name"])
        if cls is None:
            continue
        box = nusc.get_box(ann_token)  # global frame
        box.translate(-t)
        box.rotate(q_inv)              # ego frame of this keyframe
        out.append(Box3D(
            center=np.asarray(box.center, float).copy(),
            wlh=np.asarray(box.wlh, float).copy(),
            rotation=np.asarray(box.rotation_matrix, float).copy(),
            cls=cls,
            inst_id=token_map(ann["instance_token"]),
        ))
    return out


# One job per scene: (name, [(sample_token, boxes)], id_map, missing, occ_root, out, margin, fallback_enlarge)
SceneJob = Tuple[str, List[Tuple[str, List[Box3D]]], Dict[str, int], int, str, str, float, float]
_CENTERS: Optional[np.ndarray] = None


def scene_jobs(nusc, args: argparse.Namespace) -> Iterator[SceneJob]:
    """Boxes of every keyframe that has Occ3D labels, scene by scene (devkit work stays in this process)."""
    for scene in nusc.scene:
        if args.scenes and scene["name"] not in args.scenes:
            continue
        tmap, samples, missing = TokenMap(), [], 0
        token = scene["first_sample_token"]
        while token:
            sample = nusc.get("sample", token)
            if osp.exists(osp.join(args.occ_root, scene["name"], token, "labels.npz")):
                samples.append((token, boxes_for_sample(nusc, sample, tmap)))
            else:
                missing += 1
            token = sample["next"]
        yield (scene["name"], samples, dict(tmap.map), missing,
               args.occ_root, args.out, args.margin, args.fallback_enlarge)


def _single_thread() -> None:
    """Pool initializer: one BLAS/OpenMP thread per worker, so N workers use N cores, not N x all."""
    global _LIMITS
    from threadpoolctl import threadpool_limits

    _LIMITS = threadpool_limits(1)  # kept alive for the worker's lifetime


_LIMITS = None


def label_scene(job: SceneJob) -> Tuple[str, List[dict], int]:
    """Write one scene's labels and id map; returns (scene name, per-keyframe stats, missing keyframes)."""
    global _CENTERS
    name, samples, id_map, missing, occ_root, out, margin, fallback_enlarge = job
    if _CENTERS is None:
        _CENTERS = voxel_centers()
    rows = []
    for token, boxes in samples:
        data = np.load(osp.join(occ_root, name, token, "labels.npz"))
        sem = data["semantics"]
        inst, st = assign_instances(sem, boxes, _CENTERS, margin, fallback_enlarge)
        dst = osp.join(out, name, token)
        os.makedirs(dst, exist_ok=True)
        np.savez_compressed(osp.join(dst, "labels.npz"), semantics=sem,
                            mask_lidar=data["mask_lidar"], mask_camera=data["mask_camera"],
                            instances=inst)
        st.update(scene=name, sample=token)
        rows.append(st)
    os.makedirs(osp.join(out, name), exist_ok=True)
    with open(osp.join(out, name, "id_map.json"), "w") as fmap:
        json.dump(id_map, fmap)
    return name, rows, missing


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nusc-root", default="data/nuscenes")
    ap.add_argument("--occ-root", default="data/nuscenes/gts", help="folder holding <scene>/<token>/labels.npz")
    ap.add_argument("--out", default="data/nuscenes/occ3d_panoptic_tc")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--scenes", nargs="*", default=None, help="only these scene names (e.g. the 10 mini scenes)")
    ap.add_argument("--margin", type=float, default=0.0, help="pass-1 growth of w, l, h in metres")
    ap.add_argument("--fallback-enlarge", type=float, default=0.8, help="pass-2 growth in metres; 0 disables")
    ap.add_argument("--workers", type=int, default=1, help="scenes labelled in parallel")
    args = ap.parse_args(argv)

    # Fork the workers before the devkit tables load, so each worker stays small.
    pool = mp.get_context("fork").Pool(args.workers, initializer=_single_thread) if args.workers > 1 else None
    try:
        from nuscenes import NuScenes

        nusc = NuScenes(version=args.version, dataroot=args.nusc_root, verbose=False)
        os.makedirs(args.out, exist_ok=True)
        jobs = scene_jobs(nusc, args)
        results = pool.imap(label_scene, jobs) if pool else map(label_scene, jobs)
        totals = {"frames": 0, "missing": 0, "thing_voxels": 0, "void_voxels": 0, "pass2_voxels": 0}
        fills, instances = [], []
        with open(osp.join(args.out, "stats.jsonl"), "w") as fstats:
            for n_scenes, (name, rows, missing) in enumerate(results, 1):
                totals["missing"] += missing
                for st in rows:
                    fstats.write(json.dumps(st) + "\n")
                    totals["frames"] += 1
                    for k in ("thing_voxels", "void_voxels", "pass2_voxels"):
                        totals[k] += st[k]
                    instances.append(st["instances"])
                    if st["boxes_with_voxels"]:
                        fills.append(st["mean_box_fill"])
                if n_scenes % 50 == 0:
                    print(f"{n_scenes} scenes, {totals['frames']} keyframes", flush=True)
    finally:
        if pool:  # all results are consumed here, or an error is on its way up
            pool.terminate()
            pool.join()
    tv = max(totals["thing_voxels"], 1)
    print(f"frames {totals['frames']}, missing Occ3D labels {totals['missing']}")
    print(f"void share {100 * totals['void_voxels'] / tv:.2f}% of thing voxels, "
          f"fallback pass {100 * totals['pass2_voxels'] / tv:.1f}%")
    if fills:
        print(f"mean box fill {100 * float(np.mean(fills)):.1f}%")
    if instances:
        print(f"instances per frame: mean {np.mean(instances):.1f}, "
              f"p99 {np.percentile(instances, 99):.0f}, max {max(instances)}")


if __name__ == "__main__":
    main()

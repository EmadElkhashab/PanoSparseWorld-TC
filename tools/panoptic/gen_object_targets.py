#!/usr/bin/env python3
"""Box targets for the object tokens (design 3, SW-PanoObjects; docs/panoptic_plan.md, 31 Oct), beside the labels.

Per keyframe with panoptic labels: the nuScenes boxes of the 10 thing classes in that keyframe's ego frame, placed as
gen_panoptic_occ3d.py placed them when it gave their voxels IDs, and with the same per-scene IDs (its id_map.json), so a
box and its voxels share an ID in every frame:
  <out>/<scene_name>/<sample_token>/boxes.npz
      centres  float32 (n, 3)  ego frame, metres
      wlh      float32 (n, 3)  width, length, height (nuScenes order)
      yaw      float32 (n,)    heading of the length axis, from ego x towards ego y
      velocity float32 (n, 2)  ego frame, m/s (devkit box_velocity; 0 without neighbours, as baselines.py's B3)
      classes  uint8   (n,)    Occ3D class (1-10)
      ids      uint16  (n,)    the labels' instance IDs
      num_pts  int32   (n,)    LiDAR plus radar points in the box: nuScenes' detection filter, for offline checks
Boxes are training targets and offline checks only; they never enter the model.

PanoBench (--pb-root, 3 Nov): its labels keep an ID per object within a scene but do not name the object's nuScenes
instance. So each box votes with the labels' thing voxels inside it (grown by --margin), per ID over the scene's
keyframes, and the token-ID pairs with the most voxels are taken one to one (match_ids). The boxes go under --out, not
into PanoBench's folders, with the map in <out>/<scene_name>/id_map.json.

  python tools/panoptic/gen_object_targets.py [--scenes scene-0003 ...]
  python tools/panoptic/gen_object_targets.py --pb-root data/panobench/canonical_occ/panobench_nuscenes/vs_0.4
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np

from eval_panoptic import load_panobench
from gen_panoptic_occ3d import CATEGORY_TO_OCC3D, Box3D, inside_box

PB_OUT = "data/panobench/object_targets/vs_0.4"
UNMATCHED = 20000  # PanoBench's IDs (eval_panoptic.load_panobench) are below 11000; tokens without one get 20000, ...


def sample_boxes(nusc, sample: dict, ids: dict) -> dict:
    """The boxes.npz arrays of one keyframe; ids: the scene's instance_token -> ID."""
    from pyquaternion import Quaternion

    sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    t = np.asarray(pose["translation"], float)
    q_inv = Quaternion(pose["rotation"]).inverse
    rows: List[tuple] = []
    for ann_token in sample["anns"]:
        ann = nusc.get("sample_annotation", ann_token)
        cls = CATEGORY_TO_OCC3D.get(ann["category_name"])
        if cls is None:
            continue
        box = nusc.get_box(ann_token)  # global frame
        box.translate(-t)
        box.rotate(q_inv)              # ego frame of this keyframe
        rot = box.rotation_matrix
        velocity = q_inv.rotate(np.nan_to_num(nusc.box_velocity(ann_token)))[:2]
        rows.append((box.center, box.wlh, np.arctan2(rot[1, 0], rot[0, 0]), velocity, cls,
                     ids[ann["instance_token"]], ann["num_lidar_pts"] + ann["num_radar_pts"]))
    cols = list(zip(*rows)) if rows else [[]] * 7
    return dict(centres=np.asarray(cols[0], np.float32).reshape(-1, 3),
                wlh=np.asarray(cols[1], np.float32).reshape(-1, 3),
                yaw=np.asarray(cols[2], np.float32), velocity=np.asarray(cols[3], np.float32).reshape(-1, 2),
                classes=np.asarray(cols[4], np.uint8), ids=np.asarray(cols[5], np.uint16),
                num_pts=np.asarray(cols[6], np.int32))


class _Index(dict):
    """instance_token -> 1, 2, ... in order of first use: sample_boxes' IDs before the match."""

    def __missing__(self, key: str) -> int:
        self[key] = len(self) + 1
        return self[key]


def box_votes(arrays: dict, semantics: np.ndarray, instances: np.ndarray, origin: Sequence[float], voxel: float,
              margin: float) -> List[Counter]:
    """Per box of sample_boxes' arrays: the labels' thing voxels inside it, w, l and h grown by margin metres, counted
    by instance ID."""
    loc = np.argwhere((instances > 0) & (semantics >= 1) & (semantics <= 10))
    ids = instances[tuple(loc.T)]
    points = np.asarray(origin, float) + (loc + 0.5) * voxel
    out = []
    for centre, wlh, yaw in zip(arrays["centres"], arrays["wlh"], arrays["yaw"]):
        c, s = np.cos(yaw), np.sin(yaw)
        box = Box3D(np.asarray(centre, float), wlh, np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), 0, 0)
        near = np.abs(points - box.center).max(1) <= 0.5 * np.linalg.norm(np.asarray(wlh, float) + margin)
        out.append(Counter(ids[near][inside_box(points[near], box, margin)].tolist()))
    return out


def match_ids(votes: Dict[int, Counter]) -> Dict[int, int]:
    """box key -> label ID, one to one, the pairs with the most voxels first; keys left over get UNMATCHED + k."""
    pairs = sorted(((n, key, i) for key, c in votes.items() for i, n in c.items()), key=lambda p: (-p[0], p[1], p[2]))
    ids: Dict[int, int] = {}
    taken = set()
    for _, key, i in pairs:
        if key not in ids and i not in taken:
            ids[key] = i
            taken.add(i)
    for k, key in enumerate(sorted(key for key in votes if key not in ids)):
        ids[key] = UNMATCHED + k
    return ids


def panobench_scene(nusc, scene: dict, pb_root: str, margin: float) -> tuple:
    """One scene's boxes with PanoBench's IDs: [(sample token, arrays)], instance_token -> ID, and its checks."""
    index = _Index()
    frames, votes, id_class = [], defaultdict(Counter), defaultdict(Counter)
    token = scene["first_sample_token"]
    while token:
        sample = nusc.get("sample", token)
        path = osp.join(pb_root, scene["name"], token + ".npz")
        if osp.exists(path):
            arrays = sample_boxes(nusc, sample, index)
            sem, inst, _ = load_panobench(path)
            with np.load(path) as meta:
                origin, voxel = meta["voxel_origin"], float(meta["voxel_size"])
            frame_votes = box_votes(arrays, sem, inst, origin, voxel, margin)
            for key, c in zip(arrays["ids"].tolist(), frame_votes):
                votes[key].update(c)
            things = (inst > 0) & (sem >= 1) & (sem <= 10)
            codes, n = np.unique(inst[things].astype(np.int64) * 100 + sem[things], return_counts=True)
            for code, k in zip(codes.tolist(), n.tolist()):
                id_class[code // 100][code % 100] += k
            frames.append((token, arrays, frame_votes, int(things.sum())))
        token = sample["next"]
    ids = match_ids(votes)
    checks, box_class = Counter(), {}
    for _, arrays, frame_votes, n_things in frames:
        for key, cls, c in zip(arrays["ids"].tolist(), arrays["classes"].tolist(), frame_votes):
            checks["own voxels"] += c.get(ids[key], 0)
            box_class[key] = cls
        checks["thing voxels"] += n_things
        arrays["ids"] = np.asarray([ids[key] for key in arrays["ids"].tolist()], np.uint16)
    matched = {key: i for key, i in ids.items() if i < UNMATCHED}
    checks.update({"tokens": len(ids), "matched": len(matched), "label IDs": len(id_class),
                   "same class": sum(id_class[i].most_common(1)[0][0] == box_class[key] for key, i in matched.items())})
    tokens = {key: t for t, key in index.items()}
    return [(t, a) for t, a, _, _ in frames], {tokens[key]: i for key, i in ids.items()}, checks


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nusc-root", default="data/nuscenes")
    ap.add_argument("--out", default=None,
                    help=f"the panoptic labels' folder (data/nuscenes/occ3d_panoptic_tc); with --pb-root {PB_OUT}")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--pb-root", default=None, help="PanoBench-nuScenes' labels: the boxes take their IDs")
    ap.add_argument("--margin", type=float, default=0.8, help="metres added to w, l and h for PanoBench's votes")
    args = ap.parse_args(argv)
    out = args.out or (PB_OUT if args.pb_root else "data/nuscenes/occ3d_panoptic_tc")

    from nuscenes import NuScenes

    nusc = NuScenes(version=args.version, dataroot=args.nusc_root, verbose=False)
    frames = boxes = 0
    checks = Counter()
    for n, scene in enumerate(nusc.scene, 1):
        if args.scenes and scene["name"] not in args.scenes:
            continue
        if args.pb_root:
            scene_frames, ids, scene_checks = panobench_scene(nusc, scene, args.pb_root, args.margin)
            if not scene_frames:
                continue
            checks.update(scene_checks)
            for token, arrays in scene_frames:
                os.makedirs(osp.join(out, scene["name"], token), exist_ok=True)
                np.savez_compressed(osp.join(out, scene["name"], token, "boxes.npz"), **arrays)
                boxes += len(arrays["ids"])
            frames += len(scene_frames)
            with open(osp.join(out, scene["name"], "id_map.json"), "w") as f:
                json.dump(ids, f)
        else:
            id_file = osp.join(out, scene["name"], "id_map.json")
            if not osp.exists(id_file):
                continue
            with open(id_file) as f:
                ids = json.load(f)
            token = scene["first_sample_token"]
            while token:
                sample = nusc.get("sample", token)
                folder = osp.join(out, scene["name"], token)
                if osp.exists(osp.join(folder, "labels.npz")):
                    arrays = sample_boxes(nusc, sample, ids)
                    np.savez_compressed(osp.join(folder, "boxes.npz"), **arrays)
                    frames += 1
                    boxes += len(arrays["ids"])
                token = sample["next"]
        if n % 50 == 0:
            print(f"{n} scenes, {frames} keyframes, {boxes} boxes", flush=True)
    print(f"{frames} keyframes, {boxes} boxes")
    if args.pb_root:
        c = checks
        print(f"tokens with a PanoBench ID: {c['matched']} / {c['tokens']}; PanoBench IDs with a token: "
              f"{c['matched']} / {c['label IDs']}; same class: {c['same class']} / {c['matched']}; "
              f"thing voxels inside their own box: {c['own voxels'] / max(c['thing voxels'], 1):.2%}")


if __name__ == "__main__":
    main()

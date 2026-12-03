#!/usr/bin/env python3
"""Panoptic forecasting baselines on Occ3D-nuScenes val, scored with eval_panoptic.py.

b1  Copy-last: the 0 s panoptic labels moved into each future ego frame by ego motion
    alone and held static, so it tests whether forecasting motion pays off. Each future
    voxel centre is mapped back through the global frame into the 0 s ego frame and copies
    the label it lands on (no holes); voxels that land outside the 0 s grid are free.
    --source gt is the oracle; the non-oracle input (a model's 0 s panoptic) comes later.
b2  Semantics + components: a model's saved semantic forecast (val.py --save-preds), split
    into 3D connected components per thing class (26-neighbourhood). IDs carry from frame to
    frame by greedy IoU with the previous frame moved by ego motion; score = component size.

b3  Constant-velocity boxes (oracle): the 0 s GT boxes move along their annotated velocity
    (devkit box_velocity, global frame) for the real time between keyframes; the saved
    semantic forecast's thing voxels take the ID of the moved box they fall in, by the label
    generator's rule (inside the box, nearest centre; boxes grown by 0.8 m as fallback).
    --pred-boxes PKL takes a camera detector's boxes instead (design 3's tokens, eval_boxes.py --save): its 0 s
    boxes and its own forecast boxes, not constant velocity, kept by --score-thr and --exist-thr. Not an oracle.
b5  Rigid propagation (LighTROcc-style): a model's 0 s instance masks (val.py --save-preds with
    instance IDs) keep their shape and move along the model's own displacement per instance: each
    mask is carried into the future ego frame by ego motion, then shifted so that its centroid
    lands on the centroid of the same ID in the model's prediction for that frame. The model's
    instance voxels in that frame are replaced by the moved masks; its stuff stays. An instance
    the model no longer predicts in a frame is dropped there. Tests whether the model's per-frame
    masks beat moving its 0 s masks rigidly.
b6  Head plus components (29 Oct): a model's saved panoptic output with its IDs kept, and the object voxels it left
    without an ID (of --component-classes) split into B2's components of at least --min-voxels, linked from frame to
    frame as in B2. With --relabel (oracle) the forecast's voxels on a true object first take its class; --relabel-from
    stuff or thing does so only where they were predicted as stuff or as an object class, --relabel-share f only for a
    fixed share f of the objects (as for ub). It sizes what better object semantics would give the voxels a head leaves.
b7  DBSCAN on the forecast (16 Nov, the user's baseline): B2 with the connected components replaced by DBSCAN
    (scikit-learn) on each thing class's voxel centres in metres, per frame: --eps (metres) and --min-samples (the
    voxel itself included, scikit-learn's convention). DBSCAN's noise voxels keep their class and get no ID. IDs carry
    from frame to frame as in B2, score = cluster size. eps 0.7 m with min_samples 1 is B2 exactly (the voxel
    diagonal is 0.69 m, the next distance 0.8 m: the 26-neighbourhood); a larger eps joins the pieces of a split
    object (and neighbouring objects), a larger min_samples drops thin and stray voxels.
ub  Upper bound of any instance head on a forecast (19 Oct): the forecast's own voxels and classes,
    with each voxel that lies on a true object given that object's true ID (other voxels none).
    No head that only labels the forecast's voxels can beat it.
    It also leaves every false-positive thing voxel without an ID, which a head cannot tell apart (29 Oct):
    --shell R gives the thing voxels within R voxels of a true object (Euclidean) the nearest object's ID,
    as a head that groups perfectly but keeps the forecast's too-thick surfaces would; --fp-segments makes
    the remaining thing voxels one segment per connected component, as it would for hallucinated objects.
    --relabel also gives the forecast's voxels on a true object that object's class, the most that better
    object semantics (in the forecast, or from a head that sets the class of the voxels it claims) can add.

Poses are the LIDAR_TOP ego poses in the info files, the frame the Occ3D labels live in.

Usage:
  python tools/panoptic/baselines.py b1 --workers 16 --out work_dirs/baselines/b1_oracle/metrics.json
  python tools/panoptic/baselines.py b2 --pred-dir work_dirs/e0/preds --workers 16 \
      --out work_dirs/baselines/b2_e0/metrics.json
  python tools/panoptic/baselines.py b3 --pred-dir work_dirs/e0/preds --workers 16 \
      --out work_dirs/baselines/b3_oracle_e0/metrics.json
  python tools/panoptic/baselines.py b7 --pred-dir work_dirs/panobench/s2-mln-pbtrunk/preds_trunk --eps 1.0 \
      --min-samples 3 --gt-root data/panobench/canonical_occ/panobench_nuscenes/vs_0.4 --full-horizons --workers 12
  python tools/panoptic/baselines.py b5 --pred-dir work_dirs/s2/preds --workers 16 \
      --out work_dirs/baselines/b5_s2/metrics.json
  python tools/panoptic/baselines.py b6 --pred-dir work_dirs/r1-voxel-refiner/preds_newopts --min-voxels 10 \
      --workers 16 --out work_dirs/baselines/b6_r1/metrics.json
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import pickle
import zlib
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from eval_panoptic import GRID, Pred, evaluate, frame_targets, load_gt, preds_from_file
from panoptic_metrics import FREE_CLASS, STUFF_CLASSES, THING_CLASSES, format_results

PC_MIN = np.array([-40.0, -40.0, -1.0])
VOXEL = 0.4
COMPONENT_IDS = 100000  # b6: component IDs start here, above any head's
PAINT_IDS = 50000  # b3 --paint: a painted box's ID is this plus its token's, above any head's
Pose = Tuple[np.ndarray, np.ndarray]  # ego-to-global rotation (3, 3) and translation (3,)


def quat_to_mat(q: Sequence[float]) -> np.ndarray:
    """Rotation matrix of a unit quaternion (w, x, y, z), the nuScenes order."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def voxel_centers(shape: Sequence[int] = GRID) -> np.ndarray:
    """(X*Y*Z, 3) voxel-centre coordinates in metres, in the grid's C order."""
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), axis=-1)
    return (PC_MIN + (idx + 0.5) * VOXEL).reshape(-1, 3)


def warp(sem: np.ndarray, inst: np.ndarray, src: Pose, dst: Pose, centers: np.ndarray):
    """Labels of the src keyframe seen from the dst ego frame, assuming a static world."""
    (r_src, t_src), (r_dst, t_dst) = src, dst
    p = centers @ (r_src.T @ r_dst).T + r_src.T @ (t_dst - t_src)  # dst voxel centres in src frame
    idx = np.floor((p - PC_MIN) / VOXEL).astype(np.int64)
    ok = np.all((idx >= 0) & (idx < np.asarray(sem.shape)), axis=1)
    out_sem = np.full(sem.size, FREE_CLASS, dtype=np.int64)
    out_inst = np.zeros(sem.size, dtype=np.int64)
    hit = tuple(idx[ok].T)
    out_sem[ok], out_inst[ok] = sem[hit], inst[hit]
    return out_sem.reshape(sem.shape), out_inst.reshape(sem.shape)


def load_infos_with_poses(path: str) -> List[Dict[str, object]]:
    """Scene, token and LIDAR_TOP ego pose per sample, in the evaluation order (by timestamp)."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    return [{"scene_name": e["scene_name"], "token": e["token"], "timestamp": e["timestamp"],
             "pose": (quat_to_mat(e["ego2global_rotation"]), np.asarray(e["ego2global_translation"], float))}
            for e in sorted(data["infos"], key=lambda e: e["timestamp"])]


def copy_last(infos: Sequence[Mapping], gt_root: str, future_frames: Sequence[int]):
    """B1 oracle: get_pred for eval_panoptic.evaluate."""
    centers = voxel_centers()

    def get_pred(i: int, ks: List[int]) -> List[Pred]:
        sem0, inst0, _ = load_gt(gt_root, infos[i])
        out = []
        for k in ks:
            j = i + future_frames[k]
            if j == i:
                out.append((sem0.astype(np.int64), inst0.astype(np.int64), {}))
            else:
                sem, inst = warp(sem0, inst0, infos[i]["pose"], infos[j]["pose"], centers)
                out.append((sem, inst, {}))
        return out

    return get_pred


def components(sem: np.ndarray, min_voxels: int = 1) -> Tuple[np.ndarray, Dict[int, int]]:
    """Instance map from the 3D connected components (26-neighbourhood) of each thing class,
    and the voxel count of each component."""
    from scipy import ndimage

    inst = np.zeros(sem.shape, np.int64)
    sizes: Dict[int, int] = {}
    for c in np.intersect1d(np.unique(sem), THING_CLASSES):
        lab, n = ndimage.label(sem == c, structure=np.ones((3, 3, 3), bool))
        count = np.bincount(lab.ravel(), minlength=n + 1)
        keep = count >= min_voxels
        keep[0] = False
        remap = np.zeros(n + 1, np.int64)
        remap[keep] = len(sizes) + 1 + np.arange(int(keep.sum()))
        inst = np.where(lab > 0, remap[lab], inst)
        sizes.update(zip(remap[keep].tolist(), count[keep].tolist()))
    return inst, sizes


def dbscan_clusters(sem: np.ndarray, eps: float, min_samples: int,
                    classes: Sequence[int] = THING_CLASSES) -> Tuple[np.ndarray, Dict[int, int]]:
    """B7: instance map from DBSCAN on each thing class's voxel centres (metres; eps in metres, min_samples with the
    voxel itself), numbered 1..n without gaps over the classes, and each cluster's voxel count. Noise voxels: ID 0."""
    from sklearn.cluster import DBSCAN

    inst = np.zeros(sem.shape, np.int64)
    sizes: Dict[int, int] = {}
    for c in np.intersect1d(np.unique(sem), classes):
        idx = np.argwhere(sem == c)
        lab = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(idx * VOXEL)
        n = int(lab.max()) + 1
        if n <= 0:
            continue
        base = len(sizes)
        inst[tuple(idx.T)] = np.where(lab >= 0, base + 1 + lab, 0)
        count = np.bincount(lab[lab >= 0], minlength=n)
        sizes.update({base + 1 + k: int(count[k]) for k in range(n)})
    return inst, sizes


def link(prev_sem: np.ndarray, prev_ids: np.ndarray, sem: np.ndarray, comp: np.ndarray,
         prev_pose: Pose, pose: Pose, centers: np.ndarray, next_id: int, min_iou: float = 0.1):
    """IDs for this frame's components: each takes the ID of the same-class instance of the
    previous frame (moved by ego motion) it overlaps best, greedily by IoU; others get new IDs."""
    wsem, wids = warp(prev_sem, prev_ids, prev_pose, pose, centers)
    both = (comp > 0) & (wids > 0) & (wsem == sem)
    pairs, inter = np.unique(np.stack([comp[both], wids[both]]), axis=1, return_counts=True)
    area_c = np.bincount(comp.ravel())
    area_w = np.bincount(wids.ravel())
    iou = inter / (area_c[pairs[0]] + area_w[pairs[1]] - inter)
    ids = np.zeros(comp.max() + 1, np.int64)
    used = set()
    for n in np.argsort(-iou, kind="stable"):
        c, p = int(pairs[0, n]), int(pairs[1, n])
        if iou[n] >= min_iou and ids[c] == 0 and p not in used:
            ids[c] = p
            used.add(p)
    for c in range(1, len(ids)):  # components are numbered 1..n without gaps
        if ids[c] == 0:
            ids[c], next_id = next_id, next_id + 1
    return ids[comp], ids, next_id


def semantics_components(infos: Sequence[Mapping], pred_dir: str, future_frames: Sequence[int],
                         min_voxels: int = 1, min_iou: float = 0.1, cluster=None):
    """B2: get_pred for eval_panoptic.evaluate, from a model's saved semantic forecast. cluster(sem) -> (instance
    map numbered 1..n, sizes) replaces the connected components (B7: dbscan_clusters)."""
    centers = voxel_centers()
    cluster = cluster or (lambda sem: components(sem, min_voxels))

    def get_pred(i: int, ks: List[int]) -> List[Pred]:
        out, prev, next_id = [], None, 1
        for (sem, _, _), k in zip(preds_from_file(osp.join(pred_dir, infos[i]["token"] + ".npz"), ks), ks):
            comp, sizes = cluster(sem)
            if prev is None:
                ids, lut = comp, np.arange(comp.max() + 1)
                next_id = int(comp.max()) + 1
            else:
                psem, pids, pk = prev
                ids, lut, next_id = link(psem, pids, sem, comp, infos[i + future_frames[pk]]["pose"],
                                         infos[i + future_frames[k]]["pose"], centers, next_id, min_iou)
            out.append((sem, ids, {int(lut[c]): float(s) for c, s in sizes.items()}))  # score = size
            prev = (sem, ids, k)
        return out

    return get_pred


def gt_boxes_with_velocity(infos: Sequence[Mapping], nusc_root: str, version: str = "v1.0-trainval"):
    """Per sample: its GT boxes of the 10 thing classes in the global frame, with velocity (m/s)."""
    from nuscenes import NuScenes

    from gen_panoptic_occ3d import CATEGORY_TO_OCC3D

    nusc = NuScenes(version=version, dataroot=nusc_root, verbose=False)
    out = []
    for info in infos:
        boxes = []
        for ann_token in nusc.get("sample", info["token"])["anns"]:
            cls = CATEGORY_TO_OCC3D.get(nusc.get("sample_annotation", ann_token)["category_name"])
            if cls is None:
                continue
            box = nusc.get_box(ann_token)
            velocity = np.nan_to_num(nusc.box_velocity(ann_token))  # NaN without neighbours: static
            boxes.append((np.asarray(box.center), np.asarray(box.wlh), box.rotation_matrix, cls, velocity))
        out.append(boxes)
    return out


def perturb_boxes(boxes: list, rng: np.random.Generator, centre: float = 0.0, yaw: float = 0.0, size: float = 0.0,
                  drop: float = 0.0, velocity: float = 0.0) -> list:
    """Detector-like errors on GT boxes (global frame, as gt_boxes_with_velocity gives them): Gaussian offsets of
    the centre and the velocity in x and y (m, m/s), a Gaussian yaw error (rad), a log-normal relative size error,
    and missed objects (each dropped with probability `drop`)."""
    out = []
    for c, wlh, rot, cls, v in boxes:
        if rng.random() < drop:
            continue
        a = rng.normal(0.0, yaw) if yaw else 0.0
        turn = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
        dc = np.r_[rng.normal(0.0, centre, 2), 0.0] if centre else 0.0
        dv = np.r_[rng.normal(0.0, velocity, 2), 0.0] if velocity else 0.0
        wlh = wlh * np.exp(rng.normal(0.0, size, 3)) if size else wlh
        out.append((c + dc, wlh, turn @ rot, cls, v + dv))
    return out


def constant_velocity(infos: Sequence[Mapping], boxes: Sequence[list], pred_dir: str,
                      future_frames: Sequence[int], noise: Sequence[float] = None):
    """B3 oracle: get_pred for eval_panoptic.evaluate. The 0 s GT boxes move at their velocity;
    the model's forecast thing voxels take the ID of the moved box they fall in. noise: (centre, yaw, size,
    drop, velocity) for perturb_boxes, the same draw for every frame of a sample (27 Oct: how accurate must
    predicted boxes be for the labels' own ID rule to beat the instance heads?)."""
    from gen_panoptic_occ3d import Box3D, assign_instances

    centers = voxel_centers()

    def get_pred(i: int, ks: List[int]) -> List[Pred]:
        out = []
        sample_boxes = perturb_boxes(boxes[i], np.random.default_rng(i), *noise) if noise else boxes[i]
        for (sem, _, _), k in zip(preds_from_file(osp.join(pred_dir, infos[i]["token"] + ".npz"), ks), ks):
            j = i + future_frames[k]
            dt = (infos[j]["timestamp"] - infos[i]["timestamp"]) * 1e-6
            r_ego, t_ego = infos[j]["pose"]
            moved = [Box3D(center=r_ego.T @ (c + v * dt - t_ego), wlh=wlh, rotation=r_ego.T @ rot,
                           cls=cls, inst_id=n + 1)
                     for n, (c, wlh, rot, cls, v) in enumerate(sample_boxes)]
            inst, _ = assign_instances(sem, moved, centers)
            out.append((sem, inst.astype(np.int64), {}))
        return out

    return get_pred


def yaw_rotation(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def paint_boxes(sem: np.ndarray, inst: np.ndarray, boxes: Sequence, centers: np.ndarray, grow: float = 0.4,
                join: float = 0.5, token_ids: bool = False, targets: Dict[int, int] = None,
                new_only: bool = False, complete_below: float = None) -> Tuple[np.ndarray, np.ndarray]:
    """Boxes painted into a frame (10 Nov, the check before design 4): every voxel whose centre lies in a box grown by
    `grow` metres (half a voxel per side) and that holds no ID yet takes the box's class and an ID, whatever it was
    (free, stuff or an object voxel). Boxes come first to last, so the caller sorts them by score; a voxel in two boxes
    stays with the first. The ID:
      token_ids   the box's own (the boxes are the tokens that gave the frame its IDs: a token's box completes the
                  voxels it claimed);
      otherwise   PAINT_IDS + the box's, or, where one ID of the frame already holds at least `join` of the box's
                  voxels, that ID. `targets` keeps a box's ID from frame to frame (the first frame that paints it
                  decides), so a painted object does not switch IDs over a forecast.
    new_only: a box whose object the frame already holds (its token's ID with token_ids, a joined ID otherwise) paints
    nothing, so only the objects without any claimed voxel are added. complete_below (m^3): with new_only, a box
    smaller than this still completes its object (an object of a few voxels, which the claims hold poorly: painting
    completed the small classes and spoiled the vehicles' masks, 10 Nov)."""
    from gen_panoptic_occ3d import _near, inside_box

    sem, inst = sem.copy(), inst.copy()
    flat_sem, flat_inst = sem.reshape(-1), inst.reshape(-1)
    present = set(np.unique(flat_inst).tolist()) if token_ids and new_only else ()
    targets = {} if targets is None else targets
    for box in boxes:
        idx = np.nonzero(_near(centers, box, grow))[0]
        idx = idx[inside_box(centers[idx], box, grow)]
        if not len(idx):
            continue
        if token_ids:
            target, held_already = box.inst_id, box.inst_id in present
        else:
            target, held_already = targets.get(box.inst_id), False
            if target is None:
                target = PAINT_IDS + box.inst_id
                held = flat_inst[idx]
                held = held[(held > 0) & (held < PAINT_IDS)]
                if len(held):
                    ids, counts = np.unique(held, return_counts=True)
                    if counts.max() >= join * len(idx):
                        target = int(ids[counts.argmax()])
                targets[box.inst_id] = target
            held_already = target < PAINT_IDS
        if new_only and held_already and not (complete_below and float(np.prod(box.wlh)) < complete_below):
            continue
        new = idx[flat_inst[idx] == 0]
        flat_inst[new], flat_sem[new] = target, box.cls
    return sem, inst


def detector_boxes(infos: Sequence[Mapping], boxes: Mapping[str, Mapping], pred_dir: str,
                   future_frames: Sequence[int], score_thr: float = 0.3, exist_thr: float = 0.5, paint: str = None,
                   complete_below: float = None):
    """B3 with a camera detector's boxes (4 Nov; not an oracle): get_pred for eval_panoptic.evaluate. boxes: per
    token, design 3's tokens as tools/panoptic/eval_boxes.py --save gives them (current ego frame: the 0 s boxes and
    each token's own forecast centre and heading per future frame). The tokens scoring at least score_thr, in a future
    frame also existing with at least exist_thr, are moved into each frame's ego frame, and the model's forecast thing
    voxels take the ID of the box they fall in by the labels' rule, as in B3. A token keeps its ID in every frame.
    paint (10 Nov): instead, the boxes are painted (paint_boxes), the surest first: 'only' onto the model's voxels
    without its IDs, 'own' beside the model's own IDs, which keep their voxels, 'new' as 'own' but only the boxes whose
    object the model's IDs do not hold yet (but for the boxes smaller than complete_below m^3). Boxes saved with their
    tokens' indices ('tokens': the model's own tokens) carry the IDs those tokens gave the voxels, index + 1."""
    from gen_panoptic_occ3d import Box3D, assign_instances

    centers = voxel_centers()

    def get_pred(i: int, ks: List[int]) -> List[Pred]:
        b = boxes[infos[i]["token"]]
        r_i, t_i = infos[i]["pose"]
        out, targets = [], {}
        ids = (np.asarray(b["tokens"]) if "tokens" in b else np.arange(len(b["scores"]))) + 1
        for (sem, own, own_scores), k in zip(preds_from_file(osp.join(pred_dir, infos[i]["token"] + ".npz"), ks), ks):
            r_j, t_j = infos[i + future_frames[k]]["pose"]
            if k == 0:
                centres, yaws, keep = b["centres"], b["yaw"], b["scores"] >= score_thr
            else:
                centres, yaws = b["future_centres"][:, k - 1], b["future_yaw"][:, k - 1]
                keep = (b["scores"] >= score_thr) & (b["future_exist"][:, k - 1] >= exist_thr)
            kept = np.nonzero(keep)[0]
            moved = [Box3D(center=r_j.T @ (r_i @ centres[n] + t_i - t_j), wlh=b["wlh"][n],
                           rotation=r_j.T @ r_i @ yaw_rotation(yaws[n]), cls=int(b["classes"][n]), inst_id=int(ids[n]))
                     for n in kept]
            if paint:
                order = np.argsort(-b["scores"][kept])
                tok = "tokens" in b and paint != "only"
                start = np.zeros_like(own) if paint == "only" else own
                sem, inst = paint_boxes(sem, start, [moved[o] for o in order], centers, token_ids=tok, targets=targets,
                                        new_only=paint == "new", complete_below=complete_below)
                scores = {(0 if tok else PAINT_IDS) + int(ids[n]): float(b["scores"][n]) for n in kept}
                out.append((sem, inst, {**scores, **({} if paint == "only" else own_scores)}))
                continue
            inst, _ = assign_instances(sem, moved, centers)
            out.append((sem, inst.astype(np.int64), {int(ids[n]): float(b["scores"][n]) for n in kept}))
        return out

    return get_pred


def saving(get_pred, infos: Sequence[Mapping], save_dir: str):
    """get_pred that also writes each sample it returns as <save_dir>/<token>.npz in the --pred-dir format (10 Nov):
    per frame the occupied voxels with their classes and IDs, and the IDs' scores, for the tools that read a
    --pred-dir (eval_panobench.py, eval_raypq.py). IDs must fit 16 bits."""
    os.makedirs(save_dir, exist_ok=True)

    def wrapped(i: int, ks: List[int]) -> List[Pred]:
        preds = get_pred(i, ks)
        arrays, scores = {}, {}
        for k, (sem, inst, sc) in zip(ks, preds):
            loc = np.argwhere(sem != FREE_CLASS)
            arrays[f"occ_loc_{k}"] = loc.astype(np.int16)
            arrays[f"sem_pred_{k}"] = sem[tuple(loc.T)].astype(np.uint8)
            assert inst.max() < 2 ** 16
            arrays[f"inst_pred_{k}"] = inst[tuple(loc.T)].astype(np.uint16)
            scores.update(sc)
        if scores:
            arrays["score_ids"] = np.array(list(scores.keys()), dtype=np.int64)
            arrays["score_vals"] = np.array(list(scores.values()), dtype=np.float32)
        np.savez_compressed(osp.join(save_dir, infos[i]["token"] + ".npz"), **arrays)
        return preds

    return wrapped


def rigid_propagation(infos: Sequence[Mapping], pred_dir: str, future_frames: Sequence[int]):
    """B5: get_pred for eval_panoptic.evaluate (see the module docstring)."""
    centers = voxel_centers()

    def get_pred(i: int, ks: List[int]) -> List[Pred]:
        frames = sorted(set([0]) | set(ks))
        preds = dict(zip(frames, preds_from_file(osp.join(pred_dir, infos[i]["token"] + ".npz"), frames)))
        sem0, inst0, scores = preds[0]
        flat_sem0, flat_inst0 = sem0.reshape(-1), inst0.reshape(-1)
        ids = [int(n) for n in np.unique(flat_inst0) if n > 0]
        out = []
        for k in ks:
            sem, inst, _ = preds[k]
            j = i + future_frames[k]
            if j == i:
                out.append((sem, inst, scores))
                continue
            (r_i, t_i), (r_j, t_j) = infos[i]["pose"], infos[j]["pose"]
            sem_out, inst_out = sem.copy(), np.zeros_like(inst)
            sem_out[inst > 0] = FREE_CLASS
            flat = inst.reshape(-1)
            for n in ids:
                target = flat == n
                if not target.any():
                    continue  # the model no longer predicts this instance here
                source = flat_inst0 == n
                p = (centers[source] @ r_i.T + t_i - t_j) @ r_j        # its 0 s voxels in the future ego frame
                p += centers[target].mean(0) - p.mean(0)               # centroid onto the model's own
                idx = np.floor((p - PC_MIN) / VOXEL).astype(np.int64)
                hit = tuple(idx[np.all((idx >= 0) & (idx < np.asarray(sem.shape)), axis=1)].T)
                sem_out[hit] = np.bincount(flat_sem0[source]).argmax()
                inst_out[hit] = n
            out.append((sem_out, inst_out, scores))
        return out

    return get_pred


def true_classes(sem: np.ndarray, gt_sem: np.ndarray, gt_inst: np.ndarray, scene: str = "", source: str = "all",
                 share: float = 1.0) -> np.ndarray:
    """The forecast's classes sem with the true class on its voxels that lie on a true object (oracle): those
    predicted as anything (source "all"), as stuff ("stuff") or as an object class ("thing"), of a fixed share of the
    objects (by a hash of scene and ID, so an object is in or out in every frame)."""
    on = (sem != FREE_CLASS) & (gt_inst > 0)
    if source != "all":
        on &= np.isin(sem, STUFF_CLASSES if source == "stuff" else THING_CLASSES)
    if share < 1:
        keep = [g for g in np.unique(gt_inst[on]) if zlib.crc32(f"{scene}-{g}".encode()) % 1000 < share * 1000]
        on &= np.isin(gt_inst, keep)
    return np.where(on, gt_sem, sem)


def head_plus_components(infos: Sequence[Mapping], pred_dir: str, future_frames: Sequence[int], min_voxels: int = 10,
                         min_iou: float = 0.1, classes: Sequence[int] = THING_CLASSES, gt_root: str = None,
                         relabel_from: str = "all", relabel_share: float = 1.0):
    """B6: get_pred for eval_panoptic.evaluate (see the module docstring); gt_root only for the oracle relabelling."""
    centers = voxel_centers()

    def get_pred(i: int, ks: List[int]) -> List[Pred]:
        out, prev, next_id = [], None, 1
        for (sem, inst, scores), k in zip(preds_from_file(osp.join(pred_dir, infos[i]["token"] + ".npz"), ks), ks):
            if gt_root is not None:
                gt_sem, gt_inst, _ = load_gt(gt_root, infos[i + future_frames[k]])
                sem = true_classes(sem, gt_sem, gt_inst, infos[i]["scene_name"], relabel_from, relabel_share)
            rest = np.where(np.isin(sem, classes) & (inst == 0), sem, FREE_CLASS)
            comp, sizes = components(rest, min_voxels)
            if prev is None:
                ids, lut, next_id = comp, np.arange(comp.max() + 1), int(comp.max()) + 1
            else:
                psem, pids, pk = prev
                ids, lut, next_id = link(psem, pids, rest, comp, infos[i + future_frames[pk]]["pose"],
                                         infos[i + future_frames[k]]["pose"], centers, next_id, min_iou)
            scores = dict(scores)
            scores.update({int(lut[c]) + COMPONENT_IDS: 1e-6 * s for c, s in sizes.items()})  # ranked below the head's
            out.append((sem, np.where(ids > 0, ids + COMPONENT_IDS, inst), scores))
            prev = (rest, ids, k)
        return out

    return get_pred


def oracle_ids(infos: Sequence[Mapping], gt_root: str, pred_dir: str, future_frames: Sequence[int],
               shell: float = 0.0, fp_segments: bool = False, relabel: bool = False, relabel_from: str = "all",
               relabel_share: float = 1.0):
    """UB: get_pred for eval_panoptic.evaluate (see the module docstring)."""
    from scipy import ndimage

    def get_pred(i: int, ks: List[int]) -> List[Pred]:
        out = []
        for (sem, _, _), k in zip(preds_from_file(osp.join(pred_dir, infos[i]["token"] + ".npz"), ks), ks):
            gt_sem, gt_inst, _ = load_gt(gt_root, infos[i + future_frames[k]])
            if relabel:
                sem = true_classes(sem, gt_sem, gt_inst, infos[i]["scene_name"], relabel_from, relabel_share)
            inst = np.where(sem != FREE_CLASS, gt_inst, 0).astype(np.int64)
            rest = np.isin(sem, THING_CLASSES) & (inst == 0)
            if shell > 0 and gt_inst.any():
                dist, nearest = ndimage.distance_transform_edt(gt_inst == 0, return_indices=True)
                near = rest & (dist <= shell)
                inst[near] = gt_inst[tuple(nearest[:, near])]
                rest &= ~near
            if fp_segments:
                comp, _ = components(np.where(rest, sem, FREE_CLASS))
                inst = np.where(comp > 0, comp + int(gt_inst.max()) + 1, inst)
            out.append((sem, inst, {int(n): 1.0 for n in np.unique(inst) if n > 0}))
        return out

    return get_pred


def main(argv=None) -> None:
    global PC_MIN
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline", choices=["b1", "b2", "b3", "b5", "b6", "b7", "ub"])
    ap.add_argument("--nusc-root", default="data/nuscenes", help="b3: devkit tables for boxes and velocities")
    ap.add_argument("--source", choices=["gt"], default="gt", help="b1: 0 s input (gt = oracle)")
    ap.add_argument("--pred-dir", default="work_dirs/e0/preds",
                    help="b2, b3: saved forecast; b5, b6: one with instance IDs")
    ap.add_argument("--min-voxels", type=int, default=1, help="b2, b6: smallest component kept")
    ap.add_argument("--link-iou", type=float, default=0.1, help="b2, b6, b7: smallest IoU that carries an ID")
    ap.add_argument("--eps", type=float, default=0.7, help="b7: DBSCAN's neighbourhood radius, metres")
    ap.add_argument("--min-samples", type=int, default=1, help="b7: DBSCAN's core point count, the voxel included")
    ap.add_argument("--component-classes", type=int, nargs="+", default=list(THING_CLASSES),
                    help="b6: the object classes whose voxels without an ID are split into components")
    ap.add_argument("--infos", default="data/nuscenes/nuscenes_infos_val_sweep_occ.pkl")
    ap.add_argument("--gt-root", default="data/nuscenes/occ3d_panoptic_tc")
    ap.add_argument("--future-frames", type=int, nargs="+", default=[0, 2, 4, 6])
    ap.add_argument("--max-samples", type=int, default=None, help="only the first N samples")
    ap.add_argument("--full-horizons", action="store_true",
                    help="only samples with every forecast frame in their scene (PanoBench's sample set)")
    ap.add_argument("--pred-boxes", default=None, help="b3: a detector's boxes (eval_boxes.py --save) for the GT boxes")
    ap.add_argument("--score-thr", type=float, default=0.3, help="b3 --pred-boxes: smallest box score kept")
    ap.add_argument("--exist-thr", type=float, default=0.5,
                    help="b3 --pred-boxes: smallest existence probability kept in a future frame")
    ap.add_argument("--paint", choices=["only", "own", "new"], default=None,
                    help="b3 --pred-boxes: paint the boxes' voxels instead of the labels' rule; own keeps the model's "
                         "IDs, new also paints only the boxes whose object the model's IDs do not hold")
    ap.add_argument("--paint-complete", type=float, default=None,
                    help="b3 --paint new: boxes smaller than this (m^3) also complete an object the model's IDs hold")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--save-dir", default=None, help="also write the baseline's output, one <token>.npz per sample")
    ap.add_argument("--out", default=None, help="write the results as JSON")
    ap.add_argument("--shell", type=float, default=0.0, help="ub: thing voxels within R voxels take the nearest object's ID")
    ap.add_argument("--fp-segments", action="store_true", help="ub: the other thing voxels form their own segments")
    ap.add_argument("--relabel", action="store_true", help="ub, b6: voxels on a true object also take its class")
    ap.add_argument("--relabel-from", choices=["all", "stuff", "thing"], default="all",
                    help="ub, b6: relabel only the voxels predicted as stuff, or as an object class")
    ap.add_argument("--relabel-share", type=float, default=1.0, help="ub, b6: relabel only this share of the objects")
    ap.add_argument("--noise", type=float, nargs=5, action="append", metavar=("CENTRE", "YAW", "SIZE", "DROP", "VEL"),
                    help="b3: detector-like box errors (m, rad, relative, probability, m/s); repeat to score several")
    args = ap.parse_args(argv)

    infos = load_infos_with_poses(args.infos)
    first = osp.join(args.gt_root, infos[0]["scene_name"], infos[0]["token"] + ".npz")
    if osp.exists(first):  # PanoBench's labels (eval_panoptic.load_gt): their grid starts 1 m below Occ3D's
        with np.load(first) as d:
            PC_MIN = np.asarray(d["voxel_origin"], float)
        print(f"PanoBench labels: grid from {PC_MIN.tolist()} m", flush=True)
    indices = range(min(len(infos), args.max_samples or len(infos)))
    if args.full_horizons:
        indices = [i for i in indices if len(frame_targets(infos, i, args.future_frames)) == len(args.future_frames)]
    if args.baseline == "b1":
        get_pred = copy_last(infos, args.gt_root, args.future_frames)
    elif args.baseline == "b2":
        get_pred = semantics_components(infos, args.pred_dir, args.future_frames, args.min_voxels, args.link_iou)
    elif args.baseline == "b7":
        get_pred = semantics_components(infos, args.pred_dir, args.future_frames, min_iou=args.link_iou,
                                        cluster=lambda sem: dbscan_clusters(sem, args.eps, args.min_samples))
    elif args.baseline == "ub":
        get_pred = oracle_ids(infos, args.gt_root, args.pred_dir, args.future_frames, args.shell, args.fp_segments,
                              args.relabel, args.relabel_from, args.relabel_share)
    elif args.baseline == "b5":
        get_pred = rigid_propagation(infos, args.pred_dir, args.future_frames)
    elif args.baseline == "b6":
        get_pred = head_plus_components(infos, args.pred_dir, args.future_frames, args.min_voxels, args.link_iou,
                                        args.component_classes, args.gt_root if args.relabel else None,
                                        args.relabel_from, args.relabel_share)
    elif args.pred_boxes:
        with open(args.pred_boxes, "rb") as f:
            boxes = {p["token"]: p["boxes"] for p in pickle.load(f)}
        indices = [i for i in indices if infos[i]["token"] in boxes]
        get_pred = detector_boxes(infos, boxes, args.pred_dir, args.future_frames, args.score_thr, args.exist_thr,
                                  args.paint, args.paint_complete)
    else:
        boxes = gt_boxes_with_velocity(infos, args.nusc_root)
        if args.noise:
            for noise in args.noise:
                res = evaluate(infos, args.gt_root, args.future_frames,
                               constant_velocity(infos, boxes, args.pred_dir, args.future_frames, noise), indices,
                               log_every=10 ** 9, workers=args.workers)
                print(f"NOISE centre {noise[0]} m, yaw {noise[1]} rad, size {noise[2]}, drop {noise[3]}, "
                      f"velocity {noise[4]} m/s: VPQ {100 * res['VPQ']:.1f}", flush=True)
            return
        get_pred = constant_velocity(infos, boxes, args.pred_dir, args.future_frames)
    if args.save_dir:
        get_pred = saving(get_pred, infos, args.save_dir)
    res = evaluate(infos, args.gt_root, args.future_frames, get_pred, indices, log_every=1000,
                   workers=args.workers)
    print(format_results(res))
    if args.out:
        os.makedirs(osp.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

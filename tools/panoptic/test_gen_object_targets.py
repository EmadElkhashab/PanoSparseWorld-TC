"""Tests for gen_object_targets.py's match of the boxes to PanoBench's IDs, on a toy grid (no nuScenes needed).

Run: pytest -q test_gen_object_targets.py
"""
from collections import Counter

import numpy as np

from gen_object_targets import UNMATCHED, box_votes, match_ids

CAR, PED, ROAD, FREE = 4, 7, 11, 17


def toy_labels():
    """A 10 x 10 x 4 grid of 0.4 m voxels from the origin: a car (ID 7, 4 x 2 x 2 voxels), a pedestrian (ID 3) and road."""
    sem = np.full((10, 10, 4), FREE, np.uint8)
    inst = np.zeros((10, 10, 4), np.uint16)
    sem[1:5, 2:4, 0:2], inst[1:5, 2:4, 0:2] = CAR, 7
    sem[7, 7, 0:3], inst[7, 7, 0:3] = PED, 3
    floor = sem[:, :, 0]
    floor[floor == FREE] = ROAD
    return sem, inst


def test_box_votes_count_the_ids_inside_each_box():
    sem, inst = toy_labels()
    arrays = dict(centres=np.array([[1.2, 1.2, 0.4], [1.2, 1.2, 0.4], [3.0, 3.0, 0.6], [0.2, 3.8, 0.2], [3.4, 3.0, 0.6]]),
                  wlh=np.array([[0.8, 1.6, 0.8], [1.6, 0.8, 0.8], [0.4, 0.4, 1.2], [0.4, 0.4, 0.4], [0.4, 0.4, 1.2]]),
                  yaw=np.array([0.0, np.pi / 2, 0.0, 0.0, 0.0]))
    votes = box_votes(arrays, sem, inst, origin=(0.0, 0.0, 0.0), voxel=0.4, margin=0.0)
    # the car's box, the same box turned a quarter with w and l swapped, the pedestrian's, one on the road only, and one
    # a voxel beside the pedestrian
    assert votes == [Counter({7: 16}), Counter({7: 16}), Counter({3: 3}), Counter(), Counter()]
    assert box_votes(arrays, sem, inst, (0.0, 0.0, 0.0), 0.4, margin=0.8)[4] == Counter({3: 3})


def test_match_ids_is_one_to_one_by_voxel_count():
    votes = {1: Counter({7: 30, 3: 2}), 2: Counter({7: 10}), 3: Counter({3: 5}), 4: Counter()}
    assert match_ids(votes) == {1: 7, 3: 3, 2: UNMATCHED, 4: UNMATCHED + 1}


def test_real_boxes_hold_their_objects_voxels_and_reproduce_them_when_painted():
    """On PanoBench's real labels (skipped without the data): the box a target file gives an ID must hold that ID's
    voxels, in the same ego frame, heading and size order. Over the cars of 12 frames from 6 scenes, at least 97% of
    their voxel centres lie in their box grown by half a voxel, and painting the grown box reproduces at least 90% of
    the cars with an IoU above one half (measured 10 Nov on 250 frames: 100% and 99%). A swapped width and length, a
    heading with the wrong sign or a box in another frame fails both."""
    import os
    import os.path as osp

    import pytest

    from eval_panoptic import load_panobench
    from gen_panoptic_occ3d import Box3D, inside_box

    root = osp.join(osp.dirname(osp.abspath(__file__)), "..", "..", "data", "panobench")
    labels, boxes = osp.join(root, "canonical_occ", "panobench_nuscenes", "vs_0.4"), osp.join(root, "object_targets", "vs_0.4")
    if not (osp.isdir(labels) and osp.isdir(boxes)):
        pytest.skip("PanoBench's labels and box targets are not on this machine")
    origin, voxel = np.array([-40.0, -40.0, -2.0]), 0.4
    inside, total, hits, cars = 0, 0, 0, 0
    for scene in sorted(os.listdir(boxes))[::150][:6]:
        tokens = sorted(t for t in os.listdir(osp.join(boxes, scene)) if osp.isdir(osp.join(boxes, scene, t)))
        for token in tokens[::20][:2]:
            sem, inst, _ = load_panobench(osp.join(labels, scene, token + ".npz"))
            b = np.load(osp.join(boxes, scene, token, "boxes.npz"))
            grid = np.stack(np.meshgrid(*[np.arange(n) for n in sem.shape], indexing="ij"), -1).reshape(-1, 3)
            centres = origin + (grid + 0.5) * voxel
            flat = inst.reshape(-1)
            for c, wlh, yaw, cls, oid in zip(b["centres"], b["wlh"], b["yaw"], b["classes"], b["ids"]):
                own = flat == int(oid)
                if cls != CAR or not own.any():
                    continue
                rot = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
                box = Box3D(center=c.astype(float), wlh=wlh.astype(float), rotation=rot, cls=CAR, inst_id=1)
                near = np.all(np.abs(centres - box.center) <= 6.0, axis=1)
                painted = np.zeros(len(flat), bool)
                painted[np.nonzero(near)[0][inside_box(centres[near], box, enlarge=voxel)]] = True
                inside += int((own & painted).sum())
                total += int(own.sum())
                hits += (own & painted).sum() / (own | painted).sum() > 0.5
                cars += 1
    assert cars >= 20, cars
    assert inside / total >= 0.97 and hits / cars >= 0.9, (inside / total, hits / cars, cars)

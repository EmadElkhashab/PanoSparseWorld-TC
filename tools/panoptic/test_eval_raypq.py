"""Tests for eval_raypq.py (PanoBench's RayIoU / RayPQ) on hand-made rays; the renderer needs CUDA and is checked against
PanoBench's own code instead (docs/panoptic_plan.md, section 0). Run from the repo root:
pytest -q tools/panoptic/test_eval_raypq.py"""
import sys

import numpy as np

sys.path.insert(0, 'tools/panoptic')
from eval_raypq import camera_rays, class_stat, panoptic, summarize_pq, summarize_rayiou  # noqa: E402

CAR, ROAD = 4, 11
#                0    1    2    3    4    5    6     7     8
GS = np.array([CAR, CAR, CAR, CAR, CAR, CAR, ROAD, ROAD, 0])  # the ray's first ground-truth hit; 0: nothing
GI = np.array([1, 1, 1, 1, 2, 2, 1, 1, 0])
PS = np.array([CAR, CAR, CAR, 0, CAR, ROAD, ROAD, ROAD, CAR])
PI = np.array([7, 7, 7, 0, 9, 1, 1, 1, 7])
VALID = GS != 0


def test_segments_match_above_half_and_rays_without_ground_truth_are_ignored():
    ok = np.ones(9, bool)
    assert class_stat(PS, PI, GS, GI, VALID, CAR, ok) == (1, 1, 1, 0.75)      # car 1 / pred 7: 3 / (4 + 3 - 3);
    tp, fp, fn, iou = class_stat(PS, PI, GS, GI, VALID, ROAD, ok)               # car 2 / pred 9: 1 / 2, not above
    assert (tp, fp, fn) == (1, 0, 0) and abs(iou - 2 / 3) < 1e-12              # road, one segment: 2 / (2 + 3 - 2)


def test_a_depth_error_removes_the_ray_from_the_intersection_only():
    ok = np.ones(9, bool)
    ok[0] = False                                                                # car 1 / pred 7: 2 / (4 + 3 - 2)
    assert class_stat(PS, PI, GS, GI, VALID, CAR, ok) == (0, 2, 2, 0.0)


def test_pq_averages_the_classes_with_segments():
    stats = np.zeros((1, 17, 4))
    stats[0, CAR] = 1, 1, 1, 0.75                                                # PQ 0.75 / 2
    stats[0, ROAD] = 1, 0, 0, 2 / 3
    assert abs(summarize_pq(stats)[0] - (0.375 + 2 / 3) / 2) < 1e-12
    assert np.isnan(summarize_pq(stats, (1,))[0])                                # no segments: not scored


def test_rayiou_counts_depth_failures_in_the_union_only():
    conf = np.zeros((17, 17), np.int64)
    conf[CAR, CAR], conf[CAR, 0], conf[0, CAR] = 6, 2, 1                         # rows ground truth
    failed = np.zeros((1, 17), np.int64)
    failed[0, CAR] = 2
    assert abs(summarize_rayiou(conf, failed)[0] - 4 / (8 + 7 - 4)) < 1e-12


def test_panoptic_gives_stuff_one_segment_and_masks():
    sem = np.array([4, 11, 17, 0, 4]).reshape(5, 1, 1)                            # our classes: car, road, free, others
    inst = np.array([5, 3, 0, 0, 6]).reshape(5, 1, 1)
    valid = np.array([True, True, True, True, False]).reshape(5, 1, 1)
    s, i = panoptic(sem, inst, valid)
    assert s.ravel().tolist() == [4, 11, 0, 0, 0] and i.ravel().tolist() == [5, 1, 0, 0, 0]


def test_camera_rays_leave_the_centre_through_the_pixels():
    K = np.eye(4)
    K[0, 0] = K[1, 1] = 100.0
    K[0, 2], K[1, 2] = 8.0, 4.0                                                   # a camera at (1, 2, 3) looking along z
    cam = np.eye(4)
    cam[:3, 3] = -np.array([1.0, 2.0, 3.0])
    origins, points, tindex = camera_rays((K @ cam)[None], (8, 16))
    assert np.allclose(origins, [[1, 2, 3]]) and len(points) == 2 * 4 and (tindex == 0).all()
    d = points - origins[0]
    assert np.allclose(np.linalg.norm(d, axis=1), 1, atol=1e-6)
    assert np.allclose(d[0] / d[0, 2], [(0.5 - 8) / 100, (0.5 - 4) / 100, 1], atol=1e-6)   # pixel (0.5, 0.5)

"""Tests of analysis/moving_breakdown.py and error_breakdown.frame_objects. Run from the repo root:
pytest -q tools/panoptic/test_moving_breakdown.py
"""
import math
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from analysis.moving_breakdown import frame_centroids, motion_flags, rotation  # noqa: E402
from error_breakdown import frame_objects  # noqa: E402

FREE, CAR, PED, ROAD = 17, 4, 7, 11


def test_rotation_of_a_yaw_quaternion():
    a = 0.7
    R = rotation((math.cos(a / 2), 0, 0, math.sin(a / 2)))
    assert np.allclose(R, [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def test_centroids_are_the_voxel_centres_mean_in_metres_and_objects_on_the_edge_have_none():
    """A 10 x 10 x 2 grid of 0.4 m voxels from -40 m. Object 4001 fills x 2..3, y 4..5 at both heights: its centroid is
    at voxel (2.5, 4.5), i.e. (-40 + 3.0 * 0.4, -40 + 5.0 * 0.4) = (-38.8, -38.0). Object 7002 has one voxel at x 0 and
    object 4003 one at y 9: both touch the edge, so they have no centroid, but they are among the IDs."""
    inst = np.zeros((10, 10, 2), np.int64)
    inst[2:4, 4:6, :] = 4001
    inst[0, 5, 0] = 7002
    inst[5, 9, 1] = 4003
    cents, ids = frame_centroids(inst)
    assert ids == {4001, 7002, 4003} and set(cents) == {4001}
    assert np.allclose(cents[4001], [-38.8, -38.0])
    assert frame_centroids(np.zeros((4, 4, 1), np.int64)) == ({}, set())


def test_motion_flags_use_the_global_positions_of_the_first_and_last_frame_an_object_is_in():
    """Three frames 1 s apart; the ego drives (10, 5) m per second and turns 0.3 rad per second, so a point fixed in
    global coordinates moves in the ego frames. Object 1 stands at global (50, 20); object 2 drives 1.5 m/s along
    global y; object 3 creeps at 0.4 m/s; object 4 is in frames 0 and 2 only and covers 1.2 m in those 2 s (0.6
    m/s); object 5 is in one frame; object 6 is listed in all frames but has a centroid in one only (the edge)."""
    def pose(f):
        a = 0.3 * f
        return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]), \
            np.array([10.0 * f, 5.0 * f, 0.0])
    poses = [pose(f) for f in range(3)]

    def seen(f, g):   # a global (x, y) in frame f's ego frame
        R, t = poses[f]
        return (R.T @ (np.array([g[0], g[1], 0.0]) - t))[:2]
    cents = [{} for _ in range(3)]
    for f in range(3):
        cents[f][1] = seen(f, (50.0, 20.0))
        cents[f][2] = seen(f, (30.0, 1.5 * f))
        cents[f][3] = seen(f, (-10.0 + 0.4 * f, 5.0))
        if f != 1:
            cents[f][4] = seen(f, (0.6 * f, 0.0))
    cents[1][5] = seen(1, (8.0, 8.0))
    cents[2][6] = seen(2, (1.0, 1.0))
    flags = motion_flags(cents, poses, [0.0, 1.0, 2.0], {1, 2, 3, 4, 5, 6})
    assert flags == {1: 'standing', 2: 'moving', 3: 'standing', 4: 'moving', 5: 'once', 6: 'once'}
    # the threshold is 0.5 m/s, inclusive; the ego frames alone would make object 1 move
    cents2 = [{7: seen(0, (0.0, 0.0))}, {7: seen(1, (0.5, 0.0))}, {}]
    assert motion_flags(cents2, poses, [0.0, 1.0, 2.0], {7}) == {7: 'moving'}
    raw = [{1: c[1]} for c in cents]
    assert motion_flags(raw, [(np.eye(3), np.zeros(3))] * 3, [0.0, 1.0, 2.0], {1}) == {1: 'moving'}


def test_frame_objects_give_each_true_object_its_id_group_and_best_iou():
    """One 6 x 6 x 1 frame on a road. Car 4001 covers x 0..1, y 0..3 (8 voxels); predicted car ID 1 covers x 0..1, y
    1..4 (8 voxels, 6 on the car): IoU 6 / 10 = 0.6, found. Pedestrian 7001 at x 4, y 0..1 is forecast as a car with
    ID 2: the forecast gives it another class, its best IoU with a pedestrian segment is 0. Car 4002 at x 4..5, y 4..5
    (4 voxels) is forecast as a car on all four; predicted car ID 3 covers 2 of them and 2 road voxels (IoU 2 / 6),
    ID 4 one more (IoU 1 / 4), the fourth has no ID: IDs cover more than half, none alone does: split, best IoU 1 / 3.
    False positives: ID 2 lies on the pedestrian and ID 4 on car 4002 ('on'); ID 3 lies half off them ('off')."""
    shape = (6, 6, 1)
    sem_g = np.full(shape, ROAD)
    inst_g = np.zeros(shape, np.int64)
    sem_g[0:2, 0:4], inst_g[0:2, 0:4] = CAR, 4001
    sem_g[4, 0:2], inst_g[4, 0:2] = PED, 7001
    sem_g[4:6, 4:6], inst_g[4:6, 4:6] = CAR, 4002
    sem_p = np.full(shape, ROAD)
    inst_p = np.zeros(shape, np.int64)
    sem_p[0:2, 1:5], inst_p[0:2, 1:5] = CAR, 1
    sem_p[4, 0:2], inst_p[4, 0:2] = CAR, 2
    sem_p[4:6, 4], inst_p[4:6, 4] = CAR, 3
    sem_p[2:4, 4], inst_p[2:4, 4] = CAR, 3
    sem_p[4, 5], inst_p[4, 5] = CAR, 4
    sem_p[5, 5] = CAR
    objects, fps = frame_objects(sem_p, inst_p, sem_g, inst_g, np.ones(shape, bool))
    got = {u: (c, kind, round(best, 4)) for c, u, kind, best in objects}
    assert got[4001] == (CAR, 'found', 0.6)
    assert got[7001] == (PED, 'forecast', 0.0)
    assert got[4002][:2] == (CAR, 'split') and got[4002][2] == round(2 / 6, 4)
    assert sorted(fps) == [(CAR, 'off'), (CAR, 'on'), (CAR, 'on')]


def test_entering_objects_are_traced_to_their_0s_box_by_the_nearest_box_of_their_class():
    """where_at_0s on hand-made boxes. In the object's frame: a car box (ID 5) at (38, 2) and a pedestrian box (ID 6)
    at (37, 2.5). At 0 s: ID 5 at (45, 2) (beyond the grid by 5 m: band 40-48), ID 6 at (10, 0) (inside). A car
    whose voxels' centroid is at (36, 2) is 2 m from box 5: outside 40-48 m. A pedestrian there takes box 6: inside.
    A car 5 m from every car box: unmatched. A truck: no box of its class. A car box in its frame whose ID has no
    0 s box: absent."""
    from analysis.entering_check import all_centroids, where_at_0s
    boxes = dict(classes=np.array([CAR, PED]), ids=np.array([5, 6]), centres=np.array([[38.0, 2.0, 0.5], [37.0, 2.5, 0.9]]))
    boxes0 = dict(classes=np.array([CAR, PED]), ids=np.array([5, 6]), centres=np.array([[45.0, 2.0, 0.5], [10.0, 0.0, 0.9]]))
    assert where_at_0s(np.array([36.0, 2.0]), CAR, boxes, boxes0) == 'outside 40-48 m'
    assert where_at_0s(np.array([36.0, 2.0]), PED, boxes, boxes0) == 'inside'
    assert where_at_0s(np.array([33.0, 2.0]), CAR, boxes, boxes0) == 'unmatched'
    assert where_at_0s(np.array([36.0, 2.0]), 10, boxes, boxes0) == 'unmatched'
    later = dict(classes=np.array([CAR]), ids=np.array([9]), centres=np.array([[36.5, 2.0, 0.5]]))
    assert where_at_0s(np.array([36.0, 2.0]), CAR, later, boxes0) == 'absent'
    far = dict(classes=np.array([CAR]), ids=np.array([5]), centres=np.array([[-60.0, 2.0, 0.5]]))
    assert where_at_0s(np.array([36.0, 2.0]), CAR, boxes, far) == 'outside 56+ m'
    inst = np.zeros((10, 10, 1), np.int64)
    inst[0:2, 4, 0] = 4001                                           # cut by the edge: still a centroid
    assert np.allclose(all_centroids(inst)[4001], [-40 + 1.0 * 0.4, -40 + 4.5 * 0.4])

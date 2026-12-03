"""Tests of analysis/anchor_order.py (the supervisor's note 2, 18 Nov). Run: pytest -q tools/panoptic/test_anchor_order.py"""
import math
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from analysis.anchor_order import majority_object, nearest_is_self, sample_stats, to_current  # noqa: E402


def rot(a):
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def test_a_point_fixed_in_the_world_comes_back_to_its_place_in_the_current_frame():
    """Frame 1's ego is 10 m along x and turned 90 degrees. The global point (12, 3) lies at R1^T (g - t1) =
    rot(-90) (2, 3) = (3, -2) in frame 1's own frame; brought back to frame 0 (the identity pose) it is (12, 3) again."""
    poses = [(np.eye(3), np.zeros(3)), (rot(math.pi / 2), np.array([10.0, 0, 0]))]
    cent = np.array([[[12.0, 3.0, 0.0]], [[3.0, -2.0, 0.0]]])
    assert np.allclose(to_current(cent, poses), [[[12, 3, 0]], [[12, 3, 0]]])


def test_nearest_previous_anchor_is_itself_only_where_the_order_holds():
    """Previous centroids at x 0, 5, 10; next at x 0.5, 9, 5.2: anchor 0's nearest is 0 (itself), anchor 1's is 2,
    anchor 2's is 1."""
    a = np.array([[0.0, 0, 0], [5, 0, 0], [10, 0, 0]])
    b = np.array([[0.5, 0, 0], [9, 0, 0], [5.2, 0, 0]])
    assert nearest_is_self(a, b).tolist() == [True, False, False]


def test_the_majority_object_needs_half_of_the_points():
    """Object 4001 fills voxel (100, 100, 5), whose centre is (0.2, 0.2, 0.2) m; 7002 fills (101, 100, 5). Anchor 0:
    3 of 4 points on 4001 -> 4001. Anchor 1: one point on each object, two in empty voxels -> none holds half -> 0.
    Anchor 2: all outside the grid -> 0. Anchor 3: exactly half on 7002 -> 7002 (at least half counts). Anchor 4:
    half on each, listed 7002 first -> the smaller ID, 4001."""
    inst = np.zeros((200, 200, 16), np.int64)
    inst[100, 100, 5], inst[101, 100, 5] = 4001, 7002
    on1, on2, empty, out = [0.2, 0.2, 0.2], [0.6, 0.2, 0.2], [5.0, 5.0, 0.2], [50.0, 0, 0]
    pts = np.array([[on1, on1, on1, empty], [on1, on2, empty, empty], [out, out, out, out], [on2, on2, empty, empty],
                    [on2, on2, on1, on1]])
    assert majority_object(pts, inst).tolist() == [4001, 0, 0, 7002, 4001]


def test_anchors_fixed_in_the_world_keep_their_order_and_objects_and_swapped_ones_do_not():
    """The ego drives 4 m along x between two frames. Anchor 0 sits on car 4001 at world (0.2, 0.2, 0.2), anchor 1 on
    pedestrian 7002 at (10.2, 0.2, 0.2); in frame 1's own frame they are 4 m further back, and so are the objects'
    voxels (100 -> 90 and 125 -> 115 in x). Fixed in the world: they move 0 m in the world and 4 m in the ego frame,
    each keeps its order and its object. Swapped in frame 1: neither keeps its order nor its object, but both objects
    are still held, each by the other anchor."""
    poses = [(np.eye(3), np.zeros(3)), (np.eye(3), np.array([4.0, 0, 0]))]
    insts = [np.zeros((200, 200, 16), np.int64) for _ in range(2)]
    insts[0][100, 100, 5], insts[0][125, 100, 5] = 4001, 7002
    insts[1][90, 100, 5], insts[1][115, 100, 5] = 4001, 7002
    own = np.array([[[0.2, 0.2, 0.2], [10.2, 0.2, 0.2]], [[-3.8, 0.2, 0.2], [6.2, 0.2, 0.2]]])   # [F, Q, 3]

    def dump(cent):
        return dict(cent=cent[None], pts=np.repeat(cent[:, :, None], 2, axis=2), cls=np.zeros((2, 2, 2), np.uint8))
    (row,) = sample_stats(dump(own), poses, insts)
    assert np.allclose(row['move_world'], 0) and np.allclose(row['move_ego'], 4.0)
    assert row['self_nearest'].all() and row['on_object'].all() and row['same_object'].all()
    swapped = own.copy()
    swapped[1] = own[1, ::-1]
    (row,) = sample_stats(dump(swapped), poses, insts)
    assert not row['self_nearest'].any() and not row['same_object'].any() and row['held_by_any'].all()
    assert np.allclose(row['move_world'], 10.0)


def test_the_current_frame_is_frame_0_also_when_its_pose_is_turned_and_moved():
    """Frame 0's ego stands at (5, 0) turned 90 degrees, frame 1's at (5, 4) with the same heading. The global point
    (5, 6) is at rot(-90) (0, 6) = (6, 0) in frame 0 and at rot(-90) (0, 2) = (2, 0) in frame 1; both come back as
    (6, 0) in frame 0."""
    poses = [(rot(math.pi / 2), np.array([5.0, 0, 0])), (rot(math.pi / 2), np.array([5.0, 4, 0]))]
    cent = np.array([[[6.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]]])
    assert np.allclose(to_current(cent, poses), [[[6, 0, 0]], [[6, 0, 0]]])


def test_nearest_is_asked_from_the_next_frames_anchors():
    """Previous anchors at x 0 and 2, next at x 1.1 and 5. Next anchor 0 (1.1) lies nearer previous anchor 1 (0.9 m)
    than its own (1.1 m): not kept. Next anchor 1 (5) is nearest to previous anchor 1: kept. (Asked from the previous
    frame's anchors instead, the answer would be [True, False].)"""
    a = np.array([[0.0, 0, 0], [2, 0, 0]])
    b = np.array([[1.1, 0, 0], [5, 0, 0]])
    assert nearest_is_self(a, b).tolist() == [False, True]

"""Tests for baselines.py (ego-motion warp of the copy-last baseline). Run: pytest -q test_baselines.py"""
import os

import numpy as np

from baselines import components, link, quat_to_mat, voxel_centers, warp
from panoptic_metrics import FREE_CLASS

CAR, PED = 4, 7
SHAPE = (10, 10, 4)


def labels():
    sem = np.full(SHAPE, FREE_CLASS, np.int64)
    inst = np.zeros(SHAPE, np.int64)
    sem[4:6, 4:6, 1], inst[4:6, 4:6, 1] = CAR, 3
    return sem, inst


def pose(yaw=0.0, t=(0.0, 0.0, 0.0)):
    q = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
    return quat_to_mat(q), np.asarray(t, float)


def test_quaternion_gives_a_yaw_rotation():
    np.testing.assert_allclose(quat_to_mat((np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4))),
                               [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)


def test_same_pose_returns_the_labels():
    sem, inst = labels()
    s, i = warp(sem, inst, pose(), pose(), voxel_centers(SHAPE))
    assert np.array_equal(s, sem) and np.array_equal(i, inst)


def test_ego_driving_forward_moves_static_objects_backwards():
    sem, inst = labels()
    s, i = warp(sem, inst, pose(), pose(t=(0.8, 0.0, 0.0)), voxel_centers(SHAPE))  # 2 voxels ahead
    assert np.array_equal(np.argwhere(i == 3), np.argwhere(inst == 3) - [2, 0, 0])
    assert np.all(s[8:, :, :] == FREE_CLASS)   # beyond the old grid: unknown, so free


def test_ego_turning_left_moves_objects_to_its_right():
    shape = (200, 200, 16)                          # the real grid: x, y in [-40, 40] m
    s0 = np.full(shape, FREE_CLASS, np.int64)
    i0 = np.zeros(shape, np.int64)
    s0[110, 100, 1], i0[110, 100, 1] = CAR, 7       # centre at x = 4.2 m ahead, y = 0.2 m
    _, i = warp(s0, i0, pose(), pose(yaw=np.pi / 2), voxel_centers(shape))
    # after a 90 degree left turn in place it sits 4.2 m to the right: x = 0.2, y = -4.2
    assert np.argwhere(i == 7).tolist() == [[100, 89, 1]]


def test_components_split_by_class_and_connectivity():
    sem = np.full(SHAPE, FREE_CLASS, np.int64)
    sem[1:3, 1:3, 1] = CAR            # car A
    sem[3, 3, 1] = CAR                # touches A diagonally: same component (26-neighbourhood)
    sem[7:9, 7:9, 1] = CAR            # car B, apart
    sem[5, 1, 1] = PED                # a pedestrian, its own component
    inst, sizes = components(sem)
    assert len(sizes) == 3 and sorted(sizes.values()) == [1, 4, 5]
    assert inst[1, 1, 1] == inst[3, 3, 1] != inst[7, 7, 1]
    assert np.all(inst[sem == FREE_CLASS] == 0)
    _, big = components(sem, min_voxels=2)
    assert sorted(big.values()) == [4, 5]


def test_link_keeps_ids_of_static_objects_and_numbers_new_ones():
    centers = voxel_centers(SHAPE)
    prev = np.full(SHAPE, FREE_CLASS, np.int64)
    prev[1:3, 1:3, 1] = CAR
    prev_ids = np.where(prev == CAR, 7, 0)
    # the ego drives 0.4 m forward: the parked car moves one voxel back; a new pedestrian appears
    sem = np.full(SHAPE, FREE_CLASS, np.int64)
    sem[0:2, 1:3, 1] = CAR
    sem[6, 6, 1] = PED
    comp, _ = components(sem)
    ids, lut, next_id = link(prev, prev_ids, sem, comp, pose(), pose(t=(0.4, 0, 0)), centers, next_id=8)
    assert set(np.unique(ids[sem == CAR])) == {7}
    assert set(np.unique(ids[sem == PED])) == {8} and next_id == 9


def test_link_with_nothing_to_carry():
    centers = voxel_centers(SHAPE)
    empty = np.full(SHAPE, FREE_CLASS, np.int64)
    sem = empty.copy()
    sem[2, 2, 1] = CAR
    comp, _ = components(sem)
    ids, _, next_id = link(empty, np.zeros(SHAPE, np.int64), sem, comp, pose(), pose(), centers, next_id=1)
    assert ids[2, 2, 1] == 1 and next_id == 2


def test_constant_velocity_moves_boxes_with_time(tmp_path):
    from baselines import constant_velocity

    centers = voxel_centers((200, 200, 16)).reshape(200, 200, 16, 3)

    def car_at(x0, x1):  # forecast car voxels with centres in [x0, x1] x [-0.8, 0.8] x [0, 1.2]
        c = centers
        return (c[..., 0] > x0) & (c[..., 0] < x1) & (abs(c[..., 1]) < 0.8) & (c[..., 2] > 0) & (c[..., 2] < 1.2)

    infos = [{"scene_name": "s", "token": f"t{n}", "timestamp": n * 500_000, "pose": pose()} for n in range(3)]
    box = (np.array([10.0, 0.0, 0.6]), np.array([2.0, 4.0, 1.6]), np.eye(3), CAR, np.array([2.0, 0.0, 0.0]))
    frame0 = car_at(8.2, 11.8)
    frame1 = car_at(10.2, 13.8) | car_at(-22.0, -18.0)     # moved car + an unrelated far car
    arrays = {}
    for k, m in enumerate((frame0, frame1)):
        arrays[f"occ_loc_{k}"] = np.argwhere(m)
        arrays[f"sem_pred_{k}"] = np.full(int(m.sum()), CAR)
    np.savez(tmp_path / "t0.npz", **arrays)

    (s0, i0, _), (s1, i1, _) = constant_velocity(infos, [[box], [], []], str(tmp_path), [0, 2])(0, [0, 1])
    assert set(np.unique(i0[frame0])) == {1}
    assert set(np.unique(i1[car_at(10.2, 13.8)])) == {1}    # box centre moved 2 m/s x 1 s to x = 12
    assert set(np.unique(i1[car_at(-22.0, -18.0)])) == {0}  # no box there: unlabelled


def test_rigid_propagation_moves_the_0s_mask_onto_the_models_centroid(tmp_path):
    from baselines import rigid_propagation

    road_class = 11
    infos = [{"scene_name": "s", "token": f"t{n}", "timestamp": n * 500_000, "pose": pose(t=(0.4 * n, 0.0, 0.0))}
             for n in range(3)]                                     # the ego drives 0.8 m by the 1 s frame
    car0 = {(120 + d, 100, 2): (CAR, 5) for d in range(3)}         # a 3-voxel car at 0 s
    road = {(100 + d, 120, 0): (road_class, 0) for d in range(4)}
    frames = ({**car0, (90, 90, 2): (PED, 6), **road},              # 0 s, with a pedestrian
              {(125, 100, 2): (CAR, 5), (126, 101, 3): (CAR, 0), **road})  # 1 s: the car as one voxel, no pedestrian
    arrays = {}
    for k, cells in enumerate(frames):
        arrays.update({f"occ_loc_{k}": np.array(list(cells), np.int64),
                       f"sem_pred_{k}": np.array([c for c, _ in cells.values()]),
                       f"inst_pred_{k}": np.array([i for _, i in cells.values()])})
    np.savez(tmp_path / "t0.npz", **arrays)

    (s0, i0, _), (s1, i1, _) = rigid_propagation(infos, str(tmp_path), [0, 2])(0, [0, 1])
    assert i0[121, 100, 2] == 5 and i0[90, 90, 2] == 6                # 0 s is the model's own
    assert sorted(map(tuple, np.argwhere(i1 == 5).tolist())) == [(124, 100, 2), (125, 100, 2), (126, 100, 2)]
    assert all(s1[c] == CAR for c in [(124, 100, 2), (126, 100, 2)])  # shape kept, centred on the model's car
    assert not (i1 == 6).any()                                        # not predicted at 1 s: dropped
    assert all(s1[c] == road_class for c in road)                     # stuff stays
    assert s1[126, 101, 3] == CAR and i1[126, 101, 3] == 0            # unclaimed thing voxels stay as they are


def test_perturbed_boxes_keep_or_drop_and_shift_only_in_the_plane():
    from baselines import perturb_boxes
    box = (np.array([1.0, 2.0, 0.5]), np.array([2.0, 4.0, 1.5]), np.eye(3), 4, np.array([1.0, 0.0, 0.0]))
    same, = perturb_boxes([box], np.random.default_rng(0))
    assert all(np.array_equal(a, b) for a, b in zip(same, box) if isinstance(a, np.ndarray))
    assert perturb_boxes([box] * 5, np.random.default_rng(0), drop=1.0) == []
    moved, = perturb_boxes([box], np.random.default_rng(0), centre=0.5, yaw=0.2, velocity=1.0)
    assert moved[0][2] == 0.5 and not np.allclose(moved[0][:2], box[0][:2])          # z kept, x and y moved
    assert np.isclose(np.linalg.det(moved[2]), 1.0) and moved[2][2, 2] == 1.0        # still a yaw rotation


def test_oracle_ids_shell_false_positive_segments_and_relabel(tmp_path):
    from baselines import oracle_ids
    from eval_panoptic import GRID

    manmade = 15
    gt_sem = np.full(GRID, FREE_CLASS, np.int64)
    gt_inst = np.zeros(GRID, np.int64)
    gt_sem[100:103, 100, 2], gt_inst[100:103, 100, 2] = CAR, 3       # a true 3-voxel car
    os.makedirs(tmp_path / "gt" / "s" / "t0")
    np.savez(tmp_path / "gt" / "s" / "t0" / "labels.npz", semantics=gt_sem, instances=gt_inst,
             mask_camera=np.ones(GRID, bool))
    cells = {(100, 100, 2): CAR, (101, 100, 2): CAR,                 # on the car
             (102, 100, 2): manmade,                                 # on the car, labelled stuff
             (103, 100, 2): CAR,                                     # its shell
             (110, 100, 2): CAR, (111, 100, 2): CAR,                 # a hallucinated car
             (130, 130, 2): PED}                                     # a hallucinated pedestrian
    np.savez(tmp_path / "t0.npz", occ_loc_0=np.array(list(cells), np.int64), sem_pred_0=np.array(list(cells.values())))
    infos = [{"scene_name": "s", "token": "t0"}]

    def run(**kw):
        (sem, inst, _), = oracle_ids(infos, str(tmp_path / "gt"), str(tmp_path), [0], **kw)(0, [0])
        return [int(sem[c]) for c in cells], [int(inst[c]) for c in cells]

    sem, ids = run()
    assert ids == [3, 3, 3, 0, 0, 0, 0] and sem[2] == manmade         # ub: only the voxels on the car (stuff: no segment)
    assert run(shell=1.0)[1] == [3, 3, 3, 3, 0, 0, 0]                 # the shell joins the car
    ids = run(shell=1.0, fp_segments=True)[1]
    assert ids[:4] == [3] * 4 and ids[4] == ids[5]                    # one segment per hallucinated object,
    assert len({3, ids[4], ids[6]}) == 3                              # distinct from the true IDs
    sem, ids = run(relabel=True)
    assert sem[2] == CAR and ids[2] == 3 and sem[3] == CAR            # the car's own voxels take its class


def test_head_plus_components_keeps_the_heads_ids_and_splits_the_rest(tmp_path):
    from baselines import COMPONENT_IDS, head_plus_components
    from eval_panoptic import GRID

    manmade, cone = 15, 8
    gt_sem = np.full(GRID, FREE_CLASS, np.int64)
    gt_inst = np.zeros(GRID, np.int64)
    gt_sem[100:103, 100, 2], gt_inst[100:103, 100, 2] = CAR, 3       # a true car
    gt_sem[120:122, 120, 2], gt_inst[120:122, 120, 2] = PED, 5       # a true pedestrian
    os.makedirs(tmp_path / "gt" / "s" / "t0")
    np.savez(tmp_path / "gt" / "s" / "t0" / "labels.npz", semantics=gt_sem, instances=gt_inst,
             mask_camera=np.ones(GRID, bool))
    cells = {(100, 100, 2): CAR, (101, 100, 2): CAR, (102, 100, 2): CAR,   # the head's car, ID 1
             (120, 120, 2): manmade, (121, 120, 2): manmade,                # the pedestrian, labelled stuff, no ID
             (140, 140, 2): cone}                                           # a hallucinated cone, no ID
    np.savez(tmp_path / "t0.npz", occ_loc_0=np.array(list(cells), np.int64), sem_pred_0=np.array(list(cells.values())),
             inst_pred_0=np.array([1, 1, 1, 0, 0, 0]), score_ids=np.array([1]), score_vals=np.array([0.9]))
    infos = [{"scene_name": "s", "token": "t0"}]

    def run(**kw):
        (sem, inst, scores), = head_plus_components(infos, str(tmp_path), [0], **kw)(0, [0])
        return [int(sem[c]) for c in cells], [int(inst[c]) for c in cells], scores

    sem, ids, scores = run(min_voxels=1)
    assert ids[:3] == [1, 1, 1] and ids[3:5] == [0, 0] and ids[5] >= COMPONENT_IDS   # the cone becomes a segment
    assert scores[1] == 0.9 and scores[ids[5]] < 0.9
    assert run(min_voxels=2)[1][5] == 0 and run(min_voxels=1, classes=[PED])[1][5] == 0
    sem, ids, _ = run(min_voxels=1, gt_root=str(tmp_path / "gt"))                    # oracle: true classes first
    assert sem[3:5] == [PED, PED] and ids[3] == ids[4] >= COMPONENT_IDS and ids[3] != ids[5]
    assert run(min_voxels=1, gt_root=str(tmp_path / "gt"), relabel_from="thing")[1][3:5] == [0, 0]
    assert run(min_voxels=1, gt_root=str(tmp_path / "gt"), relabel_from="stuff")[0][3:5] == [PED, PED]

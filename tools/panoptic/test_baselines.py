"""Tests for baselines.py (ego-motion warp of the copy-last baseline). Run: pytest -q test_baselines.py"""
import os

import numpy as np

from baselines import components, link, quat_to_mat, voxel_centers, warp
from panoptic_metrics import FREE_CLASS

CAR, PED, TRUCK = 4, 7, 10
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


def test_detector_boxes_follow_the_tokens_forecast_into_each_ego_frame(tmp_path):
    from baselines import detector_boxes

    centers = voxel_centers((200, 200, 16)).reshape(200, 200, 16, 3)

    def car_at(x0, x1):
        c = centers
        return (c[..., 0] > x0) & (c[..., 0] < x1) & (abs(c[..., 1]) < 0.8) & (c[..., 2] > 0) & (c[..., 2] < 1.2)

    # the ego drives 1 m forward per keyframe; the tokens' boxes are in the 0 s ego frame
    infos = [{"scene_name": "s", "token": f"t{n}", "timestamp": n * 500_000, "pose": pose(t=(n, 0.0, 0.0))}
             for n in range(3)]
    boxes = {"t0": dict(centres=np.array([[10.0, 0.0, 0.6], [-20.0, 0.0, 0.6]]), yaw=np.zeros(2),
                        wlh=np.array([[2.0, 4.0, 1.6], [2.0, 4.0, 1.6]]), classes=np.array([CAR, CAR]),
                        scores=np.array([0.9, 0.1]),                       # the second token is below score_thr
                        future_centres=np.array([[[13.0, 0.0, 0.6]], [[-20.0, 0.0, 0.6]]]), future_yaw=np.zeros((2, 1)),
                        future_exist=np.array([[0.9], [0.9]]))}
    frame0 = car_at(8.2, 11.8) | car_at(-21.8, -18.2)
    frame1 = car_at(9.2, 12.8)                              # x = 13 in the 0 s frame is x = 11 two keyframes later
    arrays = {}
    for k, m in enumerate((frame0, frame1)):
        arrays[f"occ_loc_{k}"] = np.argwhere(m)
        arrays[f"sem_pred_{k}"] = np.full(int(m.sum()), CAR)
    np.savez(tmp_path / "t0.npz", **arrays)

    (s0, i0, sc0), (s1, i1, _) = detector_boxes(infos, boxes, str(tmp_path), [0, 2])(0, [0, 1])
    assert set(np.unique(i0[car_at(8.2, 11.8)])) == {1} and sc0 == {1: 0.9}
    assert set(np.unique(i0[car_at(-21.8, -18.2)])) == {0}
    assert set(np.unique(i1[frame1])) == {1}
    boxes["t0"]["future_exist"][0] = 0.1                    # the token expects its object gone by then
    (_, i1, _), = detector_boxes(infos, boxes, str(tmp_path), [0, 2])(0, [1])
    assert not i1.any()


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


def test_painted_boxes_complete_the_heads_object_and_add_the_ones_it_has_no_voxels_for(tmp_path):
    """b3 --paint (10 Nov): the forecast holds the rear 70% of a car under the head's ID 7 and nothing of a second car.
    Painted beside the head's IDs ('own'), the first box joins ID 7 and fills the rest of its grown box, the second
    gets an ID of its own on exactly the voxels whose centres lie in its box grown by 0.2 m per side. Painted alone
    ('only'), the head's ID is gone and both boxes carry their own."""
    from baselines import PAINT_IDS, detector_boxes

    c = voxel_centers((200, 200, 16)).reshape(200, 200, 16, 3)

    def block(x0, x1, y=0.8, z0=0.0, z1=1.2):
        return (c[..., 0] > x0) & (c[..., 0] < x1) & (abs(c[..., 1]) < y) & (c[..., 2] > z0) & (c[..., 2] < z1)

    infos = [{"scene_name": "s", "token": "t0", "timestamp": 0, "pose": pose()}]
    boxes = {"t0": dict(centres=np.array([[-20.0, 0.0, 0.6], [10.0, 0.0, 0.6]]), yaw=np.zeros(2),
                        wlh=np.array([[2.0, 3.8, 1.4], [2.0, 3.8, 1.4]]), classes=np.array([TRUCK, CAR]),
                        scores=np.array([0.5, 0.9]), future_centres=np.zeros((2, 0, 3)), future_yaw=np.zeros((2, 0)),
                        future_exist=np.zeros((2, 0)))}
    rear = block(7.9, 11.0, y=1.2, z0=-0.3, z1=1.5)        # the rear 70% of the grown box
    np.savez(tmp_path / "t0.npz", occ_loc_0=np.argwhere(rear), sem_pred_0=np.full(int(rear.sum()), CAR),
             inst_pred_0=np.full(int(rear.sum()), 7))
    grown = [block(x - 2.1, x + 2.1, y=1.2, z0=-0.3, z1=1.5) for x in (10.0, -20.0)]      # each box grown by 0.2 m
    assert grown[0].sum() == 10 * 6 * 4 and rear.sum() == 7 * 6 * 4   # no voxel centre on a box face

    (sem, inst, scores), = detector_boxes(infos, boxes, str(tmp_path), [0], paint="own")(0, [0])
    assert set(np.unique(inst[grown[0]])) == {7} and (sem[grown[0]] == CAR).all()
    assert set(np.unique(inst[grown[1]])) == {PAINT_IDS + 1} and (sem[grown[1]] == TRUCK).all()
    assert (inst > 0).sum() == grown[0].sum() + grown[1].sum() and scores[PAINT_IDS + 1] == 0.5

    (sem, inst, _), = detector_boxes(infos, boxes, str(tmp_path), [0], paint="only")(0, [0])
    assert set(np.unique(inst[grown[0]])) == {PAINT_IDS + 2} and set(np.unique(inst[grown[1]])) == {PAINT_IDS + 1}
    assert (inst > 0).sum() == grown[0].sum() + grown[1].sum()


def test_painted_boxes_keep_one_id_over_the_forecast_and_tokens_paint_under_their_own_ids(tmp_path):
    """Two frames, the ego standing still. Without token indices, the car's box joins the head's ID 13 at 0 s, where
    the head holds its rear; two keyframes later the head holds nothing of it, and the painted car still carries 13
    (not an ID of its own: that would be an ID switch). With token indices (the head's own tokens: token 12 gave ID
    13, token 40 would give 41), the boxes paint under those IDs; 'new' then adds only the truck, whose token holds no
    voxel, and leaves the car as the head claimed it."""
    from baselines import PAINT_IDS, detector_boxes

    c = voxel_centers((200, 200, 16)).reshape(200, 200, 16, 3)

    def block(x0, x1, y=1.2, z0=-0.3, z1=1.5):
        return (c[..., 0] > x0) & (c[..., 0] < x1) & (abs(c[..., 1]) < y) & (c[..., 2] > z0) & (c[..., 2] < z1)

    infos = [{"scene_name": "s", "token": f"t{n}", "timestamp": n * 500_000, "pose": pose()} for n in range(3)]
    centres = np.array([[-20.0, 0.0, 0.6], [10.0, 0.0, 0.6]])
    b = dict(centres=centres, yaw=np.zeros(2), wlh=np.array([[2.0, 3.8, 1.4], [2.0, 3.8, 1.4]]),
             classes=np.array([TRUCK, CAR]), scores=np.array([0.5, 0.9]), future_centres=centres[:, None],
             future_yaw=np.zeros((2, 1)), future_exist=np.ones((2, 1)))
    rear, car, truck = block(7.9, 11.0), block(7.9, 12.1), block(-22.1, -17.9)
    np.savez(tmp_path / "t0.npz", occ_loc_0=np.argwhere(rear), sem_pred_0=np.full(int(rear.sum()), CAR),
             inst_pred_0=np.full(int(rear.sum()), 13), occ_loc_1=np.zeros((0, 3), int), sem_pred_1=np.zeros(0, int),
             inst_pred_1=np.zeros(0, int))

    frames = detector_boxes(infos, {"t0": b}, str(tmp_path), [0, 2], paint="own")(0, [0, 1])
    for _, inst, _ in frames:
        assert set(np.unique(inst[car])) == {13} and set(np.unique(inst[truck])) == {PAINT_IDS + 1}

    b["tokens"] = np.array([40, 12])
    (_, i0, scores), (_, i1, _) = detector_boxes(infos, {"t0": b}, str(tmp_path), [0, 2], paint="own")(0, [0, 1])
    assert set(np.unique(i0[car])) == {13} and set(np.unique(i0[truck])) == {41} and scores == {41: 0.5, 13: 0.9}
    assert set(np.unique(i1[car])) == {13} and set(np.unique(i1[truck])) == {41}
    (_, i0, _), (_, i1, _) = detector_boxes(infos, {"t0": b}, str(tmp_path), [0, 2], paint="new")(0, [0, 1])
    assert set(np.unique(i0[rear])) == {13} and (i0[car & ~rear] == 0).all() and set(np.unique(i0[truck])) == {41}
    assert set(np.unique(i1[car])) == {13} and set(np.unique(i1[truck])) == {41}   # the head holds neither there


def test_new_only_painting_still_completes_the_boxes_below_a_volume(tmp_path):
    """b3 --paint new --paint-complete 4 (10 Nov): the head's tokens hold the rear of a car (ID 13) and the lower half
    of a pedestrian (ID 6). The pedestrian's box (0.7 x 0.7 x 1.5 m: 0.7 m^3) is completed under its token's ID; the
    car's (10.6 m^3) paints nothing, as with 'new' alone, where the pedestrian stays half too."""
    from baselines import detector_boxes

    c = voxel_centers((200, 200, 16)).reshape(200, 200, 16, 3)

    def block(x0, x1, y, z0, z1):
        return (c[..., 0] > x0) & (c[..., 0] < x1) & (abs(c[..., 1]) < y) & (c[..., 2] > z0) & (c[..., 2] < z1)

    infos = [{"scene_name": "s", "token": "t0", "timestamp": 0, "pose": pose()}]
    b = dict(centres=np.array([[10.0, 0.0, 0.6], [-10.0, 0.0, 0.6]]), yaw=np.zeros(2),
             wlh=np.array([[2.0, 3.8, 1.4], [0.7, 0.7, 1.5]]), classes=np.array([CAR, PED]),
             scores=np.array([0.9, 0.6]), future_centres=np.zeros((2, 0, 3)), future_yaw=np.zeros((2, 0)),
             future_exist=np.zeros((2, 0)), tokens=np.array([12, 5]))
    rear, car = block(7.9, 11.0, 1.2, -0.3, 1.5), block(7.9, 12.1, 1.2, -0.3, 1.5)
    legs, person = block(-10.55, -9.45, 0.55, -0.35, 0.6), block(-10.55, -9.45, 0.55, -0.35, 1.55)
    assert legs.sum() == 2 * 2 * 2 and person.sum() == 2 * 2 * 4        # the pedestrian's box grown by 0.2 m per side
    held = rear | legs
    np.savez(tmp_path / "t0.npz", occ_loc_0=np.argwhere(held), sem_pred_0=np.where(rear[held], CAR, PED),
             inst_pred_0=np.where(rear[held], 13, 6))

    (sem, inst, _), = detector_boxes(infos, {"t0": b}, str(tmp_path), [0], paint="new", complete_below=4.0)(0, [0])
    assert (inst == 6).sum() == person.sum() and (inst[person] == 6).all() and (sem[person] == PED).all()
    assert (inst == 13).sum() == rear.sum() and (inst[car & ~rear] == 0).all()
    (_, inst, _), = detector_boxes(infos, {"t0": b}, str(tmp_path), [0], paint="new")(0, [0])
    assert (inst == 6).sum() == legs.sum() and (inst == 13).sum() == rear.sum()


def test_saved_baseline_output_reads_back_as_the_same_prediction(tmp_path):
    """--save-dir: a baseline's dense output written per sample reads back through eval_panoptic.preds_from_file as
    the same classes, IDs and scores, a painted ID (50000 + n) included, and only the occupied voxels are stored."""
    from baselines import PAINT_IDS, saving
    from eval_panoptic import preds_from_file

    rng = np.random.default_rng(0)
    frames = []
    for _ in range(2):
        sem = np.full((200, 200, 16), 17, dtype=np.int64)
        inst = np.zeros((200, 200, 16), dtype=np.int64)
        loc = tuple(rng.integers(0, [200, 200, 16], (500, 3)).T)
        sem[loc] = rng.integers(1, 17, 500)
        thing = sem[loc] <= 10
        inst[tuple(a[thing] for a in loc)] = rng.choice([3, 41, PAINT_IDS + 7], int(thing.sum()))
        frames.append((sem, inst, {3: 0.9, 41: 0.5, PAINT_IDS + 7: 0.25}))
    infos = [{"scene_name": "s", "token": "tok"}]
    out = saving(lambda i, ks: [frames[k] for k in ks], infos, str(tmp_path / "preds"))(0, [0, 1])
    assert out[0][0] is frames[0][0]
    with np.load(tmp_path / "preds" / "tok.npz") as d:
        assert len(d["occ_loc_0"]) == (frames[0][0] != 17).sum()
    for (sem, inst, scores), (s2, i2, sc2) in zip(frames, preds_from_file(str(tmp_path / "preds" / "tok.npz"), [0, 1])):
        assert np.array_equal(sem, s2) and np.array_equal(inst, i2)
        assert set(sc2) == set(scores) and all(abs(sc2[k] - v) < 1e-6 for k, v in scores.items())


# ------------------------------------------------------------------ b7: DBSCAN on the forecast (16 Nov)
def partition(inst):
    """The grouping of a frame's voxels with an ID, independent of the numbers: a set of frozensets of voxels."""
    out = {}
    for v in zip(*np.nonzero(inst)):
        out.setdefault(int(inst[v]), set()).add(tuple(int(a) for a in v))
    return {frozenset(g) for g in out.values()}


def test_dbscan_eps_is_in_metres_joins_the_pieces_of_a_class_and_never_crosses_classes():
    """Car A fills x 1-2, y 1-2 at z 1 (4 voxels); car piece B fills x 4, y 1-2 (2 voxels), one empty voxel away: their
    nearest centres are 2 voxels = 0.8 m apart. A pedestrian voxel at x 5, y 1 touches B. eps 0.7 m: A, B and the
    pedestrian are three clusters (sizes 4, 2, 1); eps 0.9 m: A and B are one car (6), the pedestrian stays apart."""
    from baselines import dbscan_clusters
    sem = np.full(SHAPE, FREE_CLASS, np.int64)
    sem[1:3, 1:3, 1] = CAR
    sem[4, 1:3, 1] = CAR
    sem[5, 1, 1] = PED
    inst, sizes = dbscan_clusters(sem, 0.7, 1)
    assert sorted(sizes.values()) == [1, 2, 4] and inst[1, 1, 1] != inst[4, 1, 1] != inst[5, 1, 1]
    inst, sizes = dbscan_clusters(sem, 0.9, 1)
    assert sorted(sizes.values()) == [1, 6] and inst[1, 1, 1] == inst[4, 2, 1] != inst[5, 1, 1]
    assert set(sizes) == set(np.unique(inst[inst > 0]).tolist()) == {1, 2}      # numbered 1..n without gaps
    assert np.all(inst[sem == FREE_CLASS] == 0)


def test_dbscan_min_samples_leaves_stray_voxels_and_thin_clusters_without_an_id():
    """A 2 x 2 car block: within 0.7 m of each of its voxels lie the voxel itself and the other three (0.4, 0.4,
    0.57 m), 4 in all, so it is a cluster up to min_samples 4 and noise from 5. A stray car voxel far away has only
    itself: noise from min_samples 2. The same for a 2 x 2 pedestrian block and a stray pedestrian voxel, a class
    clustered after the car's. Noise voxels get ID 0 in every class."""
    from baselines import dbscan_clusters
    sem = np.full(SHAPE, FREE_CLASS, np.int64)
    sem[1:3, 1:3, 1] = CAR
    sem[8, 8, 1] = CAR
    sem[5:7, 5:7, 1] = PED
    sem[8, 1, 1] = PED
    assert sorted(dbscan_clusters(sem, 0.7, 1)[1].values()) == [1, 1, 4, 4]
    inst, sizes = dbscan_clusters(sem, 0.7, 2)
    assert sizes == {1: 4, 2: 4} and inst[8, 8, 1] == 0 and inst[8, 1, 1] == 0
    assert np.all(inst[1:3, 1:3, 1] == 1) and np.all(inst[5:7, 5:7, 1] == 2)
    assert list(dbscan_clusters(sem, 0.7, 4)[1].values()) == [4, 4]
    inst, sizes = dbscan_clusters(sem, 0.7, 5)
    assert sizes == {} and not inst.any()


def test_dbscan_at_0_7_m_is_the_26_neighbourhood_and_at_0_5_m_the_6_neighbourhood():
    """On a random sparse grid of three thing classes and a stuff class, DBSCAN with min_samples 1 groups the voxels
    exactly as scipy's connected components: eps 0.7 m (corner neighbours at 0.69 m, the next distance 0.8 m) as B2's
    26-neighbourhood, eps 0.5 m (face neighbours at 0.4 m, edges at 0.57 m) as the 6-neighbourhood."""
    from scipy import ndimage
    from baselines import dbscan_clusters
    rng = np.random.default_rng(0)
    sem = np.full((16, 16, 6), FREE_CLASS, np.int64)
    pick = rng.random(sem.shape)
    sem[pick < 0.12] = CAR
    sem[(pick >= 0.12) & (pick < 0.2)] = PED
    sem[(pick >= 0.2) & (pick < 0.25)] = TRUCK
    sem[(pick >= 0.25) & (pick < 0.3)] = 11                                  # stuff: never clustered
    assert partition(dbscan_clusters(sem, 0.7, 1)[0]) == partition(components(sem)[0])
    six = np.zeros(sem.shape, np.int64)
    for n, c in enumerate((CAR, PED, TRUCK)):
        lab, _ = ndimage.label(sem == c)                                     # scipy's default: faces only
        six = np.where(lab > 0, lab + 1000 * (n + 1), six)
    assert partition(dbscan_clusters(sem, 0.5, 1)[0]) == partition(six)
    assert len(partition(dbscan_clusters(sem, 0.5, 1)[0])) > len(partition(components(sem)[0]))   # the two differ


def test_b7_links_its_clusters_over_the_frames_as_b2_does(tmp_path):
    """Two frames at the same pose. At 0 s a car is cut in two (x 100-101 and x 103-104 at y 100, z 2, a one-voxel
    gap: 0.8 m); at 1 s it is whole (x 100-104). eps 0.9 m: one ID for the car in both frames. eps 0.7 m (B2): two IDs
    at 0 s; at 1 s the whole car (5 voxels) overlaps each piece by 2 (IoU 2 / 5), takes the first piece's ID by the
    greedy rule (the stable order of equal IoUs), and the second piece's ID ends at 0 s."""
    from baselines import dbscan_clusters, semantics_components
    from eval_panoptic import GRID
    def frame(xs):
        return np.array([(x, 100, 2) for x in xs], np.int64), np.full(len(xs), CAR)
    loc0, sem0 = frame([100, 101, 103, 104])
    loc1, sem1 = frame([100, 101, 102, 103, 104])
    np.savez(tmp_path / "t0.npz", occ_loc_0=loc0, sem_pred_0=sem0, inst_pred_0=np.zeros(4, np.int64),
             occ_loc_1=loc1, sem_pred_1=sem1, inst_pred_1=np.zeros(5, np.int64))
    infos = [{"scene_name": "s", "token": "t0", "pose": pose()}, {"scene_name": "s", "token": "t1", "pose": pose()}]

    def run(eps):
        preds = semantics_components(infos, str(tmp_path), [0, 1],
                                     cluster=lambda sem: dbscan_clusters(sem, eps, 1))(0, [0, 1])
        return [[int(inst[tuple(v)]) for v in loc] for (_, inst, _), loc in zip(preds, (loc0, loc1))], preds
    (ids0, ids1), preds = run(0.9)
    assert len(set(ids0)) == 1 and set(ids1) == set(ids0) and ids0[0] > 0
    assert preds[0][2] == {ids0[0]: 4.0} and preds[1][2] == {ids0[0]: 5.0}     # score = cluster size
    (ids0, ids1), _ = run(0.7)
    assert ids0[0] == ids0[1] != ids0[2] == ids0[3] and set(ids1) == {ids0[0]}
    assert GRID[0] > 104

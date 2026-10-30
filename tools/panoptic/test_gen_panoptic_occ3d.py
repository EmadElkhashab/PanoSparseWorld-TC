"""Tests for gen_panoptic_occ3d.py on synthetic boxes (no nuScenes needed).
 
Run: pytest -q test_gen_panoptic_occ3d.py
"""
import numpy as np
import pytest
 
from gen_panoptic_occ3d import (
    PC_RANGE,
    Box3D,
    TokenMap,
    assign_instances,
    inside_box,
    voxel_centers,
)
 
CAR, PED, ROAD, FREE = 4, 7, 11, 17
# Small grid with Occ3D's 0.4 m voxels: x, y in [0, 4] m, z in [0, 1.6] m.
SMALL_RANGE = (0.0, 0.0, 0.0, 4.0, 4.0, 1.6)
SMALL_GRID = (10, 10, 4)
 
 
def yaw_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
 
 
def box(center, wlh, yaw=0.0, cls=CAR, inst_id=1):
    return Box3D(np.asarray(center, float), np.asarray(wlh, float), yaw_matrix(yaw), cls, inst_id)
 
 
def empty_scene():
    sem = np.full(SMALL_GRID, FREE, dtype=np.uint8)
    sem[:, :, 0] = ROAD
    return sem
 
 
def run(sem, boxes, **kw):
    centers = voxel_centers(SMALL_GRID, SMALL_RANGE)
    return assign_instances(sem, boxes, centers, pc_range=SMALL_RANGE, **kw)
 
 
def test_voxel_centers_match_occ3d_grid():
    c = voxel_centers()
    assert c.shape == (200, 200, 16, 3)
    np.testing.assert_allclose(c[0, 0, 0], [-39.8, -39.8, -0.8])
    np.testing.assert_allclose(c[-1, -1, -1], [39.8, 39.8, 5.2])
    assert PC_RANGE == (-40.0, -40.0, -1.0, 40.0, 40.0, 5.4)
 
 
def test_axis_aligned_box_labels_its_car_voxels_only():
    sem = empty_scene()
    sem[2:6, 2:5, 1:3] = CAR        # 1.6 m x 1.2 m x 0.8 m block
    sem[8, 8, 1] = CAR              # a far car voxel, outside the box
    # Box center at the block center (x 0.8..2.4, y 0.8..2.0, z 0.4..1.2).
    b = box(center=(1.6, 1.4, 0.8), wlh=(1.2, 1.6, 0.8))
    inst, st = run(sem, [b], fallback_enlarge=0.0)
    assert np.all(inst[2:6, 2:5, 1:3] == 1)
    assert inst[8, 8, 1] == 0
    assert np.all(inst[:, :, 0] == 0)   # road stays stuff
    assert st["void_voxels"] == 1 and st["instances"] == 1
 
 
def test_rotated_box_uses_its_heading():
    b = box(center=(0.0, 0.0, 0.0), wlh=(1.0, 4.0, 2.0), yaw=np.pi / 4)
    pts = np.array([[1.0, 1.0, 0.0],    # along the heading: inside
                    [1.0, -1.0, 0.0]])  # across the heading: outside
    assert inside_box(pts, b).tolist() == [True, False]
 
 
def test_margin_grows_the_box_symmetrically():
    b = box(center=(0.0, 0.0, 0.0), wlh=(1.0, 2.0, 1.0))
    p = np.array([[1.1, 0.0, 0.0]])     # 0.1 m beyond the front face
    assert not inside_box(p, b, 0.0)[0]
    assert inside_box(p, b, 0.4)[0]     # +0.2 m per side
 
 
def test_overlapping_boxes_nearest_center_wins():
    sem = empty_scene()
    sem[2:8, 4, 1] = CAR                # a row of car voxels along x
    b1 = box(center=(1.6, 1.8, 0.6), wlh=(0.8, 2.4, 0.8), inst_id=1)
    b2 = box(center=(2.4, 1.8, 0.6), wlh=(0.8, 2.4, 0.8), inst_id=2)
    inst, _ = run(sem, [b1, b2], fallback_enlarge=0.0)
    # voxel x index 3 has center 1.4 (closer to b1); index 6 has 2.6 (closer to b2)
    assert inst[3, 4, 1] == 1
    assert inst[6, 4, 1] == 2
 
 
def test_box_of_another_class_never_claims_voxels():
    sem = empty_scene()
    sem[2:4, 2:4, 1] = PED
    b = box(center=(1.2, 1.2, 0.6), wlh=(1.0, 1.0, 1.0), cls=CAR)
    inst, st = run(sem, [b])
    assert np.all(inst == 0)
    assert st["void_voxels"] == 4
 
 
def test_fallback_pass_catches_voxels_just_outside_the_box():
    sem = empty_scene()
    sem[2:4, 2:4, 1] = CAR              # centers at x, y in {1.0, 1.4}
    sem[4, 2, 1] = CAR                  # center x = 1.8: 0.2 m outside the box below
    b = box(center=(1.2, 1.2, 0.6), wlh=(0.8, 0.8, 0.4))   # covers x, y in [0.8, 1.6]
    strict, st0 = run(sem, [b], fallback_enlarge=0.0)
    grown, st1 = run(sem, [b], fallback_enlarge=0.8)
    assert strict[4, 2, 1] == 0 and st0["void_voxels"] == 1
    assert grown[4, 2, 1] == 1 and st1["pass2_voxels"] == 1
 
 
def test_token_map_keeps_ids_stable_across_frames():
    tm = TokenMap()
    frame1 = [tm("tok-a"), tm("tok-b")]
    frame2 = [tm("tok-b"), tm("tok-c"), tm("tok-a")]
    assert frame1 == [1, 2]
    assert frame2 == [2, 3, 1]
 
 
def test_same_token_gives_same_id_after_the_object_moves():
    tm = TokenMap()
    ids = []
    for shift in (0, 2):                 # object moves 0.8 m between frames
        sem = empty_scene()
        sem[2 + shift:4 + shift, 2:4, 1] = CAR
        cx = 1.2 + 0.4 * shift
        b = box(center=(cx, 1.2, 0.6), wlh=(0.8, 0.8, 0.4), inst_id=tm("same-car"))
        inst, _ = run(sem, [b])
        ids.append(set(np.unique(inst[inst > 0]).tolist()))
    assert ids == [{1}, {1}]
 
 
def test_box_fill_statistic():
    sem = empty_scene()
    sem[2:4, 2:4, 1] = CAR              # 4 voxels = 0.256 m^3
    b = box(center=(1.2, 1.2, 0.6), wlh=(0.8, 0.8, 0.8))  # 0.512 m^3
    _, st = run(sem, [b])
    assert st["mean_box_fill"] == pytest.approx(0.5)
 
 
# --------------------------------------------------------------------------
# Integration: devkit boxes -> ego frame, and the full main() loop on a fake
# two-keyframe scene. Skipped when nuscenes-devkit is not installed.
# --------------------------------------------------------------------------
def _fake_nusc(ego_poses, anns_per_sample, scene_name="scene-0001"):
    from nuscenes.utils.data_classes import Box
    from pyquaternion import Quaternion
 
    tables = {"sample": {}, "sample_data": {}, "ego_pose": {}, "sample_annotation": {}}
    tokens = [f"s{i}" for i in range(len(ego_poses))]
    for i, ((t, yaw), anns) in enumerate(zip(ego_poses, anns_per_sample)):
        tok = tokens[i]
        tables["ego_pose"][f"ep{i}"] = {
            "translation": list(t), "rotation": list(Quaternion(axis=[0, 0, 1], angle=yaw).elements)}
        tables["sample_data"][f"sd{i}"] = {"ego_pose_token": f"ep{i}"}
        ann_tokens = []
        for j, a in enumerate(anns):
            at = f"a{i}_{j}"
            tables["sample_annotation"][at] = {
                "token": at, "instance_token": a["instance"], "category_name": a["category"],
                "translation": list(a["translation"]), "size": list(a["wlh"]),
                "rotation": list(Quaternion(axis=[0, 0, 1], angle=a["yaw"]).elements)}
            ann_tokens.append(at)
        tables["sample"][tok] = {"token": tok, "data": {"LIDAR_TOP": f"sd{i}"}, "anns": ann_tokens,
                                 "next": tokens[i + 1] if i + 1 < len(tokens) else ""}
 
    class FakeNuScenes:
        def __init__(self, *a, **k):
            self.scene = [{"name": scene_name, "first_sample_token": tokens[0]}]
 
        def get(self, table, token):
            return tables[table][token]
 
        def get_box(self, ann_token):
            r = tables["sample_annotation"][ann_token]
            return Box(r["translation"], r["size"], Quaternion(r["rotation"]), name=r["category_name"])
 
    return FakeNuScenes, tokens
 
 
def _to_global(ego_t, ego_yaw, local_xyz, local_yaw):
    R = yaw_matrix(ego_yaw)
    return np.asarray(ego_t) + R @ np.asarray(local_xyz), ego_yaw + local_yaw
 
 
def test_boxes_for_sample_moves_global_boxes_into_ego_frame():
    pytest.importorskip("nuscenes")
    from gen_panoptic_occ3d import boxes_for_sample
 
    ego_t, ego_yaw = (100.0, 50.0, 0.0), np.deg2rad(30)
    g_xyz, g_yaw = _to_global(ego_t, ego_yaw, (5.0, 2.0, 0.8), np.deg2rad(10))
    Fake, tokens = _fake_nusc([(ego_t, ego_yaw)], [[
        {"instance": "car-1", "category": "vehicle.car", "translation": g_xyz, "wlh": (2.0, 4.0, 1.6), "yaw": g_yaw},
        {"instance": "dog-1", "category": "animal", "translation": g_xyz, "wlh": (0.5, 1.0, 0.6), "yaw": 0.0},
    ]])
    nusc = Fake()
    boxes = boxes_for_sample(nusc, nusc.get("sample", tokens[0]), TokenMap())
    assert len(boxes) == 1                      # the animal box is skipped
    np.testing.assert_allclose(boxes[0].center, [5.0, 2.0, 0.8], atol=1e-6)
    np.testing.assert_allclose(boxes[0].rotation, yaw_matrix(np.deg2rad(10)), atol=1e-6)
    assert boxes[0].cls == CAR and boxes[0].inst_id == 1
 
 
def test_main_writes_time_consistent_ids(tmp_path, monkeypatch):
    nuscenes = pytest.importorskip("nuscenes")
    import json
    import gen_panoptic_occ3d as gen
 
    # One car drives 2 m forward in the ego frame between two keyframes.
    poses = [((10.0, 0.0, 0.0), 0.0), ((11.0, 0.0, 0.0), 0.0)]
    car_local = [(5.0, 0.0, 0.6), (6.0, 0.0, 0.6)]   # ego frame of each keyframe
    anns = []
    for (t, yaw), c in zip(poses, car_local):
        g_xyz, g_yaw = _to_global(t, yaw, c, 0.0)
        anns.append([{"instance": "car-A", "category": "vehicle.car", "translation": g_xyz,
                      "wlh": (2.0, 4.0, 1.6), "yaw": g_yaw}])
    Fake, tokens = _fake_nusc(poses, anns)
    monkeypatch.setattr(nuscenes, "NuScenes", Fake)
 
    centers = gen.voxel_centers()
    for tok, c in zip(tokens, car_local):
        sem = np.full(gen.GRID, FREE, dtype=np.uint8)
        b = Box3D(np.asarray(c), np.asarray((2.0, 4.0, 1.6)), np.eye(3), CAR, 1)
        m = gen.inside_box(centers.reshape(-1, 3), b).reshape(gen.GRID)
        sem[m] = CAR
        d = tmp_path / "gts" / "scene-0001" / tok
        d.mkdir(parents=True)
        np.savez_compressed(d / "labels.npz", semantics=sem,
                            mask_lidar=np.ones(gen.GRID, np.uint8), mask_camera=np.ones(gen.GRID, np.uint8))
 
    out = tmp_path / "out"
    gen.main(["--nusc-root", str(tmp_path), "--occ-root", str(tmp_path / "gts"), "--out", str(out)])
    ids = []
    for tok in tokens:
        lab = np.load(out / "scene-0001" / tok / "labels.npz")
        car = lab["semantics"] == CAR
        assert car.any() and np.all(lab["instances"][car] > 0)
        ids.append(set(np.unique(lab["instances"][car]).tolist()))
    assert ids[0] == ids[1] == {1}
    assert json.loads((out / "scene-0001" / "id_map.json").read_text()) == {"car-A": 1}
    assert len((out / "stats.jsonl").read_text().strip().splitlines()) == 2
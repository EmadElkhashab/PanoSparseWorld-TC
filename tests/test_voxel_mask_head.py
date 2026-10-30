"""CPU tests for the head on the refined voxels (models/panoptic/voxel_mask_head.py). Run from the repo root:
pytest -q tests/test_voxel_mask_head.py
"""
import numpy as np
import torch
import torch.nn.functional as F

from models.panoptic.voxel_mask_head import VoxelMaskHead
from test_panoptic_head import FREE, GRID, PC_RANGE, labels, scene, trunk_outputs

T = 2


def small_head():
    return VoxelMaskHead(bev_dims=16, num_queries=8, num_classes=10, embed_dims=32, num_layers=2, num_heads=4,
                         ffn_dims=64, pc_range=PC_RANGE, num_points=64, max_target_dist=0.6)


def refined_from_labels():
    """What the refiner would give if it were perfect: the true occupancy and classes of each frame."""
    sem, _ = labels(T)
    occupied = sem != FREE
    cls = F.one_hot(torch.where(occupied, sem, torch.zeros_like(sem)).long(), 17).permute(0, 4, 1, 2, 3).float()
    g = torch.Generator().manual_seed(0)
    return dict(bev=torch.randn(T, 16, *GRID[:2], generator=g), occ=occupied.float(), cls=cls, occupied=occupied)


def test_mask_points_are_the_refined_voxels():
    head = small_head()
    head._refined = refined_from_labels()
    outs = trunk_outputs(T)
    feats, pts_n, sem_p, pts_m = head._inputs(outs, T)
    points, embed = head._frame_points(feats, pts_n, sem_p, pts_m, 0, 1)
    sem, _ = scene(1)
    assert len(points) == int((sem != FREE).sum())
    assert torch.allclose(points.min(0).values, torch.tensor([0.2, 0.2, 0.2]))      # voxel centres, in metres
    assert embed(torch.arange(3)).shape == (3, 32)


def test_overfits_a_tiny_scene_with_one_id_per_object_over_time():
    torch.manual_seed(0)
    head = small_head()
    outs = trunk_outputs(T)
    outs['refined'] = refined_from_labels()
    sem, inst = labels(T)
    opt = torch.optim.Adam(head.parameters(), lr=2e-3)
    first = None
    for _ in range(300):
        loss = sum(head.loss(outs, sem, inst, steps=[0, 2]).values())
        first = float(loss) if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < 0.25 * first
    head.eval()
    results = []
    for t in range(T):
        s, _ = scene(t)
        occ = (s != FREE).nonzero().numpy()
        results.append(dict(occ_loc=occ, sem_pred=s.numpy()[tuple(occ.T)].astype(np.int64)))
    with torch.no_grad():
        results = head.predict(outs, results, steps=[0, 2])
    car_ids, ped_ids = set(), set()
    for t, r in enumerate(results):
        _, gt = scene(t)
        gt_at = gt.numpy()[tuple(r['occ_loc'].T)]
        car_ids |= set(r['inst_pred'][gt_at == 1].tolist())
        ped_ids |= set(r['inst_pred'][gt_at == 2].tolist())
        assert set(r['inst_pred'][gt_at == 0].tolist()) == {0}   # road keeps no ID
    assert len(car_ids) == 1 and len(ped_ids) == 1 and car_ids != ped_ids and 0 not in car_ids | ped_ids


def test_training_covers_only_the_camera_visible_voxels():
    head = small_head()
    head._refined = refined_from_labels()
    visible = torch.zeros(T, *GRID, dtype=torch.bool)
    visible[:, :4] = True                                           # half of the grid in x
    head._visible = visible
    outs = trunk_outputs(T)
    points, _ = head._frame_points(*head._inputs(outs, T), 0, 0)
    sem, _ = scene(0)
    assert len(points) == int(((sem != FREE) & visible[0]).sum()) and float(points[:, 0].max()) < 1.6

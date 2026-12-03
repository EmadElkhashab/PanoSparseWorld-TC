"""CPU tests for the tube queries on the refined forecast (models/panoptic/dense_tube_head.py, design 1). Run from the
repo root: pytest -q tests/test_dense_tube_head.py
"""
import numpy as np
import torch

from models.panoptic.dense_tube_head import DenseTubeHead
from test_panoptic_head import FREE, GRID, PC_RANGE, labels, scene, trunk_outputs
from test_voxel_mask_head import T, refined_from_labels


def small_head():
    return DenseTubeHead(bev_dims=16, token_stride=2, num_queries=8, num_classes=10, embed_dims=32, num_layers=2,
                         num_heads=4, ffn_dims=64, pc_range=PC_RANGE, num_points=64, max_target_dist=0.6)


def test_tokens_sit_at_their_columns_weighted_height_with_their_classes():
    head = small_head()
    refined = refined_from_labels()
    outs = dict(trunk_outputs(T), refined=refined)
    feats, pts_n, sem_p, pts_m = head._inputs(outs, T)
    A = (GRID[0] // 2) * (GRID[1] // 2)
    assert feats.shape == (1, T, A, 32) and pts_n.shape == (1, T, A, 1, 3) and sem_p.shape == (1, T, A, 1, 17)
    occ = refined['occ'][0]                                          # frame 0, token (0, 0): columns x, y in 0..1
    z = (torch.arange(GRID[2]) + 0.5) / GRID[2]
    want = float((occ[:2, :2] * z).sum() / occ[:2, :2].sum())
    assert abs(float(pts_n[0, 0, 0, 0, 2]) - want) < 1e-6
    assert torch.allclose(pts_m[0, 0, 0, 0, :2], torch.tensor([0.4, 0.4]))         # the centre of 2 x 2 columns
    cls = refined['cls'][0][:, :2, :2] * occ[:2, :2]
    assert torch.allclose(sem_p[0, 0, 0, 0], cls.sum((1, 2, 3)) / occ[:2, :2].sum(), atol=1e-6)


def test_gradients_reach_the_refiners_features():
    head = small_head()
    refined = refined_from_labels()
    refined['bev'].requires_grad_(True)
    outs = dict(trunk_outputs(T), refined=refined)
    sem, inst = labels(T)
    sum(head.loss(outs, sem, inst, steps=[0, 2]).values()).backward()
    assert refined['bev'].grad is not None and float(refined['bev'].grad.abs().sum()) > 0


def test_overfits_a_tiny_scene_with_one_id_per_object_over_time():
    torch.manual_seed(0)
    head = small_head()
    outs = dict(trunk_outputs(T), refined=refined_from_labels())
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

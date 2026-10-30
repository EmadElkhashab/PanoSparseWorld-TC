"""CPU tests for the object-anchor head (WP5b). Run from the repo root: pytest -q tests/test_object_anchors.py"""
import numpy as np
import torch

from models.panoptic.object_anchor_head import ObjectAnchorHead
from test_panoptic_head import FREE, PC_RANGE, labels, scene, trunk_outputs

K, LAYERS, POINTS = 6, 2, [4, 8]


def object_outputs(T=2, C=32, seed=1):
    """Scene outputs plus per-layer object-anchor features and points. Anchor 0 sits on the
    car (which moves one voxel per frame), anchor 1 on the pedestrian, the rest elsewhere."""
    g = torch.Generator().manual_seed(seed)
    outs = trunk_outputs(T=T, C=C)
    lo, size = torch.tensor(PC_RANGE[:3]), torch.tensor(PC_RANGE[3:]) - torch.tensor(PC_RANGE[:3])
    feats, pts = [], []
    for P in POINTS:
        p = torch.rand(T, K, P, 3, generator=g)
        for t in range(T):
            p[t, 0] = (torch.tensor([0.8 + 0.4 * t, 0.8, 0.4]) - lo) / size + 0.02 * torch.randn(P, 3, generator=g)
            p[t, 1] = (torch.tensor([2.2, 2.4, 0.2]) - lo) / size + 0.02 * torch.randn(P, 3, generator=g)
        pts.append(p.clamp(0, 1))
        feats.append(torch.randn(T, K, C, generator=g))
    outs.update(obj_query_feats=feats, obj_refine_pts=pts)
    return outs


def head():
    return ObjectAnchorHead(num_queries=K, num_classes=10, embed_dims=32, num_heads=4, ffn_dims=64,
                            pc_range=PC_RANGE, num_points=64, max_target_dist=0.6)


def test_own_decoder_is_removed_and_one_stage_per_trunk_layer():
    h = head()
    assert not hasattr(h, 'layers') and not hasattr(h, 'query_feat')
    sem, inst = labels()
    losses = h.loss(object_outputs(), sem, inst, steps=[0, 2])
    assert len(losses) == 4 * LAYERS                      # cls, mask, dice, centre per trunk layer
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    assert h.geometry_embed[0].weight.grad.abs().sum() > 0 and h.point_embed[0].weight.grad.abs().sum() > 0


def test_learns_the_toy_scene_and_keeps_ids_over_time():
    torch.manual_seed(0)
    h = head()
    outs = object_outputs()
    sem, inst = labels()
    opt = torch.optim.Adam(h.parameters(), lr=2e-3)
    first = None
    for _ in range(300):
        loss = sum(h.loss(outs, sem, inst, steps=[0, 2]).values())
        first = float(loss) if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < 0.25 * first

    h.eval()
    results = []
    for t in range(2):
        s, _ = scene(t)
        occ = (s != FREE).nonzero().numpy()
        results.append(dict(occ_loc=occ, sem_pred=s.numpy()[tuple(occ.T)].astype(np.int64)))
    results = h.predict(outs, results, steps=[0, 2])
    car_ids, ped_ids = set(), set()
    for t, r in enumerate(results):
        _, gt = scene(t)
        gt_at = gt.numpy()[tuple(r['occ_loc'].T)]
        car_ids |= set(r['inst_pred'][gt_at == 1].tolist())
        ped_ids |= set(r['inst_pred'][gt_at == 2].tolist())
    assert len(car_ids) == 1 and len(ped_ids) == 1 and car_ids != ped_ids and 0 not in car_ids | ped_ids


def test_scene_source_reads_the_scene_anchors():
    h = ObjectAnchorHead(source='scene', num_queries=12, num_classes=10, embed_dims=32, num_heads=4,
                         ffn_dims=64, pc_range=PC_RANGE, num_points=64, max_target_dist=0.6)
    sem, inst = labels()
    outs = trunk_outputs()                               # 12 scene anchors, one trunk layer
    outs['query_feat'].requires_grad_(True)
    outs['all_query_feats'] = [outs['query_feat']]
    losses = h.loss(outs, sem, inst, steps=[0, 2])
    assert len(losses) == 4
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    assert outs['query_feat'].grad.abs().sum() > 0


def test_detached_anchor_points_get_no_gradient_from_the_centre():
    for detach in (False, True):
        h = ObjectAnchorHead(detach_anchor_points=detach, num_queries=K, num_classes=10, embed_dims=32, num_heads=4,
                             ffn_dims=64, pc_range=PC_RANGE, num_points=64, max_target_dist=0.6)
        sem, inst = labels()
        outs = object_outputs()
        for x in outs['obj_refine_pts'] + outs['obj_query_feats']:
            x.requires_grad_(True)
        sum(h.loss(outs, sem, inst, steps=[0, 2]).values()).backward()
        assert outs['obj_query_feats'][-1].grad.abs().sum() > 0
        assert (outs['obj_refine_pts'][-1].grad is None) == detach

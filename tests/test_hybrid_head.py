"""CPU tests for the hybrid head (WP5c). Run from the repo root: pytest -q tests/test_hybrid_head.py"""
import numpy as np
import torch

from models.panoptic.hybrid_head import HybridAnchorTubeHead
from test_object_anchors import K, LAYERS, object_outputs
from test_panoptic_head import FREE, PC_RANGE, labels, scene


def head():
    return HybridAnchorTubeHead(num_queries=K, num_classes=10, embed_dims=32, num_heads=4, ffn_dims=64,
                                pc_range=PC_RANGE, num_points=64, max_target_dist=0.6)


def test_queries_come_from_the_object_anchors_and_every_stage_is_supervised():
    h = head()
    assert not hasattr(h, 'query_feat') and not hasattr(h, 'ref_logits') and len(h.layers) == 2
    sem, inst = labels()
    outs = object_outputs()
    for x in outs['obj_query_feats'] + outs['obj_refine_pts']:
        x.requires_grad_(True)
    losses = h.loss(outs, sem, inst, steps=[0, 2])
    assert len(losses) == 4 * (LAYERS + 1 + 2)            # trunk layers, decoder start, 2 decoder layers
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    assert h.query_in[0].weight.grad.abs().sum() > 0 and h.anchor_in[0].weight.grad.abs().sum() > 0
    assert outs['obj_query_feats'][-1].grad.abs().sum() > 0 and outs['obj_refine_pts'][-1].grad.abs().sum() > 0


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

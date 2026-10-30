"""CPU tests for the per-frame query head (A1 / B4). Run from the repo root: pytest -q tests/test_perframe_head.py"""
import numpy as np
import torch

from models.panoptic.perframe_head import PerFrameQueryHead, frame_outputs
from test_panoptic_head import FREE, PC_RANGE, labels, scene, trunk_outputs


def head():
    return PerFrameQueryHead(num_queries=8, num_classes=10, embed_dims=32, num_layers=2, num_heads=4,
                             ffn_dims=64, pc_range=PC_RANGE, num_points=64, max_target_dist=0.6)


def test_frame_outputs_cut_the_frame_major_batch():
    outs = trunk_outputs(T=2)
    for t in range(2):
        f = frame_outputs(outs, t, 2)
        assert torch.equal(f['query_feat'], outs['query_feat'][t:t + 1])
        assert torch.equal(f['all_refine_pts'][-1], outs['all_refine_pts'][-1][t:t + 1])


def test_losses_average_the_frames_and_count_one_ramp_step():
    h = head()
    h.loss_ramp_iters = 10
    sem, inst = labels()
    outs = trunk_outputs()
    outs['query_feat'].requires_grad_(True)
    losses = h.loss(outs, sem, inst, steps=[0, 2])
    assert len(losses) == 4 * 3 and int(h.num_iters) == 1   # 3 stages; one step of the ramp
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    assert outs['query_feat'].grad[0].abs().sum() > 0 and outs['query_feat'].grad[1].abs().sum() > 0


def test_learns_the_toy_scene_and_links_ids_over_time():
    torch.manual_seed(0)
    h = head()
    outs = trunk_outputs()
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
        assert r['inst_pred'].dtype == np.uint16
    assert len(car_ids) == 1 and len(ped_ids) == 1 and car_ids != ped_ids and 0 not in car_ids | ped_ids
    assert results[0]['inst_scores'] is results[1]['inst_scores'] and car_ids <= set(results[0]['inst_scores'])

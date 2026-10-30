"""CPU tests for the trunk's instance tokens. Run from the repo root: pytest -q tests/test_instance_tokens.py"""
import numpy as np
import torch

from models.panoptic.instance_tokens import InstanceTokens, batch_to_frames, frames_to_batch
from test_panoptic_head import FREE, PC_RANGE, labels, scene, trunk_outputs

STEPS = [0, 2]


def tokens_head():
    return InstanceTokens(num_trunk_layers=2, num_queries=8, num_classes=10, embed_dims=32, num_heads=4,
                          ffn_dims=64, pc_range=PC_RANGE, num_points=64, max_target_dist=0.6)


def run_trunk_steps(h, outs):
    """What the trunk's decoder does with the tokens, here over two layers with fixed trunk outputs."""
    T = len(STEPS)
    plan = torch.eye(4).flatten()[None, None].repeat(T, 1, 1)
    tokens = h.init_tokens(torch.zeros(T, 1, 32), plan)
    updates = []
    for i in range(2):
        tokens, update = h.step(i, tokens, outs['query_feat'], outs['all_refine_pts'][-1], outs['all_cls_scores'][-1], T)
        updates.append(update)
    return updates


def test_frame_major_layouts_round_trip():
    x = torch.randn(2 * 3, 5, 4)                       # T=2 frames, B=3, K=5
    g = frames_to_batch(x, 2)
    assert g.shape == (3, 10, 4) and torch.equal(g[1, :5], x[1]) and torch.equal(g[1, 5:], x[4])
    assert torch.equal(batch_to_frames(g, 2), x)


def test_steps_start_silent_and_train_through_the_anchors():
    h = tokens_head()
    sem, inst = labels()
    outs = trunk_outputs()
    outs['query_feat'].requires_grad_(True)
    updates = run_trunk_steps(h, outs)
    assert all(float(u.abs().max()) == 0.0 for u in updates)     # gates at zero: the trunk as released
    losses = h.loss(outs, sem, inst, steps=STEPS)
    assert len(losses) == 4 * 2                                  # cls, mask, dice, centre per step
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    assert outs['query_feat'].grad.abs().sum() > 0               # through the masked cross-attention
    assert h.steps[0].cross_attn.in_proj_weight.grad.abs().sum() > 0

    h.gates.data.fill_(0.5)                                      # once open, the anchors read the tokens
    outs = trunk_outputs()
    updates = run_trunk_steps(h, outs)
    assert float(updates[0].abs().max()) > 0
    updates[0].sum().backward()
    assert h.gates.grad[0] != 0


def test_learns_the_toy_scene_and_keeps_ids_over_time():
    torch.manual_seed(0)
    h = tokens_head()
    outs = trunk_outputs()
    sem, inst = labels()
    opt = torch.optim.Adam(h.parameters(), lr=2e-3)
    first = None
    for _ in range(300):
        run_trunk_steps(h, outs)
        loss = sum(h.loss(outs, sem, inst, steps=STEPS).values())
        first = float(loss) if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < 0.25 * first

    h.eval()
    with torch.no_grad():
        run_trunk_steps(h, outs)
    results = []
    for t in range(2):
        s, _ = scene(t)
        occ = (s != FREE).nonzero().numpy()
        results.append(dict(occ_loc=occ, sem_pred=s.numpy()[tuple(occ.T)].astype(np.int64)))
    results = h.predict(outs, results, steps=STEPS)
    car_ids, ped_ids = set(), set()
    for t, r in enumerate(results):
        _, gt = scene(t)
        gt_at = gt.numpy()[tuple(r['occ_loc'].T)]
        car_ids |= set(r['inst_pred'][gt_at == 1].tolist())
        ped_ids |= set(r['inst_pred'][gt_at == 2].tolist())
    assert len(car_ids) == 1 and len(ped_ids) == 1 and car_ids != ped_ids and 0 not in car_ids | ped_ids

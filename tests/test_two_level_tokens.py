"""CPU tests for the instance tokens with masks in two levels. Run from the repo root:
pytest -q tests/test_two_level_tokens.py"""
import numpy as np
import torch

from models.panoptic.two_level_tokens import TwoLevelTokens, anchor_counts, masked_bce_dice
from test_instance_tokens import STEPS, run_trunk_steps
from test_panoptic_head import FREE, PC_RANGE, labels, scene, trunk_outputs

NAMES = ('cls', 'amask', 'adice', 'mask', 'dice', 'centre')


def two_level_head(**kw):
    cfg = dict(num_trunk_layers=2, num_queries=8, num_classes=10, embed_dims=32, num_heads=4, ffn_dims=64,
               pc_range=PC_RANGE, num_points=64, max_target_dist=0.6, top_anchors=4)
    cfg.update(kw)
    return TwoLevelTokens(**cfg)


def test_anchor_counts_and_masked_losses():
    ids = torch.tensor([3, 3, 0, 5, 5, 5, 0, 0, 3])             # 3 anchors of 3 points
    assert anchor_counts(ids, torch.tensor([3, 5]), 3).tolist() == [[2, 0, 1], [0, 3, 0]]
    logits = torch.tensor([[9.0, -9.0, 9.0]])
    bce, dice = masked_bce_dice(logits, torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[1.0, 1.0, 0.0]]))
    assert float(bce) < 1e-3 and float(dice) < 1e-3              # the wrong third point has no weight


def test_local_point_cost_equals_the_per_object_losses():
    torch.manual_seed(0)
    h = two_level_head()
    K, T, A, P, C, G = 8, 2, 12, 4, 32, 3
    gt_ids = torch.tensor([4, 7, 9])
    ids = torch.tensor([4, 7, 9, 0])[torch.randint(4, (T, A * P))]
    s = dict(gt_ids=gt_ids, ids=ids, valid=(torch.rand(T, A * P) > 0.2).float(), emb=torch.randn(T, A * P, C),
             xyz=torch.rand(T, A * P, 3) * 3, counts=torch.stack([anchor_counts(ids[t], gt_ids, A) for t in range(T)], 1))
    m, centre, scale = torch.randn(K, T, C), torch.rand(K, T, 3) * 3, torch.rand(K, T, 3) + 0.5
    logits = torch.stack([h._mask_logits(m[:, t], s['emb'][t], centre[:, t], scale[:, t], s['xyz'][t]) for t in range(T)], 1)
    expected = []
    for g in range(G):                                            # the definition: masked_bce_dice per object
        own = (s['counts'][g] > 0).repeat_interleave(P, dim=1)
        lg = logits[:, own]
        tgt = (ids[own] == gt_ids[g]).float()[None].expand_as(lg)
        bce, dice = masked_bce_dice(lg, tgt, s['valid'][own][None].expand_as(lg))
        expected.append(h.mask_weight * bce + h.dice_weight * dice)
    assert torch.allclose(h._local_point_cost(m, centre, scale, s), torch.stack(expected, 1), atol=1e-4)


def test_points_join_a_token_only_through_its_top_anchors():
    h = two_level_head(top_anchors=2)
    anchor = torch.tensor([[[[5.0, 4.0, 3.0, -5.0]]]])             # [B=1, K=1, T=1, A=4]: 3 pass, the top 2 count
    probs = torch.ones(1, 4 * 3)                                  # P = 3 points per anchor
    gated = h._gate_probs(probs, dict(anchor=anchor), torch.tensor([0]), 0)
    assert gated.view(4, 3).sum(1).tolist() == [3.0, 3.0, 0.0, 0.0]
    h.test_cfg.update(anchor_gate_top=4, anchor_gate_thr=0.0)    # every anchor, whatever its score
    assert h._gate_probs(probs, dict(anchor=anchor), torch.tensor([0]), 0).sum() == 12
    h.test_cfg.update(anchor_gate=False)
    assert h._gate_probs(probs, dict(anchor=anchor), torch.tensor([0]), 0) is probs


def test_anchor_masks_are_finite_with_one_point_per_anchor():
    h = two_level_head()                                          # the trunk's first layer: 1 point per anchor
    run_trunk_steps(h, trunk_outputs(P=1))
    assert all(torch.isfinite(p['anchor']).all() for p in h._preds)


def test_steps_start_silent_and_every_loss_trains():
    h = two_level_head()
    sem, inst = labels()
    outs = trunk_outputs()
    outs['query_feat'].requires_grad_(True)
    updates = run_trunk_steps(h, outs)
    assert all(float(u.abs().max()) == 0.0 for u in updates)       # gates at zero: the trunk as released
    assert h._preds[-1]['anchor'].shape == (1, 8, 2, 12)
    losses = h.loss(outs, sem, inst, steps=STEPS)
    assert set(losses) == {f'{p}loss_inst_{n}' for p in ('', 'd0.') for n in NAMES}
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    assert outs['query_feat'].grad.abs().sum() > 0
    for module in (h.anchor_embed, h.anchor_mask_embed, h.point_embed, h.mask_embed):
        assert module[0].weight.grad.abs().sum() > 0


def test_learns_the_toy_scene_and_keeps_ids_over_time():
    torch.manual_seed(0)
    h = two_level_head()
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

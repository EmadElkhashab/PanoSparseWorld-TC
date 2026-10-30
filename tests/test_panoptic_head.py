"""CPU tests for the tube-query instance branch (models/panoptic). Run from the repo root:
pytest -q tests/test_panoptic_head.py
"""
import numpy as np
import pytest
import torch

from models.panoptic.matcher import hungarian_match
from models.panoptic.targets import point_targets
from models.panoptic.tube_head import TubeQueryHead

CAR, PED, ROAD, FREE = 4, 7, 11, 17
PC_RANGE = (0.0, 0.0, 0.0, 3.2, 3.2, 0.8)     # 8 x 8 x 2 voxels of 0.4 m
GRID = (8, 8, 2)


def scene(t):
    """Road, a car (ID 1) that moves one voxel in x per frame, a pedestrian (ID 2)."""
    sem = torch.full(GRID, FREE, dtype=torch.uint8)
    inst = torch.zeros(GRID, dtype=torch.int32)
    sem[:, :, 0] = ROAD
    sem[1 + t:3 + t, 1:3, :], inst[1 + t:3 + t, 1:3, :] = CAR, 1
    sem[5, 5:7, 0], inst[5, 5:7, 0] = PED, 2
    return sem, inst


def trunk_outputs(T=2, A=12, P=4, C=32, S=17, seed=0):
    """Fake SparseWorldHead outputs whose points sit on the occupied voxels of scene(t)."""
    g = torch.Generator().manual_seed(seed)
    pts, logits = torch.zeros(T, A, P, 3), torch.full((T, A, P, S), -6.0)
    lo, size = torch.tensor(PC_RANGE[:3]), torch.tensor(PC_RANGE[3:]) - torch.tensor(PC_RANGE[:3])
    for t in range(T):
        sem, _ = scene(t)
        occ = (sem != FREE).nonzero()
        order = torch.cat([occ[sem[tuple(occ.T)] != ROAD], occ[sem[tuple(occ.T)] == ROAD]])  # objects first
        cells = order[torch.arange(A * P) % len(order)]
        centres = (cells.float() + 0.5) * 0.4
        pts[t] = ((centres - lo) / size).view(A, P, 3)
        logits[t].view(-1, S)[torch.arange(A * P), sem[tuple(cells.T)].long()] = 6.0
    feats = torch.randn(T, A, C, generator=g)
    return dict(query_feat=feats, all_refine_pts=[pts], all_cls_scores=[logits])


def small_head(**kw):
    cfg = dict(num_queries=8, num_classes=10, embed_dims=32, num_layers=2, num_heads=4, ffn_dims=64,
               pc_range=PC_RANGE, num_points=64, max_target_dist=0.6)
    cfg.update(kw)
    return TubeQueryHead(**cfg)


def labels(T=2):
    sems, insts = zip(*[scene(t) for t in range(T)])
    return torch.stack(sems), torch.stack(insts)


def test_point_targets_take_the_nearest_voxel_and_ignore_far_points():
    sem, inst = scene(0)
    points = torch.tensor([[0.6, 0.6, 0.2],     # inside the car
                           [2.2, 2.2, 0.2],     # inside the pedestrian
                           [0.2, 3.0, 0.2],     # on the road
                           [0.2, 3.0, 5.0]])    # far above everything
    ids, valid, id_class, id_centre = point_targets(points, sem, inst, torch.tensor(PC_RANGE), max_dist=0.6)
    assert ids.tolist()[:3] == [1, 2, 0] and valid.tolist() == [True, True, True, False]
    assert id_class == {1: CAR, 2: PED}
    assert torch.allclose(id_centre[1], torch.tensor([0.8, 0.8, 0.4]))   # centroid of the car's voxels


def test_hungarian_match_recovers_the_right_queries():
    masks = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=torch.float)
    logits = torch.full((4, 4), -8.0)
    logits[2, :2], logits[0, 2:] = 8.0, 8.0          # query 2 -> GT 0, query 0 -> GT 1
    cls = torch.zeros(4, 11)
    q, g = hungarian_match(cls, logits, torch.tensor([3, 6]), masks)
    assert dict(zip(g.tolist(), q.tolist())) == {0: 2, 1: 0}


def test_losses_are_finite_for_every_stage_and_reach_the_head():
    head = small_head()
    sem, inst = labels()
    losses = head.loss(trunk_outputs(), sem, inst, steps=[0, 2])
    assert len(losses) == 4 * (2 + 1)                 # cls, mask, dice, centre for 2 layers + initial queries
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    assert head.query_feat.weight.grad.abs().sum() > 0 and head.point_embed[0].weight.grad.abs().sum() > 0


class EmptyMasks(torch.nn.Module):
    def forward(self, x):
        return -torch.ones_like(x)


def test_empty_attention_mask_falls_back_to_all_anchors():
    head = small_head()
    head.mask_embed = EmptyMasks()                    # every query predicts an empty mask
    q = torch.zeros(1, 8, 32)
    anchor_emb = torch.ones(1, 2, 12, 32)
    _, attn = head._predict(q, torch.zeros(2, 32), anchor_emb, torch.zeros(1, 2, 12, 3),
                            head.ref_logits[None, :, None])
    assert not attn.any()                             # all-masked rows would give NaN in softmax


def test_overfits_a_tiny_scene_and_keeps_ids_over_time():
    torch.manual_seed(0)
    head = small_head()
    outs = trunk_outputs()
    sem, inst = labels()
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
    for t in range(2):
        s, _ = scene(t)
        occ = (s != FREE).nonzero().numpy()
        results.append(dict(occ_loc=occ, sem_pred=s.numpy()[tuple(occ.T)].astype(np.int64)))
    results = head.predict(outs, results, steps=[0, 2])
    car_ids, ped_ids = set(), set()
    for t, r in enumerate(results):
        _, gt = scene(t)
        gt_at = gt.numpy()[tuple(r['occ_loc'].T)]
        car_ids |= set(r['inst_pred'][gt_at == 1].tolist())
        ped_ids |= set(r['inst_pred'][gt_at == 2].tolist())
        assert set(r['inst_pred'][gt_at == 0].tolist()) == {0}   # road keeps no ID
    assert len(car_ids) == 1 and len(ped_ids) == 1 and car_ids != ped_ids and 0 not in car_ids | ped_ids
    assert set(results[0]['inst_scores']) == car_ids | ped_ids


def test_trunk_grad_scale_scales_only_the_gradient_into_the_trunk():
    head = small_head()
    sem, inst = labels()
    grads, losses = {}, {}
    for scale in (1.0, 0.1, 0.0):
        head.trunk_grad_scale = scale
        outs = trunk_outputs()
        outs['query_feat'].requires_grad_(True)
        torch.manual_seed(0)                       # same sampled points for every scale
        loss = sum(head.loss(outs, sem, inst, steps=[0, 2]).values())
        loss.backward()
        losses[scale] = float(loss)
        grads[scale] = outs['query_feat'].grad
    assert losses[1.0] == losses[0.1] == losses[0.0]
    assert torch.allclose(grads[0.1], 0.1 * grads[1.0], atol=1e-7) and grads[1.0].abs().sum() > 0
    assert grads[0.0] is None


def test_loss_ramp_counts_from_the_first_step_of_the_run():
    head = small_head(loss_ramp_iters=4)
    head.num_iters.fill_(126594)                   # as loaded from S2's checkpoint
    sem, inst = labels()
    totals = []
    for _ in range(5):
        torch.manual_seed(0)                       # same sampled points every step
        totals.append(float(sum(head.loss(trunk_outputs(), sem, inst, steps=[0, 2]).values())))
    assert np.allclose(totals, [totals[-1] * r for r in (0.25, 0.5, 0.75, 1.0, 1.0)], rtol=1e-5)


def test_trunk_grad_inputs_choose_which_trunk_outputs_get_the_instance_gradient():
    head = small_head(trunk_grad_inputs=('feat',))
    sem, inst = labels()
    outs = trunk_outputs()
    for x in (outs['query_feat'], outs['all_refine_pts'][-1], outs['all_cls_scores'][-1]):
        x.requires_grad_(True)
    torch.manual_seed(0)
    sum(head.loss(outs, sem, inst, steps=[0, 2]).values()).backward()
    assert outs['query_feat'].grad.abs().sum() > 0
    assert outs['all_refine_pts'][-1].grad is None and outs['all_cls_scores'][-1].grad is None


def test_trajectory_mln_conditions_each_frame_on_its_ego_plan():
    torch.manual_seed(0)
    head = small_head(traj_mln=True)
    head.traj_mln.gamma.weight.data.normal_(0, 0.1)    # zero at start, so the plan only matters once trained
    outs = trunk_outputs()
    plan = torch.eye(4)[None]
    further = plan.clone()
    further[0, 0, 3] = 2.0                              # frame 1: the ego plan drives 2 m further
    preds = []
    for frame1 in (plan, further):
        outs['fut2cur'] = [plan, frame1]
        preds.append(head._decode(*head._inputs(outs, 2), steps=[0, 2])[0]['m'])  # before the shared layers
    assert torch.allclose(preds[0][:, :, 0], preds[1][:, :, 0]) and not torch.allclose(preds[0][:, :, 1], preds[1][:, :, 1])
    sem, inst = labels()
    sum(head.loss(outs, sem, inst, steps=[0, 2]).values()).backward()
    assert head.traj_mln.gamma.weight.grad.abs().sum() > 0


def test_constant_condition_ignores_the_ego_plan():
    torch.manual_seed(0)
    head = small_head(traj_mln=True, traj_condition='constant')
    head.traj_mln.gamma.weight.data.normal_(0, 0.1)
    outs = trunk_outputs()
    plan = torch.eye(4)[None]
    further = plan.clone()
    further[0, 0, 3] = 2.0
    preds = []
    for frame1 in (plan, further):
        outs['fut2cur'] = [plan, frame1]
        preds.append(head._decode(*head._inputs(outs, 2), steps=[0, 2])[-1]['m'])
    assert torch.equal(preds[0], preds[1])


def test_veto_refused_keeps_the_voxels_the_masks_refuse_out_of_the_hole_filling(monkeypatch):
    head = small_head(test_cfg=dict(merge='semantic'))
    head.eval()
    outs = trunk_outputs(T=1)
    sem, inst = scene(0)
    vox = torch.floor(outs['all_refine_pts'][0][0].flatten(0, 1) * torch.tensor(PC_RANGE[3:]) / 0.4).long()
    on_car = inst[tuple(vox.T)] == 1
    refused = int(on_car.nonzero()[-1])                          # one car voxel the mask refuses
    probs = on_car.float()[None] * 0.9 + 0.05                    # query 0 accepts the rest of the car
    probs[0, refused] = 0.05
    decode = head._decode

    def one_car(*args):                                          # query 0 a confident car, the rest no object
        preds = decode(*args)
        cls = torch.full_like(preds[-1]['cls'], -9.0)
        cls[:, :, -1] = 9.0
        cls[:, 0] = -9.0
        cls[:, 0, CAR - 1] = 9.0
        preds[-1]['cls'] = cls
        return preds
    monkeypatch.setattr(head, '_decode', one_car)
    monkeypatch.setattr(head, '_gate_probs', lambda p, pred, kept, t: probs)

    occ = (sem != FREE).nonzero().numpy()
    for veto, expected in ((False, 1), (True, 0)):
        head.test_cfg['veto_refused'] = veto
        r = head.predict(outs, [dict(occ_loc=occ, sem_pred=sem.numpy()[tuple(occ.T)].astype(np.int64))], steps=[0])[0]
        at = dict(zip(map(tuple, r['occ_loc'].tolist()), r['inst_pred'].tolist()))
        assert {at[tuple(v)] for i, v in enumerate(vox.tolist()) if on_car[i] and i != refused} == {1}
        assert at[tuple(vox[refused].tolist())] == expected      # without the veto the hole filling gives it the ID

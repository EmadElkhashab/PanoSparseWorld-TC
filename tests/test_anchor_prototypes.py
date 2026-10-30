"""Tests of single-class anchors (compose_anchor_scores, SparseWorldHead.class_chamfer) and the anchor
prototypes. Run from the repo root: pytest -q tests/test_anchor_prototypes.py (class_chamfer needs CUDA)."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from models.panoptic.anchor_prototypes import AnchorPrototypes
from models.sparse_world_transformer import compose_anchor_scores
from test_instance_tokens import STEPS, run_trunk_steps
from test_panoptic_head import CAR, FREE, PC_RANGE, PED, ROAD, labels, scene

NAMES = ('cls', 'assign', 'dice', 'centre')


def pure_trunk_outputs(T=2, A=12, P=4, C=32, S=17, seed=0):
    """Trunk outputs whose anchors are single objects: anchors 0-1 on the car, 2 on the pedestrian,
    the rest on the road, each anchor's points scored for its voxels' class."""
    g = torch.Generator().manual_seed(seed)
    pts, logits = torch.zeros(T, A, P, 3), torch.full((T, A, P, S), -6.0)
    lo, size = torch.tensor(PC_RANGE[:3]), torch.tensor(PC_RANGE[3:]) - torch.tensor(PC_RANGE[:3])
    for t in range(T):
        sem, _ = scene(t)
        car, ped = (sem == CAR).nonzero(), (sem == PED).nonzero()
        road = ((sem == ROAD) & (torch.arange(8)[:, None, None] > 3 + t)).nonzero()   # road away from the car
        cells = torch.cat([car, ped.repeat(2, 1), road[torch.arange((A - 3) * P) % len(road)]])
        pts[t] = (((cells.float() + 0.5) * 0.4 - lo) / size).view(A, P, 3)
        logits[t].view(-1, S)[torch.arange(A * P), sem[tuple(cells.T)].long()] = 6.0
    return dict(query_feat=torch.randn(T, A, C, generator=g), all_refine_pts=[pts], all_cls_scores=[logits])


def prototypes(**kw):
    cfg = dict(num_trunk_layers=2, num_queries=8, num_classes=10, embed_dims=32, num_heads=4, ffn_dims=64,
               pc_range=PC_RANGE, num_points=64, max_target_dist=0.6,
               test_cfg=dict(score_thr=0.5, overlap_thr=0.5, merge='semantic'))
    cfg.update(kw)
    return AnchorPrototypes(**cfg)


def test_anchor_scores_share_one_class_and_keep_a_gradient():
    out = torch.randn(2, 3, 17 + 4)
    out[0, 0, 5] = 30.0                                                    # anchor (0, 0) is sure of class 5
    out.requires_grad_(True)
    logits = compose_anchor_scores(out, 17, 4)
    assert logits.shape == (2, 3, 4, 17)
    expected = torch.sigmoid(out[..., 17:])[..., None] * torch.softmax(out[..., :17], -1)[..., None, :]
    assert torch.allclose(torch.sigmoid(logits), expected, atol=1e-5)
    assert (logits.argmax(-1) == out[..., :17].argmax(-1)[..., None]).all()   # one class for all its points
    F.binary_cross_entropy_with_logits(logits[0, 0, :, 3], torch.ones(4)).backward()
    assert out.grad[0, 0, 3] < 0                                           # a ruled-out class can still win


@pytest.mark.skipif(not torch.cuda.is_available(), reason='mmcv knn runs on CUDA')
def test_class_chamfer_pairs_points_with_voxels_of_their_class():
    from mmdet.models.builder import build_loss
    from models.sparse_world_head import SparseWorldHead
    head = SimpleNamespace(loss_pts=build_loss(dict(type='SmoothL1Loss', beta=0.2, loss_weight=1.0)))
    gt = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]).cuda()
    gt_labels = torch.tensor([1, 2]).cuda()
    pts = torch.tensor([[0.1, 0.0, 0.0], [5.0, 5.0, 0.0]]).cuda().requires_grad_(True)
    scores = torch.full((2, 17), -9.0).cuda()
    scores[0, 2] = scores[1, 3] = 9.0      # a class-2 point next to the class-1 voxel; class 3 has no voxel
    loss = SparseWorldHead.class_chamfer(head, pts, scores, gt, gt_labels)
    loss.backward()
    assert pts.grad[0, 0] < 0               # pulled towards x = 1, the voxel of its own class
    assert (pts.grad[1] == 0).all()         # no voxel of its class: no pull
    # the point to its voxel (0.9 m) and the voxel to the point (0.9 m); the class-1 voxel has no class-1 point
    assert abs(float(loss) - 2 * (0.9 - 0.1)) < 1e-4


def test_steps_give_every_anchor_an_owner_and_every_loss_trains():
    h = prototypes()
    sem, inst = labels()
    outs = pure_trunk_outputs()
    outs['query_feat'].requires_grad_(True)
    outs['all_refine_pts'][0].requires_grad_(True)
    run_trunk_steps(h, outs)
    assert h._preds[-1]['sim'].shape == (1, 8, 2, 12) and h._preds[-1]['none'].shape == (1, 2, 12)
    assert h._attn.shape == (2 * 4, 8, 12)
    losses = h.loss(outs, sem, inst, steps=STEPS)
    assert set(losses) == {f'{p}loss_inst_{n}' for p in ('', 'd0.') for n in NAMES} | {'loss_inst_pull'}
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    assert outs['query_feat'].grad.abs().sum() > 0
    assert outs['all_refine_pts'][0].grad.abs().sum() > 0                  # the pull moves the anchors' points
    for module in (h.anchor_embed, h.proto_embed, h.none_logit):
        assert module[0].weight.grad.abs().sum() > 0


def test_learns_the_toy_scene_and_keeps_ids_over_time():
    torch.manual_seed(0)
    h = prototypes()
    outs = pure_trunk_outputs()
    sem, inst = labels()
    opt = torch.optim.Adam(h.parameters(), lr=2e-3)
    first = None
    for _ in range(300):
        run_trunk_steps(h, outs)
        loss = sum(v for k, v in h.loss(outs, sem, inst, steps=STEPS).items() if k != 'loss_inst_pull')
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
    assert set(results[0]['inst_scores']) == car_ids | ped_ids


# ---------------------------------------------------------------- 23 Oct: against bloat, and the warm start
def test_anchor_class_losses_target_correct_voxels_of_the_anchor_class():
    from models.sparse_world_head import SparseWorldHead
    head = SimpleNamespace(anchor_losses=dict(occ_weight=1.0, cls_weight=1.0, occ_dist=0.6))
    out = torch.zeros(2, 1, 17 + 3)
    out[0, 0, CAR], out[1, 0, ROAD] = 5.0, 5.0             # anchor 0 is a car anchor, anchor 1 a road anchor
    logits = compose_anchor_scores(out, 17, 3).view(6, 17)
    labels = torch.tensor([CAR, CAR, ROAD, ROAD, ROAD, ROAD])   # each point's nearest voxel
    pts = torch.zeros(6, 3)
    paired = torch.zeros(6, 3)
    paired[5, 0] = 2.0                                       # the last point is 2 m from any voxel
    l_occ, l_cls = SparseWorldHead.anchor_class_losses(head, logits, labels, pts, paired, 3)
    occ = torch.sigmoid(logits).sum(-1).clamp(1e-6, 1 - 1e-6)
    assert torch.allclose(l_occ, F.binary_cross_entropy(occ, torch.tensor([1., 1., 0., 1., 1., 0.])), atol=1e-6)
    pi = (torch.sigmoid(logits) / occ[:, None]).view(2, 3, 17).mean(1)
    expected = -(2 / 3 * torch.log(pi[0, CAR]) + 1 / 3 * torch.log(pi[0, ROAD]) + torch.log(pi[1, ROAD])) / 2
    assert torch.allclose(l_cls, expected, atol=1e-5)


def test_point_gate_keeps_only_the_points_the_owner_mask_accepts():
    h = prototypes(point_masks=True)
    A, P, C = 2, 3, 32
    e = torch.zeros(C)
    e[0] = 3.0
    emb = torch.stack([e, -e, e, -e, -e, e])                 # points 0, 2 and 5 look like their owner's object
    h._embed_points = lambda feats, pts_n, sem_p, app=None: emb.view(A, P, C)
    pred = dict(m=e.view(1, 1, 1, C).expand(1, 8, 1, C).clone(), centre_m=torch.zeros(1, 8, 1, 3),
                scale=torch.full((1, 8, 1, 3), 1e3))
    owner = torch.tensor([3, 5])
    query = torch.tensor([0, 0, 0, 1, 1, 1])
    gated = h._point_gate(pred, 0, owner, query, torch.zeros(1, 1, A, C), torch.zeros(1, 1, A, P, 3),
                          torch.zeros(1, 1, A, P, 17), torch.zeros(1, 1, A, P, 3), 0.5)
    assert gated.tolist() == [0, -1, 0, -1, -1, 1]


def test_point_masks_train_and_keep_one_id_per_object():
    torch.manual_seed(0)
    h = prototypes(point_masks=True)
    outs = pure_trunk_outputs()
    sem, inst = labels()
    run_trunk_steps(h, outs)
    losses = h.loss(outs, sem, inst, steps=STEPS)
    assert {'loss_inst_pmask', 'loss_inst_pdice', 'd0.loss_inst_pmask'} <= set(losses)
    sum(losses.values()).backward()
    assert h.point_embed[0].weight.grad.abs().sum() > 0 and h.mask_embed[0].weight.grad.abs().sum() > 0
    opt = torch.optim.Adam(h.parameters(), lr=2e-3)
    for _ in range(300):
        run_trunk_steps(h, outs)
        loss = sum(v for k, v in h.loss(outs, sem, inst, steps=STEPS).items() if k != 'loss_inst_pull')
        opt.zero_grad()
        loss.backward()
        opt.step()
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


def test_converted_class_head_starts_as_the_released_scores_averaged():
    import sys
    sys.path.insert(0, 'tools/panoptic')
    from convert_anchor_class import convert_layer
    torch.manual_seed(0)
    P, C, D = 4, 17, 8
    w, b, x = torch.randn(P * C, D), torch.randn(P * C), torch.randn(D)
    w2, b2 = convert_layer(w, b, P, C, occ_init=0.8)
    released = (w @ x + b).view(P, C)                       # the released per-point logits
    scores = torch.sigmoid(compose_anchor_scores((w2 @ x + b2)[None, None], C, P))[0, 0]   # [P, C]
    assert torch.allclose(scores.sum(-1), torch.full((P,), 0.8), atol=1e-5)               # occupancy 0.8
    assert torch.allclose(scores[0] / 0.8, torch.softmax(released.mean(0), -1), atol=1e-5)  # the averaged class


def test_vetoed_voxels_stay_out_of_the_hole_filling():
    from test_panoptic_head import small_head
    h = small_head(test_cfg=dict(merge='semantic', fill_holes=True))
    occ = np.array([[1, 1, 0], [2, 1, 0]])                       # two neighbouring car voxels
    pts = torch.tensor([[0.6, 0.6, 0.2], [1.0, 0.6, 0.2]])        # one point in each
    for veto, expected in ((None, [4, 4]), (torch.tensor([False, True]), [4, 0])):
        r = dict(occ_loc=occ, sem_pred=np.array([CAR, CAR]))
        h._vote(r, pts, torch.tensor([0, -1]), torch.ones(2, dtype=torch.bool), torch.tensor([3]), [CAR + 1], veto)
        assert r['inst_pred'].tolist() == expected               # the refused voxel no longer inherits the ID


def test_point_image_features_come_from_the_cameras_that_see_the_point():
    h = prototypes(point_masks=True, point_image=True, image_in_dims=4, image_dims=2, num_views=1)
    with torch.no_grad():
        h.image_proj.weight.zero_()
        h.image_proj.bias.zero_()
        h.image_proj.weight[0, 0, 0, 0] = h.image_proj.weight[1, 1, 0, 0] = 1.0   # keep channels 0 and 1
    feat = torch.zeros(1, 1, 4, 2, 2)                                              # [B, T_hist*N, C, H, W]
    feat[0, 0, 0] = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    feat[0, 0, 1] = 10.0
    cam = torch.tensor([[1.0, 1.0, 0.0, 0.0],      # u = y / x + 1, v = z / x + 1, depth = x; a 2 x 2 image
                        [1.0, 0.0, 1.0, 0.0],
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0]])
    lo, size = torch.tensor(PC_RANGE[:3]), torch.tensor(PC_RANGE[3:]) - torch.tensor(PC_RANGE[:3])
    pts = torch.tensor([[10.0, 0.0, 0.0], [-10.0, 0.0, 0.0]])                     # ahead of and behind the camera
    h.sample_images(((pts - lo) / size).view(1, 1, 2, 3), [feat], cam.view(1, 1, 4, 4), [torch.eye(4)[None]],
                    [dict(img_shape=[(2, 2, 3)])])
    app = h._appearance.view(2, 2)
    assert torch.allclose(app[0], torch.tensor([2.5, 10.0]))                     # the image centre: all four pixels
    assert (app[1] == 0).all()                                                    # no camera sees it


def test_far_negatives_put_the_points_far_from_every_voxel_into_the_mask_losses(monkeypatch):
    import models.panoptic.tube_head as tube_head
    from test_panoptic_head import small_head, trunk_outputs as tube_outputs
    sem, inst = labels()
    pools = []
    original = tube_head.sample_valid
    monkeypatch.setattr(tube_head, 'sample_valid', lambda valid, num, generator=None:
                        pools.append(int(valid.sum())) or original(valid, num, generator))
    for far in (False, True):
        torch.manual_seed(0)
        h = small_head(far_negatives=far)
        outs = tube_outputs()
        outs['all_refine_pts'][0][:, :2, :, 2] = 5.0                   # two anchors' points 5 m above the scene
        pools.clear()
        losses = h.loss(outs, sem, inst, steps=STEPS)
        assert torch.isfinite(sum(losses.values()))
        if far:
            assert pools[0] == 12 * 4                                  # every point of the frame
        else:
            assert pools[0] == 10 * 4                                  # only the points near a voxel

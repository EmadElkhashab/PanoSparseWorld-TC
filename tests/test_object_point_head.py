"""CPU tests for the object-point head (models/panoptic/object_point_head.py, A9). Run from the repo root:
pytest -q tests/test_object_point_head.py
"""
import numpy as np
import torch

from models.panoptic.object_point_head import ObjectPointHead, chamfer_pairs
from test_panoptic_head import CAR, FREE, PC_RANGE, PED, labels, scene

T, K, P, C, S = 2, 4, 8, 32, 17


def small_head(**kw):
    cfg = dict(num_queries=K, num_classes=10, embed_dims=C, pc_range=PC_RANGE, max_target_dist=0.6)
    cfg.update(kw)
    return ObjectPointHead(**cfg)


def voxel_centres(mask):
    return (mask.nonzero().float() + 0.5) * 0.4


def anchor_points(shift=(0.0, 0.0, 0.0)):
    """Normalised points [T, K, P, 3]: anchor 1 on the car, anchor 2 on the pedestrian (at their voxel centres,
    the car's moved by `shift` metres), anchors 0 and 3 on the road."""
    pts = torch.zeros(T, K, P, 3)
    for t in range(T):
        sem, inst = scene(t)
        for k, cells in ((0, sem == 11), (1, inst == 1), (2, inst == 2), (3, sem == 11)):
            c = voxel_centres(cells)
            c = c[torch.arange(P) % len(c)] + (torch.tensor(shift) if k == 1 else 0)
            pts[t, k] = c / torch.tensor(PC_RANGE[3:])
    return pts


def run_losses(head, pts, sem, inst, layers=1):
    cls = torch.zeros(T, K, P, S)
    feats = torch.randn(T, K, C, generator=torch.Generator().manual_seed(0))
    return head._losses([cls] * layers, [pts] * layers, [feats] * layers, sem, inst, None, T)


def test_chamfer_of_a_set_with_itself_is_zero():
    x = torch.rand(1, 5, 3)
    assert float(chamfer_pairs(x, x, torch.ones(1, 5, dtype=torch.bool))) < 1e-6


def test_matching_pairs_each_object_with_the_anchor_on_it():
    head = small_head()
    sem, inst = labels()
    s = head._sample_targets(sem, inst, None, 0, 1, T)
    assert s['gt_ids'].tolist() == [1, 2] and s['gt_cls'].tolist() == [CAR - 1, PED - 1]
    pts = head._metres(anchor_points())
    q, g = head._match(torch.zeros(K, 11), pts, s)
    assert dict(zip(g.tolist(), q.tolist())) == {0: 1, 1: 2}       # car -> anchor 1, pedestrian -> anchor 2


def test_chamfer_loss_moves_the_anchor_points_onto_their_object():
    head = small_head()
    sem, inst = labels()
    pts = anchor_points(shift=(0.0, 0.8, 0.0)).requires_grad_()      # the car's anchor two voxels off in y
    opt = torch.optim.Adam([pts], lr=0.005)                          # about 1.6 cm per step (normalised by 3.2 m)
    first = None
    for _ in range(60):
        loss = run_losses(head, pts, sem, inst)['loss_obj_chamfer']
        first = float(loss) if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < 0.5 * first


def test_losses_are_finite_and_keep_their_keys_without_objects():
    head = small_head()
    sem, inst = labels()
    with_objects = run_losses(head, anchor_points(), sem, inst, layers=2)
    sem_empty = torch.where(inst > 0, torch.full_like(sem, FREE), sem)
    without = run_losses(head, anchor_points(), sem_empty, torch.zeros_like(inst), layers=2)
    assert set(with_objects) == set(without) == {f'{p}loss_obj_{n}' for p in ('', 'd0.') for n in ('cls', 'chamfer', 'point')}
    assert all(torch.isfinite(v) for v in list(with_objects.values()) + list(without.values()))


def test_predict_gives_each_object_one_id_over_time_and_adds_the_voxels_the_trunk_missed(monkeypatch):
    head = small_head()
    pts = anchor_points()
    cls = torch.full((T, K, P, S), -5.0)
    cls[:, 1, :, CAR] = 5.0                                          # every point of anchor 1 on (its class: car)
    cls[:, 2, :, PED] = 5.0
    cls[:, 3, :, CAR] = 5.0                                          # anchor 3: a weaker duplicate of the car ...
    pts[:, 3] = pts[:, 1]                                            # ... with the car's points
    logits = torch.full((1, K, 11), -5.0)
    logits[0, :, 10] = 5.0                                           # no object ...
    logits[0, 1, CAR - 1], logits[0, 1, 10] = 6.0, -5.0              # ... except the car,
    logits[0, 2, PED - 1], logits[0, 2, 10] = 6.0, -5.0              # the pedestrian
    logits[0, 3, CAR - 1], logits[0, 3, 10] = 4.0, -5.0              # and the duplicate
    monkeypatch.setattr(head, '_tube_logits', lambda feats, T: logits)
    results = []
    for t in range(T):
        s, _ = scene(t)
        occ = (s != FREE).nonzero().numpy()
        if t == 1:                                                    # the trunk missed one car voxel at 1 s
            occ = occ[~((occ[:, 0] == 3) & (occ[:, 1] == 2) & (occ[:, 2] == 1))]
        sem = s.numpy()[tuple(occ.T)].astype(np.int64)
        results.append(dict(occ_loc=occ, sem_pred=sem, sem_pred_trunk=sem.copy()))
    results = head._predict(cls, pts, torch.zeros(T, K, C), results, T)
    for t, r in enumerate(results):
        _, gt = scene(t)
        gt_at = gt.numpy()[tuple(r['occ_loc'].T)]
        assert set(r['inst_pred'][gt_at == 1].tolist()) == {2}       # anchor 1's ID; the duplicate is dropped
        assert set(r['inst_pred'][gt_at == 2].tolist()) == {3}
        assert set(r['inst_pred'][gt_at == 0].tolist()) == {0}
        assert len(r['occ_loc']) == len(r['sem_pred']) == len(r['inst_pred']) == len(r['sem_pred_trunk'])
    added = (results[1]['occ_loc'] == [3, 2, 1]).all(1)
    assert added.sum() == 1 and results[1]['sem_pred'][added][0] == CAR and results[1]['sem_pred_trunk'][added][0] == FREE
    assert set(results[0]['inst_scores']) == {2, 3}


def test_proposals_start_where_the_trunk_forecasts_object_points():
    head = small_head(proposals=True, num_learned=1)
    A, Pt = 5, 4
    pts = torch.rand(T, A, Pt, 3)
    logits = torch.full((T, A, Pt, S), -6.0)
    logits[0, 3, :3, CAR] = 6.0                                     # anchor 3: three car points at 0 s
    logits[0, 1, :1, PED] = 6.0                                     # anchor 1: one pedestrian point
    outs = dict(all_refine_pts=[pts], all_cls_scores=[logits], query_feat=torch.randn(T, A, C))
    start, feat = head._start(outs, 1)
    assert start.shape == (1, K, 1, 3) and feat.shape == (1, K, C)
    assert torch.allclose(start[0, 0, 0], head.obj_init_points.weight[0])           # the learned anchor
    assert torch.allclose(start[0, 1, 0], pts[0, 3, :3].mean(0))                     # most object points first
    assert torch.allclose(start[0, 2, 0], pts[0, 1, 0])
    assert torch.allclose(start[0, 3, 0], head.obj_init_points.weight[3])           # no third proposal: learned
    assert torch.equal(feat, torch.zeros_like(feat))                                 # zero projection at the start

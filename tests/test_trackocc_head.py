"""CPU tests for the TrackOcc head (models/panoptic/trackocc_head.py). Run from the repo root:
pytest -q tests/test_trackocc_head.py
"""
import numpy as np
import torch

from models.panoptic.trackocc_head import TrackOccHead
from test_panoptic_head import CAR, FREE, GRID, PC_RANGE, PED, ROAD


def scene(t):
    """Road, a car (ID 1) that moves one voxel in x per frame, and a pedestrian (ID 2) that appears at t = 1."""
    sem = torch.full(GRID, FREE, dtype=torch.uint8)
    inst = torch.zeros(GRID, dtype=torch.int32)
    sem[:, :, 0] = ROAD
    sem[1 + t:3 + t, 1:3, :], inst[1 + t:3 + t, 1:3, :] = CAR, 1
    if t >= 1:
        sem[5, 5:7, 0], inst[5, 5:7, 0] = PED, 2
    return sem, inst


def trunk_outputs(T=2, A=12, P=4, C=32, S=17, seed=0):
    """Fake SparseWorldHead outputs whose points sit on the occupied voxels of scene(t) (objects first)."""
    g = torch.Generator().manual_seed(seed)
    pts, logits = torch.zeros(T, A, P, 3), torch.full((T, A, P, S), -6.0)
    size = torch.tensor(PC_RANGE[3:])
    for t in range(T):
        sem, _ = scene(t)
        occ = (sem != FREE).nonzero()
        order = torch.cat([occ[sem[tuple(occ.T)] != ROAD], occ[sem[tuple(occ.T)] == ROAD]])
        cells = order[torch.arange(A * P) % len(order)]
        pts[t] = ((cells.float() + 0.5) * 0.4 / size).view(A, P, 3)
        logits[t].view(-1, S)[torch.arange(A * P), sem[tuple(cells.T)].long()] = 6.0
    return dict(query_feat=torch.randn(T, A, C, generator=g), all_refine_pts=[pts], all_cls_scores=[logits],
                fut2cur=[torch.eye(4)[None] for _ in range(T)])


def labels(T=2):
    sems, insts = zip(*[scene(t) for t in range(T)])
    return torch.stack(sems), torch.stack(insts)


def small_head(**kw):
    cfg = dict(num_queries=8, num_emerging=4, num_classes=10, embed_dims=32, num_layers=2, num_heads=4, ffn_dims=64,
               pc_range=PC_RANGE, num_points=64, max_target_dist=0.6, traj_mln=True)
    cfg.update(kw)
    return TrackOccHead(**cfg)


def test_tracks_keep_their_objects_and_leave_the_rest_to_the_emerging_queries():
    pairs, free = TrackOccHead._assign(torch.tensor([2, 0, 7]), torch.tensor([1, 2, 3]))
    assert pairs == [(0, 1)] and free == [0, 2]   # the track of object 2 keeps it; 1 and 3 go to emerging queries


def test_losses_are_finite_and_reach_the_queries_and_the_propagation():
    torch.manual_seed(0)
    head = small_head()
    sem, inst = labels()
    losses = head.loss(trunk_outputs(), sem, inst, steps=[0, 2])
    assert len(losses) == 4 * (2 + 1) + 1          # cls, mask, dice, centre per stage, and the reference loss
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    for p in (head.query_feat.weight, head.emerge_feat.weight, head.propagation.motion[-1].weight,
              head.propagation.mln.gamma.weight):
        assert p.grad is not None and p.grad.abs().sum() > 0


def test_overfits_the_toy_scene_with_one_id_per_object_over_time():
    torch.manual_seed(0)
    head = small_head()
    outs = trunk_outputs()
    sem, inst = labels()
    opt = torch.optim.Adam(head.parameters(), lr=2e-3)
    for _ in range(300):
        losses = head.loss(outs, sem, inst, steps=[0, 2])
        opt.zero_grad()
        sum(losses.values()).backward()
        opt.step()
    assert float(losses['loss_inst_ref']) < 0.05 * head.ref_weight    # the car's track follows its 0.4 m step

    head.eval()
    for needs_segment in (False, True):
        head.test_cfg['born_needs_segment'] = needs_segment
        results = []
        for t in range(2):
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


def test_vote_takes_query_indices_beyond_num_queries():
    head = small_head()                                       # num_queries = 8; a frame of tracks can hold more
    occ = np.array([[1, 1, 0], [5, 5, 0]])
    pts = torch.tensor([[0.6, 0.6, 0.2], [2.2, 2.2, 0.2]])
    r = dict(occ_loc=occ, sem_pred=np.array([CAR, PED]))
    head._vote(r, pts, torch.tensor([0, 1]), torch.ones(2, dtype=torch.bool), torch.tensor([3, 11]), [CAR, PED])
    assert r['inst_pred'].tolist() == [4, 12] and r['sem_pred'].tolist() == [CAR, PED]

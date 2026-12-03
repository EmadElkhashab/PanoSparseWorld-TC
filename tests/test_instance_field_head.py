"""CPU tests for the instance fields (models/panoptic/instance_field_head.py, design 2). Run from the repo root:
pytest -q tests/test_instance_field_head.py

The toy scene: road, a parked car (ID 1), a car driving one voxel per frame along y (ID 2) and a pedestrian (ID 3). Each
frame is in its own ego frame and the ego drives 0.8 m (2 voxels) per frame along x, so the parked objects move -2
voxels along x from frame to frame.
"""
import numpy as np
import torch
import torch.nn.functional as F

from models.panoptic.instance_field_head import InstanceFieldHead, between, centre_focal, move
from models.panoptic.targets import field_targets

FREE, CAR, PED, ROAD = 17, 4, 7, 11
GRID = (24, 24, 4)
PC = (-4.8, -4.8, -1.0, 4.8, 4.8, 0.6)   # 0.4 m voxels
DX = 0.8


def scene(T=3):
    sems, insts = [], []
    for t in range(T):
        sem = torch.full(GRID, FREE, dtype=torch.long)
        inst = torch.zeros(GRID, dtype=torch.long)
        sem[:, :, 0] = ROAD
        s = -2 * t
        sem[8 + s:12 + s, 2:6, 1:3], inst[8 + s:12 + s, 2:6, 1:3] = CAR, 1
        sem[14 + s:18 + s, 10 + t:14 + t, 1:3], inst[14 + s:18 + s, 10 + t:14 + t, 1:3] = CAR, 2
        sem[18 + s:20 + s, 18:20, 1:3], inst[18 + s:20 + s, 18:20, 1:3] = PED, 3
        sems.append(sem)
        insts.append(inst)
    fut2cur = [torch.tensor([[1.0, 0, 0, DX * t], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])[None] for t in range(T)]
    return torch.stack(sems), torch.stack(insts), fut2cur


def small_head(**kw):
    return InstanceFieldHead(bev_dims=8, hidden=8, grid=GRID, pc_range=PC, **kw)


def perfect_fields(head, sems, insts, fut2cur):
    """The fields a perfect head would give: logits +-10 at and off the centres, exact offsets, classes and flows."""
    T, (X, Y) = len(sems), GRID[:2]
    cols = head._columns('cpu')
    heat = torch.full((T, X, Y), -10.0)
    offset, cls, flow = torch.zeros(T, 2, X, Y), torch.zeros(T, 10, X, Y), torch.zeros(T, 2, X, Y)
    tg = [field_targets(sems[t], insts[t], torch.ones(GRID, dtype=torch.bool), torch.tensor(PC)) for t in range(T)]
    for t, g in enumerate(tg):
        heat[t][g['heat'] == 1] = 10.0
        own = g['owner'] >= 0
        k = g['owner'][own]
        offset[t].permute(1, 2, 0)[own] = g['centres'][k, :2] - cols[own]
        cls[t].permute(1, 2, 0)[own] = 10 * F.one_hot(g['classes'][k] - 1, 10).float()
        if t:
            prev = tg[t - 1]
            j = torch.searchsorted(prev['ids'], g['ids'])
            motion = move(prev['centres'][j, :2], between(fut2cur, t - 1, t, 0, 'cpu')) - g['centres'][:, :2]
            flow[t].permute(1, 2, 0)[own] = motion[k]
    return heat, offset, cls, flow


def outs_for(sems, fut2cur, bev=None):
    T = len(sems)
    return dict(refined=dict(bev=torch.zeros(T, 8, *GRID[:2]) if bev is None else bev), fut2cur=fut2cur,
                mask_camera=torch.ones(T, *GRID, dtype=torch.bool))


def test_targets_peak_at_each_centre_and_columns_belong_to_their_object():
    sems, insts, _ = scene(T=1)
    visible = torch.ones(GRID, dtype=torch.bool)
    visible[:, 20:] = False                                          # columns the cameras do not see
    g = field_targets(sems[0], insts[0], visible, torch.tensor(PC))
    assert g['ids'].tolist() == [1, 2, 3] and g['classes'].tolist() == [CAR, CAR, PED]
    assert torch.allclose(g['centres'][0], torch.tensor([-0.8, -3.2, -0.2]))   # mean of the car's voxel centres
    assert float(g['heat'][10, 4]) == 1.0 and int((g['heat'] == 1).sum()) == 3
    assert g['owner'][9, 3] == 0 and g['owner'][15, 11] == 1 and g['owner'][0, 0] == -1
    assert not g['seen'][:, 20:].any() and g['seen'][:, :20].all()
    assert int((g['owner'] >= 0).sum()) == 16 + 16 + 4


def voxel_results(sems):
    """get_occ's results for the true voxels and classes, one dict per frame."""
    results = []
    for t in range(len(sems)):
        occ = sems[t] != FREE
        results.append(dict(occ_loc=occ.nonzero().numpy().astype(np.int16), sem_pred=sems[t][occ].numpy().astype(np.uint8)))
    return results


def id_pairs(res, insts):
    """The (true ID, predicted ID) pairs of the voxels given an ID, over all frames."""
    pairs = set()
    for t, r in enumerate(res):
        loc = torch.as_tensor(r['occ_loc'].astype(np.int64))
        gt, pred = insts[t][tuple(loc.T)].numpy(), r['inst_pred'].astype(np.int64)
        pairs |= set(zip(gt[pred > 0].tolist(), pred[pred > 0].tolist()))
    return pairs


def test_perfect_fields_give_one_id_per_object_kept_over_time_and_none_on_road():
    sems, insts, fut2cur = scene()
    head = small_head()
    fields = perfect_fields(head, sems, insts, fut2cur)
    head.fields = lambda bev, f2c, T: fields
    res = head.predict(outs_for(sems, fut2cur), voxel_results(sems), steps=[0, 2, 4])
    pairs = set()
    for t, r in enumerate(res):
        loc = r['occ_loc'].astype(np.int64)
        gt = insts[t][tuple(torch.as_tensor(loc).T)].numpy()
        pred = r['inst_pred'].astype(np.int64)
        assert (pred[gt == 0] == 0).all()                                  # road gets no ID
        assert (pred[gt > 0] > 0).all()
        pairs |= set(zip(gt[gt > 0].tolist(), pred[gt > 0].tolist()))
        assert (r['sem_pred'] == sems[t][tuple(torch.as_tensor(loc).T)].numpy()).all()  # classes kept
    assert len(pairs) == 3 and len({p for _, p in pairs}) == 3              # one ID per object, the same in every frame
    assert set(res[0]['inst_scores']) == {p for _, p in pairs}


def test_an_object_missed_in_one_frame_keeps_its_id_with_max_gap():
    sems, insts, fut2cur = scene(T=4)
    head = small_head()
    heat, offset, cls, flow = perfect_fields(head, sems, insts, fut2cur)
    heat[1] = -10.0                                                         # every centre missed in frame 1
    head.fields = lambda bev, f2c, T: (heat, offset, cls, flow)

    def pairs(max_gap):
        head.test_cfg['max_gap'] = max_gap
        return id_pairs(head.predict(outs_for(sems, fut2cur), voxel_results(sems), steps=[0, 2, 4, 6]), insts)
    assert len(pairs(0)) == 6                                               # new IDs from frame 2
    kept = pairs(1)
    assert len(kept) == 3 and len({p for _, p in kept}) == 3                # the moving car too, by its flow


def test_perfect_fields_have_no_offset_or_flow_loss():
    sems, insts, fut2cur = scene()
    head = small_head()
    fields = perfect_fields(head, sems, insts, fut2cur)
    head.fields = lambda bev, f2c, T: fields
    losses = head.loss(outs_for(sems, fut2cur), sems, insts, steps=[0, 2, 4])
    assert float(losses['loss_field_offset']) < 1e-5 and float(losses['loss_field_flow']) < 1e-5
    assert float(losses['loss_field_cls']) < 1e-3 and float(losses['loss_field_centre']) < 0.05
    zero_flow = (*fields[:3], torch.zeros_like(fields[3]))
    head.fields = lambda bev, f2c, T: zero_flow
    assert float(head.loss(outs_for(sems, fut2cur), sems, insts, steps=[0, 2, 4])['loss_field_flow']) > 0.02  # car 2 moves


def test_losses_are_finite_and_training_lowers_them():
    torch.manual_seed(0)
    sems, insts, fut2cur = scene()
    head = small_head()
    bev = torch.randn(len(sems), 8, *GRID[:2], requires_grad=True)   # stands in for the refiner's features
    opt = torch.optim.Adam(list(head.parameters()) + [bev], lr=1e-2)
    first = None
    for _ in range(60):
        losses = head.loss(outs_for(sems, fut2cur, bev), sems, insts, steps=[0, 2, 4])
        total = sum(losses.values())
        first = float(total) if first is None else first
        opt.zero_grad()
        total.backward()
        opt.step()
    assert torch.isfinite(total) and float(total) < 0.5 * first
    assert bev.grad is not None                                        # the head's losses reach the refiner


def test_the_unet_decoder_learns_the_fields_on_fixed_features():
    torch.manual_seed(0)
    sems, insts, fut2cur = scene()
    head = small_head(decoder='unet')
    occ = (sems != FREE).float().permute(0, 3, 1, 2)                   # the columns' occupancy by height, fixed
    bev = torch.cat([occ, torch.zeros_like(occ)], 1)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    first = None
    for _ in range(100):
        total = sum(head.loss(outs_for(sems, fut2cur, bev), sems, insts, steps=[0, 2, 4]).values())
        first = float(total) if first is None else first
        opt.zero_grad()
        total.backward()
        opt.step()
    assert float(total) < 0.3 * first


def test_warp_moves_the_previous_frame_by_the_ego_motion():
    head = small_head()
    _, _, fut2cur = scene(T=2)
    h = torch.zeros(2, 1, *GRID[:2])
    h[0, 0, 10, 4] = 1.0                                               # frame 0: a feature at column (10, 4)
    warped = head._warp_previous(h, fut2cur, 2)[0, 0]
    assert abs(float(warped[8, 4]) - 1) < 1e-5 and abs(float(warped.sum()) - 1) < 1e-5  # 2 columns back in x


def test_centre_focal_is_small_for_confident_correct_heatmaps():
    target = torch.zeros(1, 5, 5)
    target[0, 2, 2] = 1
    mask = torch.ones_like(target, dtype=torch.bool)
    good, bad = torch.full_like(target, -8.0), torch.zeros_like(target)
    good[0, 2, 2] = 8.0
    assert float(centre_focal(good, target, mask)) < 1e-3 < float(centre_focal(bad, target, mask))

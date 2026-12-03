"""CPU tests for the object tokens (models/panoptic/object_token_head.py, design 3). Run from the repo root:
pytest -q tests/test_object_token_head.py

The image sampling (sampling_4d's CUDA operator) is stubbed here; the GPU smoke run checks it.
"""
import math

import numpy as np
import torch

from models.csrc.wrapper import MSMV_CUDA
from models.panoptic.object_token_head import ObjectTokenHead, ObjectTokenLayer, box_points, box_targets, group_feats

C, G, T, P, N = 32, 2, 2, 2, 6
CAR, PED = 4, 7


def rows(*boxes):
    """Target rows: (x, y, z, w, l, h, yaw, vx, vy, Occ3D class, ID, LiDAR + radar points)."""
    return np.asarray(boxes, np.float32).reshape(-1, 12)


def small_head(**kw):
    head = ObjectTokenHead(num_queries=16, embed_dims=C, num_layers=2, num_groups=G, num_points=P, num_frames=T,
                           anchor_attention=False, **kw)
    head.init_weights()
    return head


def toy_outs(frames, fut2cur=None):
    metas = [dict(lidar2img=np.tile(np.eye(4), (T * N, 1, 1)), ego2lidar=np.eye(4), img_timestamp=[0.0] * (T * N),
                  img_shape=[(256, 704, 3)] * (T * N))]
    return dict(img_metas=metas, neck_feats=[torch.zeros(1, T * N, C, 4, 4)], gt_boxes=[frames],
                fut2cur=fut2cur if fut2cur is not None else [torch.eye(4)[None] for _ in range(4)])


def test_box_points_follow_the_heading_and_size():
    box = box_targets(torch.tensor(rows((1, 2, 0.5, 2, 4, 1.5, math.pi / 2, 0, 0, CAR, 1, 10))))
    pts = box_points(box, torch.tensor([[[0.5, 0, 0], [0, 0.5, 0], [0, 0, -0.5]]]))   # front, left side, bottom
    assert torch.allclose(pts[0], torch.tensor([[1, 4, 0.5], [0, 2, 0.5], [1, 2, -0.25]]), atol=1e-5)


def test_group_feats_puts_each_frame_view_group_and_channel_where_the_sampler_reads_it():
    """The sampler reads level features as [B * T * G, N, H, W, C / G] (the CUDA operator) or [B * T * G, C / G, N, H, W]
    (torch): the feature of frame t, view n, group g, channel c at (h, w) must land at row t * G + g."""
    Tn, Gn, Cg, H, W = 3, 4, 2, 2, 3
    code = torch.arange(Tn * N * Gn * Cg * H * W, dtype=torch.float).view(1, Tn * N, Gn * Cg, H, W)
    g = group_feats([code], num_frames=Tn, num_views=N, num_groups=Gn)[0]
    assert g.shape == ((Tn * Gn, N, H, W, Cg) if MSMV_CUDA else (Tn * Gn, Cg, N, H, W))
    for t, n, grp, c, h, w in ((0, 0, 0, 0, 0, 0), (2, 5, 3, 1, 1, 2), (1, 4, 2, 0, 1, 0), (2, 0, 1, 1, 0, 2)):
        got = g[t * Gn + grp, n, h, w, c] if MSMV_CUDA else g[t * Gn + grp, c, n, h, w]
        assert float(got) == float(code[0, t * N + n, grp * Cg + c, h, w]), (t, n, grp, c, h, w)


def test_sample_projects_the_box_points_into_each_frames_camera_moved_back_along_the_velocity(monkeypatch):
    """ObjectTokenLayer.sample without stubs up to the sampling operator itself, whose inputs are captured: a box centre
    at (10, 1, 0.5) m moving 4 m/s along x. Only view 2 of each frame looks along +x (focal 100 px, centre (352, 128));
    the other views look along -x and cannot see it. In the current frame the centre projects to pixel (342, 123); in the
    frame 0.5 s earlier the object was 2 m further back, at (8, 1, 0.5), which projects to (339.5, 121.75). A velocity
    applied with the wrong sign would give (343.7, 123.8)."""
    import models.sparse_world_sampling as sampling
    seen = {}

    def capture(feats, locations, weights):
        seen['loc'] = locations.clone()
        return locations.new_zeros(locations.shape[0], locations.shape[1], C // G, locations.shape[2])

    monkeypatch.setattr(sampling, 'msmv_sampling', capture)
    layer = ObjectTokenLayer(C, num_frames=T, num_views=N, num_groups=G, num_points=P, num_levels=4,
                             pc_range=(-40.0, -40.0, -1.0, 40.0, 40.0, 5.4))
    layer.init_weights()
    torch.nn.init.zeros_(layer.sampling_offset.bias)                      # every sampling point at the box centre
    K = torch.tensor([[100.0, 0, 352, 0], [0, 100, 128, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    fwd = torch.tensor([[0.0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]])     # camera z along ego +x
    back = torch.tensor([[0.0, 1, 0, 0], [0, 0, -1, 0], [-1, 0, 0, 0], [0, 0, 0, 1]])    # camera z along ego -x
    occ2img = torch.stack([K @ (fwd if n == 2 else back) for _ in range(T) for n in range(N)])[None]
    box = box_targets(torch.tensor(rows((10, 1, 0.5, 2, 4, 1.5, 0, 4, 0, CAR, 1, 10))))[None]   # [1, 1, 10]
    dt = torch.tensor([[0.0, 0.5]])                                       # the second frame is 0.5 s older
    out = layer.sample(torch.zeros(1, 1, C), box, None, occ2img, dt, (256, 704))
    assert out.shape == (1, 1, G, T * P, C // G)
    loc = seen['loc'].view(1, T, G, 1, P, 3)                              # [B, T, G, Q, P, (u / W, v / H, view / (N - 1))]
    now, before = loc[0, 0].reshape(-1, 3), loc[0, 1].reshape(-1, 3)
    assert torch.allclose(now, torch.tensor([342 / 704, 123 / 256, 2 / 5]).expand_as(now), atol=1e-5)
    assert torch.allclose(before, torch.tensor([339.5 / 704, 121.75 / 256, 2 / 5]).expand_as(before), atol=1e-5)


def test_targets_follow_each_id_into_the_future_frames():
    head = small_head()
    # a car (ID 1) at 10 m driving 5 m per frame along x, and a pedestrian without points (dropped); the ego drives
    # 2 m per frame, so the car moves 3 m per frame in the ego frames; it is missing in frame 2
    f0 = rows((10, 0, 0.5, 2, 4, 1.5, 0, 5, 0, CAR, 1, 30), (3, 3, 0.5, 0.6, 0.6, 1.7, 0, 0, 0, PED, 2, 0))
    f1, f3 = rows((13, 0, 0.5, 2, 4, 1.5, 0, 5, 0, CAR, 1, 30)), rows((19, 0, 0.5, 2, 4, 1.5, 0, 5, 0, CAR, 1, 30))
    fut2cur = [torch.eye(4)[None].clone() for _ in range(4)]
    for s in range(4):
        fut2cur[s][0, 0, 3] = 2.0 * s
    box, cls, fut, ids = head._targets([f0, f1, rows(), f3], fut2cur, 0, 'cpu')
    assert box.shape == (1, 10) and cls.tolist() == [CAR - 1] and ids.tolist() == [1]
    assert torch.allclose(fut[0, 0], torch.tensor([5.0, 0, 0, 0, 1, 1]))
    assert float(fut[0, 1, 5]) == 0 and torch.allclose(fut[0, 2], torch.tensor([15.0, 0, 0, 0, 1, 1]))


def test_losses_vanish_for_tokens_that_hold_the_true_boxes():
    head = small_head()
    f0 = rows((10, 0, 0.5, 2, 4, 1.5, 0, 5, 0, CAR, 1, 30), (-5, 8, 0.4, 0.7, 0.7, 1.8, 1.0, 0, 1, PED, 2, 12))
    gt = box_targets(torch.tensor(f0))
    box = torch.randn(1, 16, 10)
    box[0, 3], box[0, 9] = gt[0], gt[1]
    cls = torch.full((1, 16, 10), -10.0)
    cls[0, 3, CAR - 1], cls[0, 9, PED - 1] = 10.0, 10.0
    head._decode = lambda outs: ([cls, cls], [box, box], torch.zeros(1, 16, C))
    losses = head.loss(toy_outs([f0] * 4), None, None, steps=[0, 2, 4, 6])
    assert all(torch.isfinite(v) for v in losses.values())
    assert float(losses['loss_obj_box']) < 1e-6 and float(losses['loss_obj_cls']) < 1e-3
    assert float(losses['d0.loss_obj_box']) < 1e-6


def test_training_on_a_toy_scene_lowers_the_losses_and_predicts_its_boxes(monkeypatch):
    torch.manual_seed(0)
    monkeypatch.setattr(ObjectTokenLayer, 'sample',
                        lambda self, feat, *a: feat.new_zeros(*feat.shape[:2], G, T * P, C // G))
    head = small_head()
    f0 = rows((10, 0, 0.5, 2, 4, 1.5, 0, 5, 0, CAR, 1, 30), (-5, 8, 0.4, 0.7, 0.7, 1.8, 1.0, 0, 1, PED, 2, 12))
    outs = toy_outs([f0] * 4)
    opt = torch.optim.Adam(head.parameters(), lr=2e-3)
    first = None
    for _ in range(150):
        total = sum(head.loss(outs, None, None, steps=[0, 2, 4, 6]).values())
        opt.zero_grad()
        total.backward()
        opt.step()
        first = first if first is not None else float(total)
    assert float(total) < 0.3 * first
    assert head.init_box.weight.grad is not None and head.init_box.weight.grad.abs().sum() > 0   # learned start boxes
    head.eval()
    res = head.predict(outs, [dict(sem_pred=np.zeros(3, np.uint8))], steps=[0, 2, 4, 6])
    ob = res[0]['obj_boxes']
    best = {int(c): ob['centres'][i] for i, c in reversed(list(enumerate(ob['classes'][:4])))}
    assert set(ob['classes'][:2].tolist()) == {CAR, PED}                       # the two best tokens
    assert np.linalg.norm(best[CAR][:2] - [10, 0]) < 1.0 and np.linalg.norm(best[PED][:2] - [-5, 8]) < 1.0
    assert res[0]['inst_pred'].shape == (3,)


# ---------------------------------------------------------------- milestone 2: the masks on the refined voxels
FREE, ROAD = 17, 11
GRID, PC, DX = (24, 24, 4), (-4.8, -4.8, -1.0, 4.8, 4.8, 0.6), 0.8


def toy_scene(T=4):
    """Road, a parked car (ID 1), a car driving one voxel per frame along y (ID 2) and a pedestrian (ID 3), each frame
    in its own ego frame; the ego drives 0.8 m per frame along x. Returns the labels, fut2cur and box rows per frame."""
    sems, insts, frames = [], [], []
    lo = torch.tensor(PC[:3])
    for t in range(T):
        sem = torch.full(GRID, FREE, dtype=torch.long)
        inst = torch.zeros(GRID, dtype=torch.long)
        sem[:, :, 0] = ROAD
        s = -2 * t
        sem[8 + s:12 + s, 2:6, 1:3], inst[8 + s:12 + s, 2:6, 1:3] = CAR, 1
        sem[14 + s:18 + s, 10 + t:14 + t, 1:3], inst[14 + s:18 + s, 10 + t:14 + t, 1:3] = CAR, 2
        sem[18 + s:20 + s, 18:20, 1:3], inst[18 + s:20 + s, 18:20, 1:3] = PED, 3
        boxes = []
        for k, c in ((1, CAR), (2, CAR), (3, PED)):
            xyz = lo + (torch.nonzero(inst == k).float() + 0.5) * 0.4
            ext = xyz.max(0).values - xyz.min(0).values + 0.4
            v = (0, 0.8) if k == 2 else (0, 0)
            boxes.append((*xyz.mean(0).tolist(), float(ext[1]), float(ext[0]), float(ext[2]), 0, *v, c, k, 10))
        sems.append(sem)
        insts.append(inst)
        frames.append(rows(*boxes))
    fut2cur = [torch.tensor([[1.0, 0, 0, DX * t], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])[None] for t in range(T)]
    return torch.stack(sems), torch.stack(insts), fut2cur, frames


def test_to_frame_moves_boxes_into_a_frame_by_its_transform():
    box = box_targets(torch.tensor(rows((5, 1, 0.5, 2, 4, 1.5, 0.3, 0, 0, CAR, 1, 10))))
    m = torch.eye(4)
    m[:2, :2] = torch.tensor([[0.0, -1], [1, 0]])                                   # the frame turned 90 degrees
    m[0, 3] = 2.0
    fb = ObjectTokenHead._to_frame(box, m)
    assert torch.allclose(fb[0, :3], torch.tensor([1.0, -3.0, 0.5]), atol=1e-5)
    assert abs(math.atan2(fb[0, 6], fb[0, 7]) - (0.3 - math.pi / 2)) < 1e-5


def test_masks_learned_from_true_boxes_give_each_object_one_id_in_every_frame_and_none_on_road():
    torch.manual_seed(0)
    sems, insts, fut2cur, frames = toy_scene()
    head = ObjectTokenHead(num_queries=8, embed_dims=C, num_layers=1, num_groups=G, num_points=P, num_frames=T,
                           anchor_attention=False, masks=True, grid=GRID, pc_range=PC, bev_dims=8, num_freqs=2,
                           mask_points=64, test_cfg=dict(score_thr=0.3))
    head.init_weights()
    gt = box_targets(torch.tensor(frames[0]))
    box = torch.cat([gt, torch.tensor([[40.0, 40, 0, 0, 0, 0, 0, 1, 0, 0]]).repeat(5, 1)])[None]   # 3 true, 5 far
    logits = torch.full((1, 8, 10), -10.0)
    logits[0, 0, CAR - 1], logits[0, 1, CAR - 1], logits[0, 2, PED - 1] = 10.0, 10.0, 10.0
    fut = torch.zeros(1, 8, 3, 6)
    fut[..., 4], fut[..., 5] = 1.0, -10.0
    for s in range(1, 4):                                    # the true future centres, in the current ego frame
        c = torch.tensor(frames[s][:, :3]) + torch.tensor([DX * s, 0, 0])
        fut[0, :3, s - 1, :3], fut[0, :3, s - 1, 5] = c - gt[:, :3], 10.0
    feat = torch.nn.Parameter(torch.randn(1, 8, C))
    head._decode = lambda outs: ([logits], [box], feat)
    head._future = lambda f, outs: fut
    occ = sems != FREE
    refined = dict(bev=torch.zeros(4, 8, *GRID[:2]), occ=occ.float(), occupied=occ,
                   cls=torch.nn.functional.one_hot(sems.clamp(max=16), 17).permute(0, 4, 1, 2, 3).float())
    outs = dict(gt_boxes=[frames], fut2cur=fut2cur, refined=refined, mask_camera=torch.ones(4, *GRID, dtype=torch.bool))
    mask_params = [p for n, p in head.named_parameters() if n.startswith(('voxel_embed', 'mask_', 'frame_embed'))]
    opt = torch.optim.Adam(mask_params + [feat], lr=5e-3)
    for _ in range(300):
        losses = head.loss(outs, None, insts, steps=[0, 2, 4, 6])
        opt.zero_grad()
        (losses['loss_obj_mask'] + losses['loss_obj_dice']).backward()
        opt.step()
    assert float(losses['loss_obj_dice']) < 0.3 * 2.0
    results = [dict(occ_loc=occ[t].nonzero().numpy().astype(np.int16), sem_pred=sems[t][occ[t]].numpy().astype(np.uint8))
               for t in range(4)]
    with torch.no_grad():
        res = head._claim(outs, results, feat[0], box[0], fut[0], logits[0])
    ids = {}
    for t, r in enumerate(res):
        loc = torch.as_tensor(r['occ_loc'].astype(np.int64))
        gt_id, pred = insts[t][tuple(loc.T)].numpy(), r['inst_pred'].astype(np.int64)
        assert (pred[gt_id == 0] == 0).mean() > 0.95                                # the road stays unclaimed
        for k in (1, 2, 3):
            vals, counts = np.unique(pred[gt_id == k], return_counts=True)
            assert counts.max() / counts.sum() > 0.9 and vals[counts.argmax()] > 0
            ids.setdefault(k, set()).add(int(vals[counts.argmax()]))
        cls_of = r['sem_pred'][gt_id == 3]
        assert (cls_of == PED).all()
    assert all(len(v) == 1 for v in ids.values()) and len({next(iter(v)) for v in ids.values()}) == 3


def test_thing_claims_leave_the_refiners_stuff_voxels_alone():
    """claim='thing' (6 Nov): a token whose mask covers every voxel takes only those the refiner labels as a thing
    class, and the road keeps its class and no ID; claim='any' (as trained) takes the road too."""
    torch.manual_seed(0)
    sems, insts, fut2cur, frames = toy_scene()
    box = torch.cat([box_targets(torch.tensor(frames[0])), torch.tensor([[40.0, 40, 0, 0, 0, 0, 0, 1, 0, 0]]).repeat(5, 1)])
    logits = torch.full((8, 10), -10.0)
    logits[0, CAR - 1] = 10.0                                # one kept token
    fut = torch.zeros(8, 3, 6)
    fut[..., 5] = 10.0                                       # existing in every future frame
    occ = sems != FREE
    refined = dict(bev=torch.zeros(4, 8, *GRID[:2]), occ=occ.float(), occupied=occ,
                   cls=torch.nn.functional.one_hot(sems.clamp(max=16), 17).permute(0, 4, 1, 2, 3).float())
    for claim in ('any', 'thing'):
        head = ObjectTokenHead(num_queries=8, embed_dims=C, num_layers=1, num_groups=G, num_points=P, num_frames=T,
                               anchor_attention=False, masks=True, grid=GRID, pc_range=PC, bev_dims=8, num_freqs=2,
                               mask_points=64, test_cfg=dict(score_thr=0.3, claim=claim))
        head.init_weights()
        head._mask_logits = lambda emb, fb, v, xyz: torch.full((len(emb), len(xyz)), 10.0)
        results = [dict(occ_loc=occ[t].nonzero().numpy().astype(np.int16),
                        sem_pred=sems[t][occ[t]].numpy().astype(np.uint8)) for t in range(4)]
        with torch.no_grad():
            res = head._claim(dict(fut2cur=fut2cur, refined=refined), results, torch.randn(8, C), box, fut, logits)
        for t, r in enumerate(res):
            road = sems[t][occ[t]].numpy() == ROAD
            assert (r['inst_pred'][~road] == 1).all()
            assert (r['inst_pred'][road] == (1 if claim == 'any' else 0)).all()
            assert (r['sem_pred'][road] == (CAR if claim == 'any' else ROAD)).all()


def test_rank_by_mask_gives_a_voxel_to_the_surer_mask_over_the_surer_token():
    """rank='mask' (6 Nov): a confident token (score 0.95) whose mask is unsure of the voxels (0.6) no longer takes them
    from a less confident token (score 0.4) that is sure of them (0.9); rank='score' (as trained) gives them to it."""
    sems, insts, fut2cur, frames = toy_scene()
    box = torch.cat([box_targets(torch.tensor(frames[0])), torch.tensor([[40.0, 40, 0, 0, 0, 0, 0, 1, 0, 0]]).repeat(5, 1)])
    logits = torch.full((8, 10), -10.0)
    logits[0, CAR - 1], logits[1, CAR - 1] = math.log(0.95 / 0.05), math.log(0.4 / 0.6)
    fut = torch.zeros(8, 3, 6)
    fut[..., 5] = 10.0
    occ = sems != FREE
    refined = dict(bev=torch.zeros(4, 8, *GRID[:2]), occ=occ.float(), occupied=occ,
                   cls=torch.nn.functional.one_hot(sems.clamp(max=16), 17).permute(0, 4, 1, 2, 3).float())
    mask = torch.tensor([[math.log(0.6 / 0.4)], [math.log(0.9 / 0.1)]])
    for rank, owner in (('score', 1), ('mask', 2)):
        head = ObjectTokenHead(num_queries=8, embed_dims=C, num_layers=1, num_groups=G, num_points=P, num_frames=T,
                               anchor_attention=False, masks=True, grid=GRID, pc_range=PC, bev_dims=8, num_freqs=2,
                               mask_points=64, test_cfg=dict(score_thr=0.3, rank=rank))
        head.init_weights()
        head._mask_logits = lambda emb, fb, v, xyz: mask.expand(len(emb), len(xyz))
        results = [dict(occ_loc=occ[t].nonzero().numpy().astype(np.int16),
                        sem_pred=sems[t][occ[t]].numpy().astype(np.uint8)) for t in range(4)]
        with torch.no_grad():
            res = head._claim(dict(fut2cur=fut2cur, refined=refined), results, torch.randn(8, C), box, fut, logits)
        assert all((r['inst_pred'] == owner).all() for r in res)


def test_assign_targets_give_a_voxel_its_objects_token_no_object_or_leave_it_out():
    """_assign_targets (6 Nov): a voxel of a matched object goes to its token, one the labels give no object to no
    object (index Q), and one of an object no token is matched to is left out (-100)."""
    own = torch.tensor([0, 1001, 4002, 1001, 9003, 0])
    q, gid = torch.tensor([5, 2]), torch.tensor([4002, 1001])
    assert ObjectTokenHead._assign_targets(own, q, gid, 8).tolist() == [8, 2, 5, 2, -100, 8]


def test_learned_claims_follow_the_assignment_trained_on_the_labels():
    """assign_weight and claim='learned' (6 Nov): trained on the toy scene, each object keeps one ID in every frame
    without thresholds, the road stays unclaimed, a duplicate token on the parked car takes none of its voxels, and the
    car's voxels the refiner calls road go to the car's token with its class."""
    torch.manual_seed(0)
    sems, insts, fut2cur, frames = toy_scene()
    head = ObjectTokenHead(num_queries=8, embed_dims=C, num_layers=1, num_groups=G, num_points=P, num_frames=T,
                           anchor_attention=False, masks=True, grid=GRID, pc_range=PC, bev_dims=8, num_freqs=2,
                           mask_points=64, assign_weight=2.0, test_cfg=dict(claim='learned'))
    head.init_weights()
    gt = box_targets(torch.tensor(frames[0]))
    # 3 true tokens, a less sure duplicate of the parked car's (token 3) and 4 far ones
    box = torch.cat([gt, gt[:1], torch.tensor([[40.0, 40, 0, 0, 0, 0, 0, 1, 0, 0]]).repeat(4, 1)])[None]
    logits = torch.full((1, 8, 10), -10.0)
    logits[0, 0, CAR - 1], logits[0, 1, CAR - 1], logits[0, 2, PED - 1], logits[0, 3, CAR - 1] = 10.0, 10.0, 10.0, 2.0
    fut = torch.zeros(1, 8, 3, 6)
    fut[..., 4], fut[..., 5] = 1.0, -10.0
    for s in range(1, 4):                                    # the true future centres, in the current ego frame
        c = torch.tensor(frames[s][:, :3]) + torch.tensor([DX * s, 0, 0])
        fut[0, :3, s - 1, :3], fut[0, :3, s - 1, 5] = c - gt[:, :3], 10.0
    fut[0, 3] = fut[0, 0]
    feat = torch.nn.Parameter(torch.randn(1, 8, C))
    head._decode = lambda outs: ([logits], [box], feat)
    head._future = lambda f, outs: fut
    occ = sems != FREE
    seen = sems.clone()                                      # the refiner calls the parked car's lower layer road
    low = (insts == 1) & (torch.arange(GRID[2]) == 1)
    seen[low] = ROAD
    refined = dict(bev=torch.zeros(4, 8, *GRID[:2]), occ=occ.float(), occupied=occ,
                   cls=torch.nn.functional.one_hot(seen.clamp(max=16), 17).permute(0, 4, 1, 2, 3).float())
    outs = dict(gt_boxes=[frames], fut2cur=fut2cur, refined=refined, mask_camera=torch.ones(4, *GRID, dtype=torch.bool))
    params = [p for n, p in head.named_parameters() if n.startswith(('voxel_embed', 'mask_', 'frame_embed', 'void_'))]
    opt = torch.optim.Adam(params + [feat], lr=5e-3)
    for i in range(300):
        losses = head.loss(outs, None, insts, steps=[0, 2, 4, 6])
        first = float(losses['loss_obj_assign']) if i == 0 else first
        opt.zero_grad()
        (losses['loss_obj_mask'] + losses['loss_obj_dice'] + losses['loss_obj_assign']).backward()
        opt.step()
    assert float(losses['loss_obj_assign']) < 0.2 * first
    for claim in ('learned', 'learned_sum'):  # each token against no object, or the tokens together
        head.test_cfg['claim'] = claim
        results = [dict(occ_loc=occ[t].nonzero().numpy().astype(np.int16),
                        sem_pred=seen[t][occ[t]].numpy().astype(np.uint8)) for t in range(4)]
        with torch.no_grad():
            res = head._claim(outs, results, feat[0], box[0], fut[0], logits[0])
        for t, r in enumerate(res):
            loc = tuple(torch.as_tensor(r['occ_loc'].astype(np.int64)).T)
            gt_id, pred = insts[t][loc].numpy(), r['inst_pred'].astype(np.int64)
            assert (pred[gt_id == 0] == 0).mean() > 0.95, (claim, t)                    # the road stays unclaimed
            for k in (1, 2, 3):                                                         # token k - 1, ID k
                assert (pred[gt_id == k] == k).mean() > 0.9, (claim, t, k)
            assert (pred == 4).sum() <= 1, (claim, t)                                   # the duplicate
            was_road = low[t][loc].numpy()
            assert (pred[was_road] == 1).mean() > 0.8 and (r['sem_pred'][was_road] == CAR).mean() > 0.8, (claim, t)
    head.test_cfg.update(claim='learned_sum', things=True)  # only the voxels the refiner calls a thing
    results = [dict(occ_loc=occ[t].nonzero().numpy().astype(np.int16),
                    sem_pred=seen[t][occ[t]].numpy().astype(np.uint8)) for t in range(4)]
    with torch.no_grad():
        res = head._claim(outs, results, feat[0], box[0], fut[0], logits[0])
    for t, r in enumerate(res):
        loc = tuple(torch.as_tensor(r['occ_loc'].astype(np.int64)).T)
        gt_id, pred, was_road = insts[t][loc].numpy(), r['inst_pred'].astype(np.int64), low[t][loc].numpy()
        assert (pred[was_road] == 0).all() and (r['sem_pred'][was_road] != CAR).all(), t   # left to the refiner
        for k in (1, 2, 3):
            assert (pred[(gt_id == k) & ~was_road] == k).mean() > 0.9, (t, k)


# ---------------------------------------------------------------- design 4: shape tokens
def shape_head(**kw):
    cfg = dict(num_queries=8, embed_dims=C, num_layers=1, num_groups=G, num_points=P, num_frames=T,
               anchor_attention=False, masks=True, grid=GRID, pc_range=PC, bev_dims=8, num_freqs=0, mask_points=96,
               shape=True, paint_points=96)
    cfg.update(kw)
    head = ObjectTokenHead(**cfg)
    head.init_weights()
    return head


def hollow_scene(cars, T=4):
    """Road and cars that are 4 x 4 x 2 voxel blocks without their 2 x 2 x 2 core, standing still while the ego drives
    0.8 m per frame along x. The refiner sees only each car's near half (x below its middle). Returns the labels, the
    IDs, the refined occupancy, fut2cur and the box rows per frame; cars: (x0, y0) voxel corners at 0 s."""
    sems, insts, seen, frames = [], [], [], []
    lo = torch.tensor(PC[:3])
    for t in range(T):
        sem = torch.full(GRID, FREE, dtype=torch.long)
        inst = torch.zeros(GRID, dtype=torch.long)
        occ = torch.zeros(GRID, dtype=torch.bool)
        sem[:, :, 0], occ[:, :, 0] = ROAD, True
        boxes = []
        for k, (x0, y0) in enumerate(cars, 1):
            x = x0 - 2 * t
            block = torch.zeros(GRID, dtype=torch.bool)
            block[x:x + 4, y0:y0 + 4, 1:3] = True
            xyz = lo + (torch.nonzero(block).float() + 0.5) * 0.4
            boxes.append((*xyz.mean(0).tolist(), 1.6, 1.6, 0.8, 0, 0, 0, CAR, k, 10))
            block[x + 1:x + 3, y0 + 1:y0 + 3, 1:3] = False                 # the hollow core
            sem[block], inst[block] = CAR, k
            near = block.clone()
            near[x + 2:] = False
            occ |= near
        sems.append(sem)
        insts.append(inst)
        seen.append(occ)
        frames.append(rows(*boxes))
    fut2cur = [torch.tensor([[1.0, 0, 0, DX * t], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])[None] for t in range(T)]
    return torch.stack(sems), torch.stack(insts), torch.stack(seen), fut2cur, frames


def shape_inputs(sems, insts, seen, fut2cur, frames):
    """The decoder's outputs for a hollow scene with its true boxes on tokens 0 and 1 (6 more far away), and the
    refiner's: the labels' classes where it sees a voxel."""
    gt = box_targets(torch.tensor(frames[0]))
    n = len(gt)
    box = torch.cat([gt, torch.tensor([[40.0, 40, 0, 0, 0, 0, 0, 1, 0, 0]]).repeat(8 - n, 1)])[None]
    logits = torch.full((1, 8, 10), -10.0)
    logits[0, :n, CAR - 1] = 10.0
    fut = torch.zeros(1, 8, 3, 6)
    fut[..., 4], fut[..., 5] = 1.0, -10.0
    for s in range(1, 4):                                    # the true future centres, in the current ego frame
        c = torch.tensor(frames[s][:, :3]) + torch.tensor([DX * s, 0, 0])
        fut[0, :n, s - 1, :3], fut[0, :n, s - 1, 5] = c - gt[:, :3], 10.0
    cls = torch.where(seen, sems, torch.full_like(sems, FREE)).clamp(max=16)
    refined = dict(bev=torch.zeros(4, 8, *GRID[:2]), occ=seen.float(), occupied=seen,
                   cls=torch.nn.functional.one_hot(cls, 17).permute(0, 4, 1, 2, 3).float())
    outs = dict(gt_boxes=[frames], fut2cur=fut2cur, refined=refined, mask_camera=torch.ones(4, *GRID, dtype=torch.bool))
    results = [dict(occ_loc=seen[t].nonzero().numpy().astype(np.int16), sem_pred=sems[t][seen[t]].numpy().astype(np.uint8),
                    sem_pred_trunk=sems[t][seen[t]].numpy().astype(np.uint8)) for t in range(4)]
    return box, logits, fut, outs, results


def test_shape_term_is_zero_at_the_start_reads_the_box_frame_and_ends_at_its_reach():
    """A shape head starts with the masks of a head without the term. With the token's code set to ones and the
    position's code to the first box coordinate, mapped from [-reach, reach] to [0, 1], the term at a point is
    sqrt(S) * that value: for a box 4 m long turned a quarter, a point 2 m along its heading lies on its front face
    (1 box unit of 1.5), one 1 m to its left on its side face, and one 4 m ahead is beyond the reach."""
    from models.panoptic.object_token_head import box_frame
    torch.manual_seed(0)
    head = shape_head()
    box = box_targets(torch.tensor(rows((1, 2, 0.5, 2, 4, 1.5, math.pi / 2, 0, 0, CAR, 1, 10))))
    emb, vox = torch.randn(1, C), torch.randn(5, C)
    xyz = torch.tensor([[1.0, 2, 0.5], [1, 4, 0.5], [0, 2, 0.5], [1, 6, 0.5], [1, 2, 0.5]])
    plain = head._mask_logits(emb, box, vox, xyz)
    head.shape = False
    assert torch.equal(plain, head._mask_logits(emb, box, vox, xyz))
    S = head.shape_dims
    torch.nn.init.ones_(head.shape_tok.bias)

    class FirstCoordinate(torch.nn.Module):
        def forward(self, code):
            return code[..., :1].expand(*code.shape[:-1], S)

    head.shape_pos = FirstCoordinate()
    local, half = box_frame(box, xyz[None])
    term = head._shape(emb, local, half)[0]
    expected = [0.5, (1 / 1.5 + 1) / 2, 0.5, 0.0, 0.5]       # centre, front face, left side (x' = 0), beyond, centre
    assert torch.allclose(term, math.sqrt(S) * torch.tensor(expected), atol=1e-5)


def test_paint_candidates_are_the_voxels_of_the_grown_box_the_frame_does_not_list():
    """Every voxel whose centre lies in the box grown by paint_reach is a candidate (listed before, or appended as
    free), nothing further than a voxel's half diagonal from the grown box is appended, and no voxel is listed twice."""
    from models.panoptic.object_token_head import box_frame
    head = shape_head()
    box = box_targets(torch.tensor(rows((0.3, -0.5, -0.3, 1.2, 2.6, 0.9, 0.5, 0, 0, CAR, 1, 10))))
    idx = torch.stack(torch.meshgrid(*[torch.arange(n) for n in GRID], indexing='ij'), -1).view(-1, 3)
    local, half = box_frame(box, head._centres_of(idx)[None])
    over = (local[0].abs() - half[0] - head.paint_reach).clamp(min=0).norm(dim=-1)        # metres beyond the grown box
    inside = idx[over == 0]
    assert len(inside) > 40
    listed = inside[::3]
    res = dict(occ_loc=listed.numpy().astype(np.int16), sem_pred=np.full(len(listed), CAR, np.uint8),
               sem_pred_trunk=np.full(len(listed), CAR, np.uint8))
    assert head._paint_candidates(res, box) == len(listed)
    loc = [tuple(v) for v in res['occ_loc'].tolist()]
    assert len(set(loc)) == len(loc) and {tuple(v) for v in inside.tolist()} <= set(loc)
    added = torch.as_tensor(res['occ_loc'][len(listed):].astype(np.int64))
    assert float(over[(added[:, 0] * GRID[1] + added[:, 1]) * GRID[2] + added[:, 2]].max()) < 0.2 * math.sqrt(3) + 1e-4
    assert (res['sem_pred'][len(listed):] == FREE).all() and (res['sem_pred_trunk'][len(listed):] == FREE).all()
    assert len(res['sem_pred']) == len(res['sem_pred_trunk']) == len(loc)


def test_shape_tokens_complete_what_the_refiner_misses_on_a_scene_they_did_not_train_on(tmp_path):
    """Design 4 end to end on toys. The refiner sees the near half of each hollow car. The masks train on three scenes
    with one feature for every car token, so the shape lives in the box frame. On a fourth scene with the cars
    elsewhere, painting gives each car's ID to its labelled voxels, the unseen half included, in every frame, leaves the
    hollow core and the road alone, and adds the painted voxels to the output as cars. Without painting, the same head
    covers only the half the refiner sees. A token unsure of its box (quality below paint_thr) does not paint. The
    painted output survives infer_sweep's file format."""
    import sys
    sys.path.insert(0, 'tools/panoptic')
    from eval_panoptic import preds_from_file
    from infer_sweep import save_sample

    torch.manual_seed(0)
    head = shape_head(test_cfg=dict(score_thr=0.3, paint=True))
    shared = torch.nn.Parameter(torch.randn(1, 1, C))
    train = [hollow_scene(cars) for cars in ([(8, 2), (14, 10)], [(10, 16), (18, 7)], [(12, 4), (9, 12)])]
    params = [p for n, p in head.named_parameters() if n.startswith(('voxel_embed', 'mask_', 'frame_embed', 'shape_'))]
    opt = torch.optim.Adam(params + [shared], lr=5e-3)
    for i in range(450):
        sems, insts, seen, fut2cur, frames = train[i % 3]
        box, logits, fut, outs, _ = shape_inputs(sems, insts, seen, fut2cur, frames)
        head._decode = lambda outs: ([logits], [box], shared.expand(1, 8, C))
        head._future = lambda f, outs: fut
        losses = head.loss(outs, None, insts, steps=[0, 2, 4, 6])
        opt.zero_grad()
        (losses['loss_obj_mask'] + losses['loss_obj_dice']).backward()
        opt.step()

    sems, insts, seen, fut2cur, frames = hollow_scene([(16, 16), (11, 8)])           # not among the training scenes
    box, logits, fut, outs, _ = shape_inputs(sems, insts, seen, fut2cur, frames)
    feat = shared.detach()[0].expand(8, C)

    def claim(paint, quality=None):
        head.test_cfg['paint'] = paint
        results = shape_inputs(sems, insts, seen, fut2cur, frames)[4]
        with torch.no_grad():
            return head._claim(outs, results, feat, box[0], fut[0], logits[0], quality)

    def share(res, t, k, where):
        """The share of car k's voxels in `where` [X, Y, Z] that carry its ID in frame t's result."""
        ids = torch.zeros(GRID, dtype=torch.long)
        ids[tuple(torch.as_tensor(res[t]['occ_loc'].astype(np.int64)).T)] = torch.as_tensor(res[t]['inst_pred'].astype(np.int64))
        m = (insts[t] == k) & where
        return float((ids[m] == k).float().mean())

    painted, plain = claim(True), claim(False)
    everywhere = torch.ones(GRID, dtype=torch.bool)
    for t in range(4):
        r = painted[t]
        loc = torch.as_tensor(r['occ_loc'].astype(np.int64))
        assert len({tuple(v) for v in loc.tolist()}) == len(loc) == len(r['sem_pred']) == len(r['inst_pred'])
        ids, sem = torch.as_tensor(r['inst_pred'].astype(np.int64)), torch.as_tensor(r['sem_pred'].astype(np.int64))
        true = insts[t][tuple(loc.T)]
        for k in (1, 2):
            assert share(painted, t, k, everywhere) > 0.9, (t, k)                  # the whole car
            assert share(painted, t, k, ~seen[t]) > 0.85, (t, k)                   # its unseen half
            assert share(plain, t, k, ~seen[t]) == 0 and share(plain, t, k, seen[t]) > 0.9, (t, k)
        assert (ids[true == 0] > 0).float().mean() < 0.03, t                       # the core and the road stay free
        assert (sem[ids > 0] == CAR).all() and (sem[(ids == 0) & (true == 0)] != CAR).all(), t
        assert (r['sem_pred_trunk'][~seen[t][tuple(loc.T)].numpy()] == FREE).all(), t   # free in the trunk's forecast

    unsure = claim(True, quality=torch.tensor([0.9, 0.4] + [0.9] * 6))      # kept (0.4 >= score_thr), below paint_thr
    for t in range(4):
        assert share(unsure, t, 1, ~seen[t]) > 0.85 and share(unsure, t, 2, ~seen[t]) == 0, t
        assert share(unsure, t, 2, seen[t]) > 0.9, t                               # it still claims what the refiner sees

    save_sample(str(tmp_path), 'tok', painted)
    for t, (sem, inst, _) in enumerate(preds_from_file(str(tmp_path / 'tok.npz'), [0, 1, 2, 3], GRID)):
        loc = tuple(torch.as_tensor(painted[t]['occ_loc'].astype(np.int64)).T)
        assert np.array_equal(sem[loc], painted[t]['sem_pred']) and np.array_equal(inst[loc], painted[t]['inst_pred'])
        assert (inst > 0).sum() == (painted[t]['inst_pred'] > 0).sum()


def test_quality_trains_on_the_centre_error_and_scales_the_score():
    """The quality head (Sparse4D v3's centerness): a matched token's target is exp(-its centre error). With the head's
    output fixed at a logit of 1, a token on its box (target 1) and one 1 m off (target 1 / e) give the mean of their
    cross-entropies, and predict's scores are the class scores times sigmoid(1)."""
    head = small_head(quality_weight=1.0)
    torch.nn.init.zeros_(head.quality[-1].weight)
    torch.nn.init.constant_(head.quality[-1].bias, 1.0)
    f0 = rows((10, 0, 0.5, 2, 4, 1.5, 0, 5, 0, CAR, 1, 30), (-5, 8, 0.4, 0.7, 0.7, 1.8, 1.0, 0, 1, PED, 2, 12))
    gt = box_targets(torch.tensor(f0))
    box = torch.randn(1, 16, 10) + 30
    box[0, 3], box[0, 9] = gt[0], gt[1]
    box[0, 9, 1] += 1.0                                                              # the pedestrian's token, 1 m off
    cls = torch.full((1, 16, 10), -10.0)
    cls[0, 3, CAR - 1], cls[0, 9, PED - 1] = 10.0, 10.0
    head._decode = lambda outs: ([cls, cls], [box, box], torch.zeros(1, 16, C))
    losses = head.loss(toy_outs([f0] * 4), None, None, steps=[0, 2, 4, 6])
    p = 1 / (1 + math.exp(-1.0))
    bce = lambda y: -(y * math.log(p) + (1 - y) * math.log(1 - p))
    assert abs(float(losses['loss_obj_quality']) - (bce(1.0) + bce(math.exp(-1.0))) / 2) < 1e-5
    head.eval()
    ob = head.predict(toy_outs([f0] * 4), [dict(sem_pred=np.zeros(3, np.uint8))], steps=[0, 2, 4, 6])[0]['obj_boxes']
    assert np.allclose(np.sort(ob['scores'])[-2:], p / (1 + math.exp(-10.0)), atol=1e-5)
    assert set(ob['tokens'][:2].tolist()) == {3, 9}


# ---------------------------------------------------------------------- design 5: forecast-following tokens
def test_follow_lattice_reads_the_maps_at_the_cell_centres_of_the_grown_box():
    """_roi on maps that hold each column's own x and y: a box at (1.0, -0.6) heading 0.5 rad, 0.8 m wide and 1.6 m
    long, grown by 1 m per side, is 3.6 m x 2.8 m; its 4 x 4 lattice sits at -1.35, -0.45, 0.45 and 1.35 m along the
    length and -1.05, -0.35, 0.35 and 1.05 m across, the length first. The values read are those points' coordinates
    (bilinear sampling is exact on a linear map). A box outside the grid reads zeros."""
    head = shape_head(follow_reach=(1.0,), follow_grid=4)
    cx = torch.tensor(PC[0]) + (torch.arange(GRID[0]).float() + 0.5) * 0.4
    maps = torch.stack([cx[:, None].expand(GRID[:2]), cx[None, :].expand(GRID[:2])])       # x of a column, y of a column
    yaw = 0.5
    box = box_targets(torch.tensor(rows((1.0, -0.6, 0.1, 0.8, 1.6, 0.7, yaw, 0, 0, CAR, 1, 10),
                                        (40, 40, 0, 2, 4, 1.5, 0, 0, 0, CAR, 2, 10))))
    roi = head._roi(maps, box, 1.0)
    assert roi.shape == (2, 16, 2)
    along, across = [-1.35, -0.45, 0.45, 1.35], [-1.05, -0.35, 0.35, 1.05]
    for i, a in enumerate(along):
        for j, w in enumerate(across):
            x = 1.0 + a * math.cos(yaw) - w * math.sin(yaw)
            y = -0.6 + a * math.sin(yaw) + w * math.cos(yaw)
            assert torch.allclose(roi[0, i * 4 + j], torch.tensor([x, y]), atol=1e-4), (i, j)
    assert (roi[1] == 0).all()


def follow_inputs():
    """Tokens 0 and 1 of 8 in the grid, the others far outside: per frame s their boxes in the current ego frame drift
    by (0.4, 0.2) s metres, and the ego drives 0.8 m per frame along x. The refiner's first two BEV channels of frame
    s hold each column's x + 100 s and its y."""
    gt = box_targets(torch.tensor(rows((1.0, -0.6, 0.1, 0.8, 1.6, 0.7, math.pi / 2, 0, 0, CAR, 1, 10),
                                       (-1.5, 1.0, 0.1, 0.8, 0.8, 0.7, 0.0, 0, 0, PED, 2, 10))))
    box = torch.cat([gt, torch.tensor([[40.0, 40, 0, 0, 0, 0, 0, 1, 0, 0]]).repeat(6, 1)])
    frames = box[:, None].repeat(1, 4, 1)
    frames[:, :, 0] += 0.4 * torch.arange(4.0)
    frames[:, :, 1] += 0.2 * torch.arange(4.0)
    cx = torch.tensor(PC[0]) + (torch.arange(GRID[0]).float() + 0.5) * 0.4
    bev = torch.zeros(4, 8, *GRID[:2])
    for s in range(4):
        bev[s, 0], bev[s, 1] = cx[:, None] + 100 * s, cx[None, :]
    free = torch.nn.functional.one_hot(torch.full(GRID, 16), 17).permute(3, 0, 1, 2).float()
    refined = dict(bev=bev, occ=torch.zeros(4, *GRID), cls=free[None].repeat(4, 1, 1, 1, 1),
                   occupied=torch.zeros(4, *GRID, dtype=torch.bool))
    fut2cur = [torch.tensor([[1.0, 0, 0, DX * t], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])[None] for t in range(4)]
    return frames[None], dict(refined=refined, fut2cur=fut2cur)


def test_following_reads_each_frames_forecast_in_that_frames_ego_frame_and_moves_the_box_along_its_own_axes():
    """_follow with a layer that records what it is given and answers a fixed correction (1 m along the length, 0.5 m
    across, 0.2 m up, 0.1 rad). Token 0 heads along y (90 degrees), so in frame s its lattice centre is its current-frame
    centre moved back by the ego's 0.8 s metres along x, and the values read there carry that frame's code (+ 100 s):
    the frame's own forecast, in the frame's own coordinates. The correction moves its centre by (-0.5, 1.0, 0.2) and
    turns it by 0.1 rad in every frame; the per-frame features are the token's plus the frame's embedding."""
    from models.panoptic.object_token_head import FollowLayer

    head = shape_head(follow_reach=(1.0,), follow_grid=4)
    frames, outs = follow_inputs()
    delta = torch.tensor([1.0, 0.5, 0.2, 0.1])

    class Recorder(torch.nn.Module):
        def forward(self, h, roi):
            self.h, self.roi = h, roi
            return torch.zeros_like(h), delta.expand(*h.shape[:-1], 4)

    assert isinstance(head.follow_layers[0], FollowLayer)
    head.follow_layers[0] = rec = Recorder()
    feat = torch.randn(1, 8, C)
    (moved,), tok = head._follow(outs, feat, frames)
    assert rec.roi.shape == (1, 8, 4, 16, 8 + 10 + 1)
    along, across = [-1.35, -0.45, 0.45, 1.35], [-1.05, -0.35, 0.35, 1.05]
    for s in range(4):
        cx, cy = 1.0 + 0.4 * s - DX * s, -0.6 + 0.2 * s                           # token 0's centre in frame s
        for i, a in enumerate(along):
            for j, w in enumerate(across):
                want = torch.tensor([cx - w + 100 * s, cy + a])                   # heading along y
                assert torch.allclose(rec.roi[0, 0, s, i * 4 + j, :2], want, atol=1e-3), (s, i, j)
        assert torch.allclose(moved[0, 0, s, :3], frames[0, 0, s, :3] + torch.tensor([-0.5, 1.0, 0.2]), atol=1e-5)
        assert abs(math.atan2(moved[0, 0, s, 6], moved[0, 0, s, 7]) - (math.pi / 2 + 0.1)) < 1e-5
        assert torch.allclose(moved[0, 1, s, :3], frames[0, 1, s, :3] + torch.tensor([1.0, 0.5, 0.2]), atol=1e-5)
    assert (rec.roi[0, 2:] == 0).all()                                             # the tokens outside the grid
    assert torch.equal(moved[..., 3:6], frames[..., 3:6]) and torch.equal(moved[..., 8:], frames[..., 8:])
    assert torch.allclose(tok, feat[:, :, None] + head.frame_embed.weight) and torch.allclose(rec.h, tok)


def test_a_tokens_correction_reads_only_its_own_lattice():
    """With the real layers (their zero-initialised outputs set at random), moving token 1's boxes changes token 1's
    corrected boxes and features and leaves token 0's exactly as they were, in both layers."""
    torch.manual_seed(0)
    head = shape_head(follow_reach=(1.0, 0.5), follow_grid=4)
    for layer in head.follow_layers:
        torch.nn.init.normal_(layer.reg[-1].weight, std=0.1)
        torch.nn.init.normal_(layer.out.weight, std=0.1)
    frames, outs = follow_inputs()
    feat = torch.randn(1, 8, C)
    other = frames.clone()
    other[0, 1, :, :2] += torch.tensor([0.7, -1.1])
    with torch.no_grad():
        a, tok_a = head._follow(outs, feat, frames)
        b, tok_b = head._follow(outs, feat, other)
    for fa, fb in zip(a, b):
        assert torch.equal(fa[0, 0], fb[0, 0])
        assert not torch.allclose(fa[0, 1] - frames[0, 1], fb[0, 1] - other[0, 1], atol=1e-4)
    assert not torch.allclose(a[0][0, 0], frames[0, 0], atol=1e-4)                # the layers do correct
    assert torch.equal(tok_a[0, 0], tok_b[0, 0]) and not torch.allclose(tok_a[0, 1], tok_b[0, 1], atol=1e-4)


def test_a_head_gains_following_layers_without_changing_what_it_decodes():
    """The following layers start at zero: a shape head's weights loaded into a head with the layers give the same
    boxes, scores, voxels, classes and IDs (painting and quality on), and the boxes it saves as raw are the ones it
    saves as corrected."""
    torch.manual_seed(0)
    cfg = dict(quality_weight=1.0, test_cfg=dict(score_thr=0.3, paint=True, paint_thr=0.0))
    plain, follow = shape_head(**cfg), shape_head(follow_reach=(1.5, 0.75), **cfg)
    for p in plain.parameters():                                                   # no zero-initialised part
        torch.nn.init.normal_(p, std=0.3)
    missing, unexpected = follow.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all(k.startswith('follow_layers.') for k in missing) and missing
    sems, insts, seen, fut2cur, frames = hollow_scene([(16, 16), (11, 8)])
    feat = torch.randn(1, 8, C)
    out = []
    for head in (plain, follow):
        box, logits, fut, outs, results = shape_inputs(sems, insts, seen, fut2cur, frames)
        head._decode = lambda outs: ([logits], [box], feat)
        head._future = lambda f, outs: fut
        head.eval()
        out.append(head.predict(outs, results, steps=[0, 2, 4, 6]))
    a, b = out
    assert sum(int((r['inst_pred'] > 0).sum()) for r in a) > 0                     # the comparison is not empty
    for ra, rb in zip(a, b):
        for key in ('occ_loc', 'sem_pred', 'inst_pred'):
            assert np.array_equal(ra[key], rb[key]), key
    for key, v in a[0]['obj_boxes'].items():
        assert np.allclose(v, b[0]['obj_boxes'][key], atol=1e-5), key
    for key in ('centres', 'yaw', 'future_centres', 'future_yaw'):
        assert np.allclose(b[0]['obj_boxes']['raw_' + key], b[0]['obj_boxes'][key], atol=1e-5), key


BIG, BIG_PC = (48, 48, 4), (-9.6, -9.6, -1.0, 9.6, 9.6, 0.6)


def random_scene(rng, noise=0.8):
    """Two cars and a pedestrian at random places and headings in a 19.2 m grid, rasterised (a voxel belongs to the box
    that holds its centre), as the refiner's forecast of 4 frames (the ego stands still); tokens on them whose boxes
    are off by up to `noise` metres in x and in y, independently per frame; and their targets and matches."""
    from models.panoptic.object_token_head import box_frame

    r = [(*rng.uniform(-6, 6, 2), -0.2, w, l, 0.8, rng.uniform(-math.pi, math.pi), 0, 0, c, k, 10)
         for k, (w, l, c) in enumerate(((1.8, 4.2, CAR), (2.0, 4.6, CAR), (0.8, 0.8, PED)), 1)]
    r = torch.tensor(rows(*r))
    gt = box_targets(r)
    lo = torch.tensor(BIG_PC[:3])
    idx = torch.stack(torch.meshgrid(*[torch.arange(g) for g in BIG], indexing='ij'), -1).view(-1, 3)
    local, half = box_frame(gt, (lo + (idx.float() + 0.5) * 0.4)[None])
    sem = torch.full((len(idx),), FREE)
    for k in range(3):
        sem[(local[k].abs() <= half[k]).all(-1)] = int(r[k, 9])
    sem = sem.view(BIG)
    occ = (sem != FREE)[None].repeat(4, 1, 1, 1)
    cls = torch.nn.functional.one_hot(sem.clamp(max=16), 17).permute(3, 0, 1, 2).float()[None].repeat(4, 1, 1, 1, 1)
    refined = dict(bev=torch.zeros(4, 8, *BIG[:2]), occ=occ.float(), occupied=occ, cls=cls)
    frames = gt[None, :, None].repeat(1, 1, 4, 1)
    frames[..., :2] += torch.as_tensor(rng.uniform(-noise, noise, (1, 3, 4, 2)), dtype=torch.float)
    fut = torch.zeros(3, 3, 6)
    fut[..., 3:5], fut[..., 5] = gt[:, None, 6:8], 1.0
    outs = dict(refined=refined, fut2cur=[torch.eye(4)[None]] * 4)
    return outs, frames, [(gt, r[:, 9].long() - 1, fut, r[:, 10].long())], [(torch.arange(3), torch.arange(3))], gt


def test_following_layers_pull_boxes_onto_the_forecast_objects_of_scenes_they_did_not_train_on():
    """Design 5's mechanism on toys: boxes up to 0.8 m off in x and y (0.6 m from their objects' centres on average)
    are trained towards the true boxes on random scenes, a new one every step, from the forecast's columns alone (the
    token features are zero). On 30 scenes drawn afterwards, the second layer's boxes are within 0.2 m of the centres on
    average, for the cars and for the pedestrian, and closer than the first layer's."""
    torch.manual_seed(0)
    head = ObjectTokenHead(num_queries=3, embed_dims=C, num_layers=1, num_groups=G, num_points=P, num_frames=T,
                           anchor_attention=False, masks=True, grid=BIG, pc_range=BIG_PC, bev_dims=8, num_freqs=0,
                           follow_reach=(1.5, 0.75))
    head.init_weights()
    opt = torch.optim.Adam(head.follow_layers.parameters(), lr=2e-3)
    rng = np.random.default_rng(0)
    feat = torch.zeros(1, 3, C)
    for _ in range(300):
        loss = 0
        for _ in range(4):
            outs, frames, targets, matches, _ = random_scene(rng)
            loss = loss + sum(head._follow_loss(head._follow(outs, feat, frames)[0], matches, targets).values())
        opt.zero_grad()
        loss.backward()
        opt.step()
    rng = np.random.default_rng(12345)
    err = [[], [], []]                                                           # before, layer 1, layer 2: [3, 4] each
    with torch.no_grad():
        for _ in range(30):
            outs, frames, targets, matches, gt = random_scene(rng)
            for k, f in enumerate([frames] + head._follow(outs, feat, frames)[0]):
                err[k].append((f[0, ..., :2] - gt[:, None, :2]).norm(dim=-1))
    before, first, second = (torch.stack(e) for e in err)
    assert 0.5 < float(before.mean()) < 0.7
    cars, ped = float(second[:, :2].mean()), float(second[:, 2].mean())
    assert cars < 0.2 and ped < 0.2, (cars, ped)
    assert float(second.mean()) < float(first.mean()) < 0.5 * float(before.mean())


def test_follow_loss_is_the_mean_centre_and_heading_error_over_the_frames_an_object_is_in():
    """Hand-computed: one matched token, two frames with the object (0 s and 1 s; it has left at 2 s and 3 s). Its
    boxes are 0.3 m off in x at 0 s and (0.1, -0.2, 0.05) m off at 1 s with the true headings: (0.3 + 0.35) / 2 = 0.325
    at weight 1. The frames without the object count nothing, however far the box is."""
    head = shape_head(follow_reach=(1.0,), follow_weight=1.0)
    gt = box_targets(torch.tensor(rows((1.0, -0.6, 0.1, 0.8, 1.6, 0.7, 0.3, 0, 0, CAR, 1, 10))))
    fut = torch.zeros(1, 3, 6)
    fut[0, 0] = torch.tensor([0.5, 0.0, 0.0, math.sin(0.3), math.cos(0.3), 1.0])
    frames = torch.zeros(1, 8, 4, 10)
    frames[0, 5] = gt[0]
    frames[0, 5, 0, 0] += 0.3
    frames[0, 5, 1, :3] += torch.tensor([0.5 + 0.1, -0.2, 0.05])
    frames[0, 5, 2:, :3] += 7.0
    losses = head._follow_loss([frames], [(torch.tensor([5]), torch.tensor([0]))], [(gt, None, fut, None)])
    assert set(losses) == {'loss_obj_follow'} and abs(float(losses['loss_obj_follow']) - 0.325) < 1e-5


def test_each_following_layer_starts_from_the_boxes_of_the_one_before():
    """Two layers that answer fixed corrections: (1, 0.5, 0.2) m and 0.1 rad, then 0.3 m along the length. The second
    layer's lattice is centred on the first layer's box (the mean of the x and y it reads is that box's centre in the
    frame, on maps that hold each column's coordinates), and its 0.3 m go along the heading the first layer turned
    the box to (90 degrees + 0.1 rad)."""
    head = shape_head(follow_reach=(1.0, 0.5), follow_grid=4)
    frames, outs = follow_inputs()

    class Fixed(torch.nn.Module):
        def __init__(self, delta):
            super().__init__()
            self.delta = torch.tensor(delta)

        def forward(self, h, roi):
            self.roi = roi
            return torch.zeros_like(h), self.delta.expand(*h.shape[:-1], 4)

    head.follow_layers[0], head.follow_layers[1] = Fixed([1.0, 0.5, 0.2, 0.1]), Fixed([0.3, 0.0, 0.0, 0.0])
    (first, second), _ = head._follow(outs, torch.zeros(1, 8, C), frames)
    yaw = math.pi / 2 + 0.1
    for s in range(4):
        cx, cy = 1.0 + 0.4 * s - 0.5, -0.6 + 0.2 * s + 1.0                        # the first layer's box, current frame
        assert torch.allclose(first[0, 0, s, :2], torch.tensor([cx, cy]), atol=1e-5)
        seen = head.follow_layers[1].roi[0, 0, s, :, :2].mean(0)
        assert torch.allclose(seen, torch.tensor([cx - DX * s + 100 * s, cy]), atol=1e-3), s
        want = torch.tensor([cx + 0.3 * math.cos(yaw), cy + 0.3 * math.sin(yaw)])
        assert torch.allclose(second[0, 0, s, :2], want, atol=1e-5), s


def test_the_losses_read_the_corrected_boxes():
    """head.loss with a following layer on a hollow scene whose two car tokens sit 0.3 m ahead of their cars in every
    frame. At the start the layer corrects nothing: its loss is 0.3 m at weight 0.5, and the quality target is
    exp(-0.3). With the layer's answer set to 0.3 m back along the length, its loss is 0 and the quality target is 1:
    the quality (and the masks' boxes) follow the corrected boxes, not the decoder's. The logged centre errors at 0 s
    (obj_err0_decoder, obj_err0_followed) are 0.3 m before and after at the start, then 0.3 m and 0."""
    torch.manual_seed(0)
    head = shape_head(quality_weight=1.0, follow_reach=(1.0,))
    torch.nn.init.zeros_(head.quality[-1].weight)
    torch.nn.init.constant_(head.quality[-1].bias, 1.0)
    sems, insts, seen, fut2cur, frames = hollow_scene([(16, 16), (11, 8)])
    box, logits, fut, outs, _ = shape_inputs(sems, insts, seen, fut2cur, frames)
    box[0, :2, 0] += 0.3
    head._decode = lambda outs: ([logits], [box], torch.zeros(1, 8, C))
    head._future = lambda f, outs: fut
    p = 1 / (1 + math.exp(-1.0))
    bce = lambda y: -(y * math.log(p) + (1 - y) * math.log(1 - p))
    losses = head.loss(outs, None, insts, steps=[0, 2, 4, 6])
    assert abs(float(losses['loss_obj_follow']) - 0.5 * 0.3) < 1e-5
    assert abs(float(losses['loss_obj_quality']) - bce(math.exp(-0.3))) < 1e-5
    assert all(torch.isfinite(v) for v in losses.values())
    assert abs(float(losses['obj_err0_decoder']) - 0.3) < 1e-5 and abs(float(losses['obj_err0_followed']) - 0.3) < 1e-5
    with torch.no_grad():
        head.follow_layers[0].reg[-1].bias[0] = -0.3
    losses = head.loss(outs, None, insts, steps=[0, 2, 4, 6])
    assert float(losses['loss_obj_follow']) < 1e-5 and abs(float(losses['loss_obj_quality']) - bce(1.0)) < 1e-5
    assert abs(float(losses['obj_err0_decoder']) - 0.3) < 1e-5 and float(losses['obj_err0_followed']) < 1e-5
    assert not losses['obj_err0_followed'].requires_grad                           # logged only
    sum(v for k, v in losses.items() if 'loss' in k).backward()
    assert float(head.follow_layers[0].reg[-1].weight.grad.abs().sum()) > 0       # trained by its own loss
    assert float(head.follow_layers[0].out.weight.grad.abs().sum()) > 0           # and by the masks, through the features


def test_box_paint_adds_the_objects_no_token_holds_completes_small_ones_and_agrees_with_the_baseline_tool(tmp_path):
    """test_cfg box_paint (the hand rule of 10 Nov) on the full grid, the ego driving 0.8 m per frame. The refiner
    lists a road layer, the rear half of car A and the lower half of a pedestrian, and their tokens claim those (a
    stubbed mask: a token's own box). After box_paint(score 0.5, complete_below 4 m^3, grow 0.2 m):
      car A (token 0, 0.9, 13 m^3)   keeps exactly its claimed voxels: its ID is in the frame and it is not small;
      the pedestrian (token 1, 0.6)  holds every voxel centre in its box grown by 0.2 m, the road ones included;
      car B (token 2, 0.7)           had no listed voxel and is painted whole, as free voxels that join the output
                                     (free in the trunk's forecast), while it exists (not at 3 s);
      car C (token 3, 0.4)           scores below 0.5 and paints nothing.
    The same output comes from tools/panoptic/baselines.py's paint rule on the saved claims and boxes, which is what
    scored the rule on val: two implementations of it agree voxel for voxel, in every frame."""
    import sys
    sys.path.insert(0, 'tools/panoptic')
    from baselines import detector_boxes
    from infer_sweep import save_sample
    from models.panoptic.object_token_head import box_frame

    full, lo = (200, 200, 16), torch.tensor([-40.0, -40.0, -1.0])
    head = ObjectTokenHead(num_queries=8, embed_dims=C, num_layers=1, num_groups=G, num_points=P, num_frames=T,
                           anchor_attention=False, masks=True, bev_dims=8, num_freqs=0,
                           test_cfg=dict(score_thr=0.3, claim='thing', rank='mask'))
    head.init_weights()
    r = rows((10.0, 2.0, 0.5, 2.0, 4.4, 1.5, 0.4, 0, 0, CAR, 1, 10), (-6.0, 3.0, 0.4, 0.7, 0.7, 1.7, 1.0, 0, 0, PED, 2, 10),
             (-12.0, -8.0, 0.5, 1.9, 4.2, 1.5, -1.2, 0, 0, CAR, 3, 10),
             (20.0, -10.0, 0.5, 1.9, 4.2, 1.5, 0.2, 0, 0, CAR, 4, 10))
    box = torch.cat([box_targets(torch.tensor(r)), torch.tensor([[60.0, 60, 0, 0, 0, 0, 0, 1, 0, 0]]).repeat(4, 1)])
    logits = torch.full((8, 10), -10.0)
    for k, (c, p) in enumerate(((CAR, 0.9), (PED, 0.6), (CAR, 0.7), (CAR, 0.4))):
        logits[k, c - 1] = math.log(p / (1 - p))
    fut = torch.zeros(8, 3, 6)
    fut[:, :, 3:5], fut[:, :, 5] = box[:, None, 6:8], 10.0
    fut[2, 2, 5] = -10.0                                                              # car B has left at 3 s
    fut2cur = [torch.tensor([[1.0, 0, 0, DX * t], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])[None] for t in range(4)]
    idx = torch.stack(torch.meshgrid(*[torch.arange(n) for n in full], indexing='ij'), -1).view(-1, 3)
    xyz = lo + (idx.float() + 0.5) * 0.4

    def in_frame(t, grow=0.0):
        """Per token: its box's coordinates of every voxel centre of frame t [8, V, 3] and which lie in it grown."""
        moved = box.clone()
        moved[:, 0] -= DX * t
        local, half = box_frame(moved, xyz[None])
        return local, (local.abs() <= half + grow).all(-1)

    def listing():
        out = []
        for t in range(4):
            local, inside = in_frame(t)
            sem = torch.full((len(idx),), FREE)
            sem[(idx[:, 2] == 1) & (xyz[:, :2].abs() < 16).all(1)] = ROAD
            sem[inside[0] & (local[0, :, 0] < 0)] = CAR
            sem[inside[1] & (local[1, :, 2] < 0)] = PED
            on = sem != FREE
            out.append(dict(occ_loc=idx[on].numpy().astype(np.int16), sem_pred=sem[on].numpy().astype(np.uint8),
                            sem_pred_trunk=sem[on].numpy().astype(np.uint8)))
        return out

    head._voxel_embed = lambda r, n, loc, at: torch.zeros(len(loc), C)
    head._mask_logits = lambda emb, b, ve, at: torch.where((box_frame(b, at[None])[0].abs()
                                                           <= box_frame(b, at[None])[1]).all(-1), 10.0, -10.0)
    outs = dict(refined={}, fut2cur=fut2cur)
    with torch.no_grad():
        plain = head._claim(outs, listing(), torch.zeros(8, C), box, fut, logits)
        head.test_cfg['box_paint'] = dict(score=0.5, complete_below=4.0, grow=0.2)
        painted = head._claim(outs, listing(), torch.zeros(8, C), box, fut, logits)

    def dense(res):
        sem, inst = torch.full(full, FREE), torch.zeros(full, dtype=torch.long)
        loc = tuple(torch.as_tensor(res['occ_loc'].astype(np.int64)).T)
        sem[loc] = torch.as_tensor(res['sem_pred'].astype(np.int64))
        inst[loc] = torch.as_tensor(res['inst_pred'].astype(np.int64))
        return sem.view(-1), inst.view(-1)

    for t in range(4):
        (sem0, inst0), (sem, inst) = dense(plain[t]), dense(painted[t])
        _, grown = in_frame(t, 0.2)
        assert (inst0 == 1).sum() > 100 and torch.equal(inst == 1, inst0 == 1), t                # car A as claimed
        assert 0 < (inst0 == 2).sum() < (inst == 2).sum() and torch.equal(inst == 2, grown[1]), t
        assert (sem[inst == 2] == PED).all() and (sem0[grown[1]] == ROAD).any(), t              # road voxels too
        assert (inst0 == 3).sum() == 0 and torch.equal(inst == 3, grown[2] if t < 3 else torch.zeros_like(grown[2])), t
        assert (sem[inst == 3] == CAR).all() and (inst == 4).sum() == 0, t
        assert len(painted[t]['occ_loc']) == len(plain[t]['occ_loc']) + int(((inst > 0) & (sem0 == FREE)).sum()), t
        added = painted[t]['sem_pred_trunk'][len(plain[t]['occ_loc']):]
        assert (added == FREE).all() and len(painted[t]['sem_pred_trunk']) == len(painted[t]['occ_loc']), t
    assert abs(painted[0]['inst_scores'][3] - 0.7) < 1e-5 and set(painted[0]['inst_scores']) == {1, 2, 3}

    save_sample(str(tmp_path), 'tok0', plain)
    boxes = dict(centres=box[:, :3], wlh=box[:, 3:6].exp(), yaw=torch.atan2(box[:, 6], box[:, 7]),
                 classes=logits.argmax(1) + 1, scores=logits.sigmoid().max(1).values,
                 future_centres=box[:, None, :3] + fut[..., :3], future_yaw=torch.atan2(fut[..., 3], fut[..., 4]),
                 future_exist=fut[..., 5].sigmoid(), tokens=torch.arange(8))
    boxes = {k: v.numpy() for k, v in boxes.items()}
    infos = [dict(scene_name='s', token=f'tok{n}', pose=(np.eye(3), np.array([DX * n / 2, 0.0, 0.0])))
             for n in range(7)]
    tool = detector_boxes(infos, {'tok0': boxes}, str(tmp_path), [0, 2, 4, 6], score_thr=0.5, paint='new',
                          complete_below=4.0)(0, [0, 1, 2, 3])
    for t, (sem_t, inst_t, scores) in enumerate(tool):
        sem, inst = dense(painted[t])
        assert np.array_equal(inst_t.reshape(-1), inst.numpy()) and np.array_equal(sem_t.reshape(-1), sem.numpy()), t
    assert all(abs(tool[0][2][k] - v) < 1e-5 for k, v in painted[0]['inst_scores'].items())


# ---------------------------------------------------------------- moving tokens (design 7)
class Fixed(torch.nn.Module):
    """A module that returns what it holds."""

    def __init__(self, out):
        super().__init__()
        self.out = out

    def forward(self, *args):
        return self.out


class Passes(torch.nn.Module):
    def forward(self, feat, plan):
        return feat


def moving_head(out=None, **kw):
    """A head with motion; out [1, 16, 1 + 3 * 4]: what its motion head gives (moving logit, then per frame the
    step's change along the length, along the width, up, and the turn), with the plan's modulation left out."""
    head = small_head(motion=True, **kw)
    if out is not None:
        head.plan_mln, head.motion_head = Passes(), Fixed(out)
    return head


def test_motion_chain_moves_each_frames_box_by_a_step_in_its_own_frame_starting_from_the_velocity():
    """Hand-computed. Token 0 at (10, 5, 0.5) heads along +y and drives 2 m/s forward (velocity (0, 2)); the head
    changes step 2 by +1 m forward and a quarter turn to the left. Step 1: 2 m forward, to (10, 7), still heading
    +y. Step 2: 3 m forward, to (10, 10), then the turn: heading -x. Step 3 is step 2 again (3 m, a quarter turn):
    along -x to (7, 10), heading -y. Token 1 at (-4, 0, 1) heads along +x but moves sideways at 1.5 m/s (velocity
    (0, 1.5)): the first step is the velocity whatever the heading, and the head adds 0.5 m up per frame at step 1,
    which later steps keep: (-4, 1.5, 1.5), (-4, 3, 2), (-4, 4.5, 2.5), heading unchanged. The existence logits are
    the forecast head's, the moving logits the motion head's. With frames 0.5 s apart the velocity moves half as
    far."""
    out = torch.zeros(1, 16, 13)
    out[0, 0, 1 + 4 + 0], out[0, 0, 1 + 4 + 3] = 1.0, math.pi / 2
    out[0, 1, 1 + 2] = 0.5
    out[0, :, 0] = torch.arange(16.0) - 3
    box = box_targets(torch.tensor(rows((10, 5, 0.5, 2, 4, 1.5, math.pi / 2, 0, 2, CAR, 1, 9),
                                        (-4, 0, 1.0, 0.7, 0.7, 1.7, 0.0, 0, 1.5, PED, 2, 9))))
    boxes = torch.zeros(1, 16, 10)
    boxes[0, :, 7], boxes[0, :2] = 1.0, box
    feat = torch.randn(1, 16, C)
    for dt, scale in ((1.0, 1.0), (0.5, 0.5)):
        head = moving_head(out, frame_dt=dt)
        fut, moving = head._motion(feat, toy_outs([]), boxes)
        assert fut.shape == (1, 16, 3, 6) and torch.equal(moving, out[..., 0])
        assert torch.equal(fut[..., 5], head.future(feat).view(1, 16, 3, 6)[..., 5])
        if scale == 1.0:
            assert torch.allclose(fut[0, 0, :, :3], torch.tensor([[0.0, 2, 0], [0, 5, 0], [-3, 5, 0]]), atol=1e-5)
        else:   # 1 m, then 2 m forward, then 2 m along -x
            assert torch.allclose(fut[0, 0, :, :3], torch.tensor([[0.0, 1, 0], [0, 3, 0], [-2, 3, 0]]), atol=1e-5)
        assert torch.allclose(fut[0, 0, :, 3:5], torch.tensor([[1.0, 0], [0, -1], [-1, 0]]), atol=1e-5)   # sin, cos
        assert torch.allclose(fut[0, 1, :, :3], torch.tensor([[0, 1.5 * scale, 0.5], [0, 3.0 * scale, 1.0],
                                                              [0, 4.5 * scale, 1.5]]), atol=1e-5)
        assert torch.allclose(fut[0, 1, :, 3:5], torch.tensor([0.0, 1.0]).expand(3, 2), atol=1e-6)
        assert not fut[0, 2:, :, :3].any()                                # no velocity, no change: they stay


def test_an_untrained_motion_head_moves_every_token_at_its_own_velocity_without_a_turn():
    torch.manual_seed(0)
    head = moving_head()
    boxes = torch.randn(2, 16, 10)
    fut, moving = head._motion(torch.randn(2, 16, C), toy_outs([], [torch.eye(4)[None].expand(2, 4, 4)] * 4), boxes)
    steps = torch.tensor([1.0, 2.0, 3.0])[None, None, :, None]
    assert not moving.any()                                               # logit 0: an even chance
    assert torch.allclose(fut[..., :2], boxes[:, :, None, 8:10] * steps, atol=1e-4) and not fut[..., 2].any()
    assert torch.allclose(fut[..., 3:5], torch.nn.functional.normalize(boxes[:, :, None, 6:8], dim=-1).expand(2, 16, 3, 2),
                          atol=1e-5)


def test_moving_targets_are_the_true_mean_speed_to_the_last_labelled_frame():
    """Hand-computed, frames 1 s apart, moving from 0.5 m/s. a: labelled at 1 s only, 0.4 m away: 0.4 m/s, stands.
    b: at 1 and 3 s, 1.8 m away at 3 s: 0.6 m/s, moves. c: never labelled later: no target. d: at 2 s only, 1.0 m
    away: exactly 0.5 m/s, moves. e: 3 m away at 1 s and back within 0.3 m at 3 s: 0.1 m/s, stands (the net
    displacement counts). With frames 0.5 s apart every speed doubles: a moves too."""
    gt = torch.zeros(5, 3, 6)
    gt[0, 0, :2], gt[0, 0, 5] = torch.tensor([0.4, 0.0]), 1
    gt[1, 0, :2], gt[1, 2, :2], gt[1, [0, 2], 5] = torch.tensor([0.2, 0.0]), torch.tensor([0.0, 1.8]), 1
    gt[3, 1, :2], gt[3, 1, 5] = torch.tensor([0.6, 0.8]), 1
    gt[4, 0, :2], gt[4, 2, :2], gt[4, :, 5] = torch.tensor([3.0, 0.0]), torch.tensor([0.3, 0.0]), 1
    target, seen = small_head(motion=True)._moving_targets(gt)
    assert seen.tolist() == [True, True, False, True, True]
    assert target[seen].tolist() == [False, True, True, False]
    target, seen = small_head(motion=True, frame_dt=0.5)._moving_targets(gt)
    assert target[seen].tolist() == [True, True, True, False]


def moving_scene():
    """The ego drives 2 m per frame along x. A car (ID 1) at (10, 0) heading +x at 5 m/s; a standing pedestrian (ID
    2); a truck (ID 3) at (0, -10) heading +y at 4 m/s that turns by 0.3 rad after its second and after its third
    step: (0, -6), (0, -2) and then 4 m along the heading pi/2 + 0.3. A barrier (ID 4) labelled at 0 s only. Rows
    per frame, in each frame's ego frame, and fut2cur."""
    frames, fut2cur = [], []
    truck = [(0.0, -10.0, math.pi / 2), (0.0, -6.0, math.pi / 2), (0.0, -2.0, math.pi / 2 + 0.3),
             (4 * math.cos(math.pi / 2 + 0.3), -2.0 + 4 * math.sin(math.pi / 2 + 0.3), math.pi / 2 + 0.6)]
    for s in range(4):
        m = torch.eye(4)
        m[0, 3] = 2.0 * s
        fut2cur.append(m[None])
        frames.append(rows((10 + 5 * s - 2 * s, 0, 0.5, 2, 4, 1.5, 0, 5, 0, CAR, 1, 30),
                           (-5 - 2 * s, 8, 0.4, 0.7, 0.7, 1.8, 1.0, 0, 0, PED, 2, 12),
                           (truck[s][0] - 2 * s, truck[s][1], 1.0, 2.5, 8, 3, truck[s][2], 0, 4, 10, 3, 40),
                           *([(20, 20, 0.5, 2.5, 0.5, 1.0, 0, 0, 0, 1, 4, 5)] if s == 0 else [])))
    return frames, fut2cur


def test_motion_losses_vanish_on_the_true_motion_and_have_hand_computed_values_off_it():
    """Tokens 3, 9, 12 and 5 hold the car's, the pedestrian's, the truck's and the barrier's true 0 s boxes. With the
    steps that reproduce the scene (no change but the truck's turn of 0.3 at step 2, which step 3 keeps) and sure
    moving logits the forecast and moving losses vanish; the barrier, labelled in no later frame, has no moving
    target (its logit of 0 would cost ln 2). With the car's first step 1 m too long its centre is 1, 2 and 3 m off in
    the three frames (later steps keep the step): 6 m over the 9 object-frames, times the weight 0.25: 0.1667. With
    every moving logit at 0 the moving loss is its weight times ln 2. The forecast loss reaches the tokens'
    velocities (the car's: +1 m per frame of error in frame k grows k-fold with the velocity, 6 x 0.25 / 9) and
    nothing else of their boxes."""
    frames, fut2cur = moving_scene()
    gt = box_targets(torch.tensor(frames[0]))
    box = torch.randn(1, 16, 10)
    box[0, 3], box[0, 9], box[0, 12], box[0, 5] = gt[0], gt[1], gt[2], gt[3]
    cls = torch.full((1, 16, 10), -10.0)
    cls[0, 3, CAR - 1], cls[0, 9, PED - 1], cls[0, 12, 10 - 1], cls[0, 5, 1 - 1] = 10.0, 10.0, 10.0, 10.0
    out = torch.zeros(1, 16, 13)
    out[0, 12, 1 + 4 + 3] = 0.3
    out[0, [3, 12], 0], out[0, 9, 0] = 12.0, -12.0
    head = moving_head(out)
    head._decode = lambda outs: ([cls, cls], [box, box], torch.zeros(1, 16, C))
    losses = head.loss(toy_outs(frames, fut2cur), None, None, steps=[0, 2, 4, 6])
    assert float(losses['loss_obj_future']) < 1e-5 and float(losses['loss_obj_moving']) < 1e-4
    off = out.clone()
    off[0, 3, 1], off[0, :, 0] = 1.0, 0.0
    head = moving_head(off)
    box.requires_grad_()
    head._decode = lambda outs: ([cls, cls], [box, box], torch.zeros(1, 16, C))
    losses = head.loss(toy_outs(frames, fut2cur), None, None, steps=[0, 2, 4, 6])
    assert abs(float(losses['loss_obj_future']) - 0.25 * 6 / 9) < 1e-5
    assert abs(float(losses['loss_obj_moving']) - 0.5 * math.log(2)) < 1e-6
    grad, = torch.autograd.grad(losses['loss_obj_future'], box)
    assert not grad[..., :8].any() and not grad[0, [i for i in range(16) if i not in (3, 9, 12)]].any()
    assert abs(float(grad[0, 3, 8]) - 0.25 * 6 / 9) < 1e-5
    head = moving_head(off, motion_velocity_grad=False)   # the velocity detached: the loss is the same, no gradient
    head._decode = lambda outs: ([cls, cls], [box, box], torch.zeros(1, 16, C))
    losses = head.loss(toy_outs(frames, fut2cur), None, None, steps=[0, 2, 4, 6])
    assert abs(float(losses['loss_obj_future']) - 0.25 * 6 / 9) < 1e-5
    assert not losses['loss_obj_future'].requires_grad or \
        torch.autograd.grad(losses['loss_obj_future'], box, allow_unused=True)[0] is None


def test_the_masks_train_on_the_boxes_the_decoding_uses():
    """head.loss hands the masks the forecast with the standing tokens' boxes kept: the pedestrian's token (moving
    probability near 0), whose steps would carry it 0.7 m per frame, gets no offset and its 0 s heading; the car's
    (near 1) its chain, 5 m per frame along x. The forecast loss itself still reads the steps: 0.7, 1.4 and 2.1 m
    of error along the standing pedestrian's heading of 1 rad (an L1 loss per axis: cos 1 + sin 1 per metre) over the
    9 object-frames."""
    frames, fut2cur = moving_scene()
    gt = box_targets(torch.tensor(frames[0]))
    box = torch.randn(1, 16, 10)
    box[0, 3], box[0, 9], box[0, 12], box[0, 5] = gt[0], gt[1], gt[2], gt[3]
    cls = torch.full((1, 16, 10), -10.0)
    cls[0, 3, CAR - 1], cls[0, 9, PED - 1], cls[0, 12, 10 - 1], cls[0, 5, 1 - 1] = 10.0, 10.0, 10.0, 10.0
    out = torch.zeros(1, 16, 13)
    out[0, 12, 1 + 4 + 3], out[0, 9, 1] = 0.3, 0.7
    out[0, [3, 12], 0], out[0, 9, 0] = 12.0, -12.0
    head = moving_head(out)
    head._decode = lambda outs: ([cls, cls], [box, box], torch.zeros(1, 16, C))
    seen = {}
    head.masks = True
    head._mask_losses = lambda outs, feat, b, fut, *a: seen.update(box=b, fut=fut) or {}
    losses = head.loss(toy_outs(frames, fut2cur), None, None, steps=[0, 2, 4, 6])
    assert abs(float(losses['loss_obj_future']) - 0.25 * 4.2 * (math.cos(1.0) + math.sin(1.0)) / 9) < 1e-5
    fut = seen['fut']
    assert not fut.requires_grad and torch.equal(seen['box'], box)
    assert not fut[0, 9, :, :3].any()
    assert torch.allclose(fut[0, 9, :, 3:5], torch.tensor([math.sin(1.0), math.cos(1.0)]).expand(3, 2), atol=1e-6)
    assert torch.allclose(fut[0, 3, :, :3], torch.tensor([[5.0, 0, 0], [10, 0, 0], [15, 0, 0]]), atol=1e-5)
    head.test_cfg['moving_thr'] = None                                   # without the rule: the steps
    head.loss(toy_outs(frames, fut2cur), None, None, steps=[0, 2, 4, 6])
    assert torch.allclose(seen['fut'][0, 9, :, :2].norm(dim=-1), torch.tensor([0.7, 1.4, 2.1]), atol=1e-5)


def test_tokens_the_head_calls_standing_keep_their_box_and_token_boxes_also_give_where_each_stood():
    """The ego drives 0.5 m per frame along x and turns by 0.1 rad per frame. Token 0, a car at (4, 1) heading 0.3
    with a velocity of 3 m/s along x, has a moving probability of 0.12: it stands, so its box in frame t is its 0 s
    box seen from there, R(-0.1 t)((4, 1) - (0.5 t, 0)), heading 0.3 - 0.1 t. Token 1, at (-2, 3) heading +y at 1 m/s,
    has 0.88: at frame t it is at (-2, 3 + t). `start` is every token's 0 s box seen from each frame. With moving_thr
    None the car follows its velocity, to (4 + 3 t, 1); with 0.95 both stand. predict saves the same future centres
    and the moving probabilities. The speed rule (still_below) holds beside the logit."""
    out = torch.zeros(1, 16, 13)
    out[0, 0, 0], out[0, 1, 0] = -2.0, 2.0
    head = moving_head(out)
    box = torch.zeros(1, 16, 10)
    box[0, :, 7] = 1.0
    box[0, :2] = box_targets(torch.tensor(rows((4, 1, 0.5, 1.9, 4.2, 1.5, 0.3, 3, 0, CAR, 1, 9),
                                               (-2, 3, 0.4, 0.7, 0.7, 1.7, math.pi / 2, 0, 1, PED, 2, 9))))
    cls = torch.full((1, 16, 10), -10.0)
    cls[0, 0, CAR - 1], cls[0, 1, PED - 1] = 2.0, 1.0
    head._decode = lambda outs: ([cls], [box], torch.zeros(1, 16, C))

    def pose(t):
        a = 0.1 * t
        return torch.tensor([[math.cos(a), -math.sin(a), 0, 0.5 * t], [math.sin(a), math.cos(a), 0, 0],
                             [0, 0, 1, 0], [0, 0, 0, 1]])[None]

    def seen_from(t, x, y):
        a, dx = -0.1 * t, x - 0.5 * t
        return torch.tensor([dx * math.cos(a) - y * math.sin(a), dx * math.sin(a) + y * math.cos(a)])
    outs = toy_outs([], [pose(t) for t in range(4)])
    stood = {0: (4.0, 1.0, 0.3), 1: (-2.0, 3.0, math.pi / 2)}
    for thr, car, ped in ((0.5, lambda t: (4.0, 1.0), lambda t: (-2.0, 3.0 + t)),
                          (None, lambda t: (4.0 + 3 * t, 1.0), lambda t: (-2.0, 3.0 + t)),
                          (0.95, lambda t: (4.0, 1.0), lambda t: (-2.0, 3.0))):
        head.test_cfg['moving_thr'] = thr
        tok = head.token_boxes(outs)[0]
        assert tok['boxes'].shape == (16, 4, 10) and tok['start'].shape == (16, 4, 10)
        for t in range(4):
            for q, where in ((0, car), (1, ped)):
                assert torch.allclose(tok['boxes'][q, t, :2], seen_from(t, *where(t)), atol=1e-5), (thr, q, t)
                assert torch.allclose(tok['start'][q, t, :2], seen_from(t, *stood[q][:2]), atol=1e-5), (thr, q, t)
                for key in ('boxes', 'start'):
                    yaw = math.atan2(float(tok[key][q, t, 6]), float(tok[key][q, t, 7]))
                    assert abs(yaw - (stood[q][2] - 0.1 * t)) < 1e-5, (thr, key, q, t)
        saved = head.predict(outs, [dict(sem_pred=np.zeros(0, np.uint8)) for _ in range(4)], [0, 2, 4, 6])[0]['obj_boxes']
        order = saved['tokens'].tolist()
        for q, where in ((0, car), (1, ped)):
            k = order.index(q)
            assert abs(float(saved['moving'][k]) - (0.1192 if q == 0 else 0.8808)) < 1e-4
            for t in (1, 2, 3):
                assert np.allclose(saved['future_centres'][k][t - 1][:2], where(t), atol=1e-5), (thr, q, t)
    # the speed rule beside the logit: the pedestrian (1 m/s, moving probability 0.88) stands below 1.5 m/s, not below 0.5
    head.test_cfg.update(moving_thr=0.5, still_below=1.5)
    assert torch.allclose(head.token_boxes(outs)[0]['boxes'][1, 3, :2], seen_from(3, -2.0, 3.0), atol=1e-5)
    head.test_cfg.update(still_below=0.5)
    assert torch.allclose(head.token_boxes(outs)[0]['boxes'][1, 3, :2], seen_from(3, -2.0, 6.0), atol=1e-5)


def test_motion_head_learns_who_moves_and_how_on_scenes_it_did_not_train_on():
    """Toy scenes of 8 objects whose tokens hold their true 0 s boxes: half stand; half drive along their heading at
    2 to 8 m/s and turn by -0.3 to 0.3 rad per frame. The tokens' velocities are 30% short, and their features hold
    what images would: whether the object moves, its speed and its turn rate. After training on fresh scenes, on 20
    scenes of another seed: the tokens the head calls moving are the moving ones (at least 95% right); the moving
    objects' centres at 3 s are within 1 m on average, where the tokens' own velocities (the untrained head) leave
    them several metres off; and the standing tokens keep their box."""
    def scene(rng):
        n = 8
        xy, yaw = rng.uniform(-30, 30, (n, 2)), rng.uniform(-math.pi, math.pi, n)
        moves = np.arange(n) % 2 == 0
        speed, rate = rng.uniform(2, 8, n) * moves, rng.uniform(-0.3, 0.3, n) * moves
        frames, x, a = [], xy.copy(), yaw.copy()
        for s in range(4):
            vel = np.stack([0.7 * speed * np.cos(yaw), 0.7 * speed * np.sin(yaw)], 1)
            frames.append(rows(*[(x[k, 0], x[k, 1], 0.5, 2, 4, 1.5, a[k], vel[k, 0], vel[k, 1], CAR, k + 1, 9)
                                 for k in range(n)]))
            truth = torch.tensor(x).float()                              # the centres at 3 s, after the last frame
            x = x + speed[:, None] * np.stack([np.cos(a), np.sin(a)], 1)
            a = a + rate
        box = torch.zeros(1, 16, 10)
        box[0, :, 7], box[0, :, :2] = 1.0, 500.0
        box[0, :n] = box_targets(torch.tensor(frames[0]))
        cls = torch.full((1, 16, 10), -10.0)
        cls[0, :n, CAR - 1] = 10.0
        feat = torch.zeros(1, 16, C)
        feat[0, :n, 0] = torch.tensor(moves * 2.0 - 1)
        feat[0, :n, 1], feat[0, :n, 2] = torch.tensor(speed / 8).float(), torch.tensor(rate * 3).float()
        return frames, box, cls, feat, truth, torch.tensor(moves)

    def run(head, seed, count):
        rng = np.random.RandomState(seed)
        err, right, kept = [], [], []
        for _ in range(count):
            frames, box, cls, feat, truth, moves = scene(rng)
            head._decode = lambda outs: ([cls], [box], feat)
            fut, moving = head._forecast(feat, box, toy_outs(frames), with_moving=True)
            centre = box[0, :8, :2] + fut[0, :8, 2, :2]
            err.append((centre - truth).norm(dim=-1)[moves])
            right.append((moving[0, :8].sigmoid() >= 0.5) == moves)
            kept.append(fut[0, :8, :, :3][~moves].abs().max())
        return float(torch.cat(err).mean()), float(torch.cat(right).float().mean()), float(torch.stack(kept).max())

    torch.manual_seed(0)
    head = small_head(motion=True)
    with torch.no_grad():
        before = run(head, 100, 20)
    opt = torch.optim.Adam(head.parameters(), lr=3e-3)
    rng = np.random.RandomState(1)
    for _ in range(400):
        frames, box, cls, feat, _, _ = scene(rng)
        head._decode = lambda outs: ([cls, cls], [box, box], feat)
        losses = head.loss(toy_outs(frames), None, None, steps=[0, 2, 4, 6])
        opt.zero_grad()
        (losses['loss_obj_future'] + losses['loss_obj_moving']).backward()
        opt.step()
    with torch.no_grad():
        after = run(head, 100, 20)
    assert before[0] > 4.0, before                      # 30% short at 2 to 8 m/s over 3 s, and no turn
    assert after[0] < 1.0 and after[1] >= 0.95 and after[2] == 0.0, after


# ---------------------------------------------------------------- tokens beyond the grid (design 8)
def test_targets_reach_det_range_at_0s_and_follow_an_entering_object_into_the_grid():
    """The ego drives 10 m per frame along x; the grid is 40 m to each side, det_range 56 m. Car 1 stands at global x
    50: at 0 s it is outside the grid and inside det_range, then at 40, 30, 20 m in its frames, so its forecast offset
    in the current ego frame is 0 in every frame. Car 2 at 60 m and car 4 at y 57 m lie beyond det_range; truck 5 is
    above the grid's heights; car 6 at -52 m has no LiDAR or radar point. Pedestrian 3 stands at (10, 5), car 7 at
    (-20, -50), beyond the grid's side in y. With det_range the targets are car 1, pedestrian 3 and car 7, in the
    rows' order; without, pedestrian 3 alone."""
    frames, fut2cur = [], []
    for s in range(4):
        m = torch.eye(4)
        m[0, 3] = 10.0 * s
        fut2cur.append(m[None])
        frames.append(rows((50 - 10 * s, 0, 0.5, 2, 4, 1.5, 0, 0, 0, CAR, 1, 3),
                           (60 - 10 * s, 0, 0.5, 2, 4, 1.5, 0, 0, 0, CAR, 2, 3),
                           (10 - 10 * s, 5, 0.9, 0.7, 0.7, 1.7, 0, 0, 0, PED, 3, 9),
                           (45 - 10 * s, 57, 0.5, 2, 4, 1.5, 0, 0, 0, CAR, 4, 3),
                           (-50 - 10 * s, 3, 7.0, 2.5, 8, 3, 0, 0, 0, 10, 5, 20),
                           (-52 - 10 * s, -20, 0.5, 2, 4, 1.5, 0, 0, 0, CAR, 6, 0),
                           (-20 - 10 * s, -50, 0.5, 2, 4, 1.5, 0, 0, 0, CAR, 7, 2)))
    box, cls, fut, ids = small_head(det_range=56.0)._targets(frames, fut2cur, 0, 'cpu')
    assert ids.tolist() == [1, 3, 7] and cls.tolist() == [CAR - 1, PED - 1, CAR - 1]
    assert torch.allclose(box[:, :2], torch.tensor([[50.0, 0], [10, 5], [-20, -50]]))
    assert torch.allclose(fut[0], torch.tensor([0.0, 0, 0, 0, 1, 1]).expand(3, 6), atol=1e-5)
    assert small_head()._targets(frames, fut2cur, 0, 'cpu')[3].tolist() == [3]


def test_ring_tokens_start_outside_the_grid_and_inside_det_range_on_every_side():
    """400 ring tokens with det_range 56 around the 80 m grid: every start centre lies outside the grid's rectangle and
    inside the 112 m square, 0.5 m up, heading along +x with unit size and no velocity. Each of the four bands beyond
    the grid's sides (x >= 40, x < -40, y >= 40, y < -40) holds 16 x 112 / (112^2 - 80^2) = 29.2% of the ring's area;
    the corners 16.7%. The main tokens' start boxes stay in the grid."""
    torch.manual_seed(0)
    head = small_head(det_range=56.0, ring_queries=400)
    b = head.ring_box.weight
    x, y = b[:, 0], b[:, 1]
    outside = (x < -40) | (x >= 40) | (y < -40) | (y >= 40)
    assert b.shape == (400, 10) and outside.all() and (b[:, :2].abs() <= 56).all()
    assert torch.equal(b[:, 2:], torch.tensor([0.5, 0, 0, 0, 0, 1, 0, 0]).expand(400, 8))
    for band in (x >= 40, x < -40, y >= 40, y < -40):
        assert abs(float(band.float().mean()) - 0.292) < 0.08
    corners = ((x.abs() >= 40) & (y.abs() >= 40)).float().mean()
    assert abs(float(corners) - 0.167) < 0.07
    assert (head.init_box.weight[:, :2].abs() <= 40).all()


def test_ring_tokens_join_the_decoder_after_the_grids_and_ring_false_decodes_as_a_head_without_them(monkeypatch):
    """A head with 16 tokens and one with the same weights plus 5 ring tokens (image sampling stubbed): in training the
    second decodes 21 tokens, the ring's last, whose own start features and boxes get gradients; at test time with ring False it gives the first head's classes, boxes
    and features exactly; with ring True 21 tokens, and the grid's tokens change (they attend to the ring's)."""
    monkeypatch.setattr(ObjectTokenLayer, 'sample', lambda self, feat, *a: feat.new_zeros(*feat.shape[:2], G, T * P, C // G))
    torch.manual_seed(0)
    plain = small_head()
    ringed = small_head(det_range=56.0, ring_queries=5)
    missing, extra = ringed.load_state_dict(plain.state_dict(), strict=False)
    assert sorted(missing) == ['ring_box.weight', 'ring_feat.weight'] and not extra
    outs = toy_outs([])
    plain.eval()
    ringed.train()
    ringed.test_cfg['ring'] = False                                        # a test option: training always has them
    cls, box, feat = ringed._decode(outs)
    assert cls[-1].shape == (1, 21, 10) and box[-1].shape == (1, 21, 10) and feat.shape == (1, 21, C)
    (feat[:, 16:].sum() + box[0][:, 16:].sum()).backward()             # the ring's own start features and boxes learn
    assert (ringed.ring_feat.weight.grad.abs().sum(1) > 0).all() and (ringed.ring_box.weight.grad.abs().sum(1) > 0).all()
    ringed.eval()
    want, got = plain._decode(outs), ringed._decode(outs)
    for a, b in zip(want[0] + want[1] + [want[2]], got[0] + got[1] + [got[2]]):
        assert torch.equal(a, b)
    ringed.test_cfg['ring'] = True
    cls, box, feat = ringed._decode(outs)
    assert feat.shape == (1, 21, C) and not torch.allclose(feat[:, :16], want[2])
    assert ringed.boxes_key()[-1] == 'True' and small_head().boxes_key()[-1] == 'True'


def entering_scene():
    """toy_scene with a fourth object: car 4 parked at global (5.6, -3.2, -0.2), 1.6 m long and wide. The ego drives
    0.8 m per frame along x and the grid ends at x = 4.8 m, so the car is outside the grid at 0 s (voxels x 24 to 27),
    and fills x 22 to 23, 20 to 23 and 18 to 21 in frames 1, 2 and 3 (y 2 to 5, heights 1 to 2). It is annotated in
    every frame."""
    sems, insts, fut2cur, frames = toy_scene()
    for t in range(4):
        a, b = 24 - 2 * t, min(28 - 2 * t, GRID[0])
        if a < GRID[0]:
            sems[t, a:b, 2:6, 1:3], insts[t, a:b, 2:6, 1:3] = CAR, 4
        frames[t] = np.concatenate([frames[t], rows((5.6 - DX * t, -3.2, -0.2, 1.6, 1.6, 0.8, 0, 0, 0, CAR, 4, 10))])
    return sems, insts, fut2cur, frames


def test_a_token_beyond_the_grid_learns_and_claims_its_object_once_the_object_has_entered():
    """entering_scene, decoded with the true boxes (as the masks test above): token 3 holds car 4, outside the grid at
    0 s (det_range 7 m keeps it as a target). After the masks train, the claims give car 4 one ID in frames 1, 2 and
    3, the token's, on more than 90% of its voxels in each, and that ID takes no voxel of the road or of another
    object in any frame; the other three objects keep one ID each."""
    torch.manual_seed(0)
    sems, insts, fut2cur, frames = entering_scene()
    head = ObjectTokenHead(num_queries=8, embed_dims=C, num_layers=1, num_groups=G, num_points=P, num_frames=T,
                           anchor_attention=False, masks=True, grid=GRID, pc_range=PC, bev_dims=8, num_freqs=2,
                           mask_points=64, det_range=7.0, test_cfg=dict(score_thr=0.3))
    head.init_weights()
    gt = box_targets(torch.tensor(frames[0]))
    assert gt.shape[0] == 4 and float(gt[3, 0]) > 4.8                       # car 4 is a target, outside the grid
    box = torch.cat([gt, torch.tensor([[40.0, 40, 0, 0, 0, 0, 0, 1, 0, 0]]).repeat(4, 1)])[None]
    logits = torch.full((1, 8, 10), -10.0)
    logits[0, 0, CAR - 1], logits[0, 1, CAR - 1], logits[0, 2, PED - 1], logits[0, 3, CAR - 1] = 10.0, 10.0, 10.0, 10.0
    fut = torch.zeros(1, 8, 3, 6)
    fut[..., 4], fut[..., 5] = 1.0, -10.0
    for s in range(1, 4):
        c = torch.tensor(frames[s][:, :3]) + torch.tensor([DX * s, 0, 0])
        fut[0, :4, s - 1, :3], fut[0, :4, s - 1, 5] = c - gt[:, :3], 10.0
    assert torch.allclose(fut[0, 3, :, :3], torch.zeros(3, 3), atol=1e-5)  # parked: it stays at 5.6 m
    feat = torch.nn.Parameter(torch.randn(1, 8, C))
    head._decode = lambda outs: ([logits], [box], feat)
    head._future = lambda f, outs: fut
    occ = sems != FREE
    refined = dict(bev=torch.zeros(4, 8, *GRID[:2]), occ=occ.float(), occupied=occ,
                   cls=torch.nn.functional.one_hot(sems.clamp(max=16), 17).permute(0, 4, 1, 2, 3).float())
    outs = dict(gt_boxes=[frames], fut2cur=fut2cur, refined=refined, mask_camera=torch.ones(4, *GRID, dtype=torch.bool))
    mask_params = [p for n, p in head.named_parameters() if n.startswith(('voxel_embed', 'mask_', 'frame_embed'))]
    opt = torch.optim.Adam(mask_params + [feat], lr=5e-3)
    for _ in range(300):
        losses = head.loss(outs, None, insts, steps=[0, 2, 4, 6])
        opt.zero_grad()
        (losses['loss_obj_mask'] + losses['loss_obj_dice']).backward()
        opt.step()
    results = [dict(occ_loc=occ[t].nonzero().numpy().astype(np.int16), sem_pred=sems[t][occ[t]].numpy().astype(np.uint8))
               for t in range(4)]
    with torch.no_grad():
        res = head._claim(outs, results, feat[0], box[0], fut[0], logits[0])
    ids = {}
    for t, r in enumerate(res):
        loc = torch.as_tensor(r['occ_loc'].astype(np.int64))
        gt_id, pred = insts[t][tuple(loc.T)].numpy(), r['inst_pred'].astype(np.int64)
        assert not ((pred == 4) & (gt_id != 4)).any(), t                     # token 3's ID (4) only on car 4
        for k in (1, 2, 3, 4):
            if not (gt_id == k).any():
                assert k == 4 and t == 0
                continue
            vals, counts = np.unique(pred[gt_id == k], return_counts=True)
            assert counts.max() / counts.sum() > 0.9 and vals[counts.argmax()] > 0, (t, k)
            ids.setdefault(k, set()).add(int(vals[counts.argmax()]))
    assert ids[4] == {4} and all(len(v) == 1 for v in ids.values()) and len({next(iter(v)) for v in ids.values()}) == 4


# ------------------------------------------------------------------ design 8b: the split matching (15 Nov)
def split_head(split=True, ring=2):
    return small_head(det_range=56.0, ring_queries=ring, ring_split=split)


def token_boxes(n, placed):
    """n token boxes, all far below the grid (z -100) except placed {token: (x, y)}; every box a 2 x 4 x 1.5 m car
    with heading 0 at z 0.5 otherwise, as the targets, so a match's box cost is the centres' L1 distance."""
    xy = [placed.get(i, (0.0, 0.0)) for i in range(n)]
    z = [0.5 if i in placed else -100.0 for i in range(n)]
    return box_targets(torch.tensor(rows(*[(x, y, zz, 2, 4, 1.5, 0, 0, 0, CAR, 0, 3) for (x, y), zz in zip(xy, z)])))


def match_split(head, placed, targets, n=18):
    gt = box_targets(torch.tensor(rows(*[(x, y, 0.5, 2, 4, 1.5, 0, 0, 0, CAR, i, 3) for i, (x, y) in enumerate(targets)])))
    q, t = head._match(torch.zeros(n, 10), token_boxes(n, placed), gt, torch.full((len(targets),), CAR - 1))
    return dict(zip(q.tolist(), t.tolist()))


def test_split_matching_gives_grid_targets_to_grid_tokens_and_the_rest_to_ring_tokens():
    """16 grid tokens (0-15), 2 ring tokens (16, 17); the class logits are equal, so only the centres' L1 distance
    differs. Target A at (39, 0) is in the grid, B at (41, 0) beyond it. The last grid token, 15, sits on B and the
    first ring token, 16, on A. Matching every token to every target pairs 15-B and 16-A at no cost; split, the grid's
    tokens may take A only (15 is the nearest, 2 m) and the ring's B only (16, 2 m)."""
    placed, targets = {15: (41.0, 0.0), 16: (39.0, 0.0)}, [(39.0, 0.0), (41.0, 0.0)]
    assert match_split(split_head(), placed, targets) == {15: 0, 16: 1}
    assert match_split(split_head(split=False), placed, targets) == {15: 1, 16: 0}
    # without the ring's tokens (ring False at test time) nothing is split: the 16 grid tokens match as in design 6
    assert match_split(split_head(), {15: (41.0, 0.0), 3: (39.0, 0.0)}, targets, n=16) == {3: 0, 15: 1}


def test_split_matching_bounds_the_grid_in_x_and_y_from_its_lower_edge_up_to_but_not_at_its_upper_one():
    """The grid is [-40, 40) in x and y, as _targets bounds it. C at (0, -41) is beyond it in y alone; D at (40, 5)
    lies on its upper edge, so beyond it; E at (-40, -5) on its lower edge, so in it. Grid token 2 sits on C and 4 on D,
    grid token 5 at (-39, -5), 1 m from E; ring token 16 sits on E, 17 at (0, -45), 4 m from C and 90 m from D (16:
    76 m from C, 90 m from D). Split: E goes to grid token 5 (1 m); C and D to the ring, 17-C plus 16-D (94 m) against
    17-D plus 16-C (166 m)."""
    placed = {2: (0.0, -41.0), 4: (40.0, 5.0), 5: (-39.0, -5.0), 16: (-40.0, -5.0), 17: (0.0, -45.0)}
    assert match_split(split_head(), placed, [(0.0, -41.0), (40.0, 5.0), (-40.0, -5.0)]) == {5: 2, 16: 1, 17: 0}


def test_split_matching_leaves_beyond_grid_targets_unmatched_when_there_are_more_than_ring_tokens():
    """Three targets beyond the grid, (45, 0), (50, 0) and (-50, 0), and two ring tokens on the first two; grid token 0
    sits on the third. No grid token may take it, so it stays unmatched; no target is in the grid, so no grid token
    is matched."""
    placed = {0: (-50.0, 0.0), 16: (45.0, 0.0), 17: (50.0, 0.0)}
    assert match_split(split_head(), placed, [(45.0, 0.0), (50.0, 0.0), (-50.0, 0.0)]) == {16: 0, 17: 1}


def test_split_matching_reaches_the_losses():
    """loss() on the first test's scene (decoder stubbed): split, the pairs 15-A and 16-B are each 2 m off in x, so the
    box loss is box_weight 0.25 x (2 + 2) / 2 targets = 0.5; unsplit, both pairs are exact and the box loss is 0. Both
    match tokens 15 and 16 to a car, so the class loss is the same."""
    frames = [rows((39.0, 0, 0.5, 2, 4, 1.5, 0, 0, 0, CAR, 1, 3), (41.0, 0, 0.5, 2, 4, 1.5, 0, 0, 0, CAR, 2, 3))] * 4
    out = {}
    for split in (True, False):
        head = split_head(split=split)
        box = token_boxes(18, {15: (41.0, 0.0), 16: (39.0, 0.0)})[None]
        head._decode = lambda outs: ([torch.zeros(1, 18, 10)], [box], torch.zeros(1, 18, C))
        head._future = lambda f, outs: torch.zeros(1, 18, head.num_future, 6)
        out[split] = head.loss(toy_outs(frames), None, None, [0, 2, 4, 6])
    assert abs(out[True]['loss_obj_box'].item() - 0.5) < 1e-5 and abs(out[False]['loss_obj_box'].item()) < 1e-6
    assert abs(out[True]['loss_obj_cls'].item() - out[False]['loss_obj_cls'].item()) < 1e-6   # same tokens, same classes


# ------------------------------------------------------------------ design 9t: the tokens in lockstep with the trunk's loop
def anchor_head(num_layers=2, **kw):
    head = ObjectTokenHead(num_queries=16, embed_dims=C, num_layers=num_layers, num_groups=G, num_points=P,
                           num_frames=T, anchor_attention=True, **kw)
    head.init_weights()
    return head


def loop_outs(L=6, A=5, n=4):
    """toy_outs with L trunk layers of A anchors (4 frames): layer l's features are filled with l + 1 in frame 0 and
    -1 in the other frames, its points' centres sit at x = (l + 1) / 10, y = z = 0.5 (normalised), all n points of an
    anchor at its centre."""
    outs = toy_outs([])
    feats, pts = [], []
    for l in range(L):
        f = torch.full((4, A, C), -1.0)
        f[0] = l + 1
        p = torch.full((4, A, n, 3), 0.5)
        p[..., 0] = (l + 1) / 10
        feats.append(f)
        pts.append(p)
    outs.update(all_query_feats=feats, all_refine_pts=pts, query_feat=feats[-1])
    return outs


def manual_kv(head, outs, layer):
    """Keys and values by hand: the anchor projection of frame 0's features, plus the position encoding of the
    centres for the keys."""
    v = head.anchor_proj(outs['all_query_feats'][layer][:1])
    centre = outs['all_refine_pts'][layer][:1].mean(2)
    return v + head.anchor_pos(centre), v


def test_each_token_layer_reads_a_trunk_layer_spread_over_the_loop():
    """round((l + 1) * L / T) - 1: 6 token layers on 6 trunk layers read layer l; 2 read layers 2 and 5; 3 read 1, 3
    and 5."""
    assert anchor_head(6, anchor_loop=True).loop_layers_for(6) == [0, 1, 2, 3, 4, 5]
    assert anchor_head(2, anchor_loop=True).loop_layers_for(6) == [2, 5]
    assert anchor_head(3, anchor_loop=True).loop_layers_for(6) == [1, 3, 5]


def test_anchor_loop_gives_each_token_layer_its_trunk_layers_frame_0_anchors_and_otherwise_the_last_layers():
    """Two token layers on a 6-layer trunk: with anchor_loop the anchors are layer 2's and layer 5's (frame 0's rows,
    keys and values as computed by hand); without it one pair, the last layer's, for every token layer."""
    torch.manual_seed(0)
    head = anchor_head(2, anchor_loop=True)
    outs = loop_outs()
    got = head._anchors(outs, 1)
    assert isinstance(got, list) and len(got) == 2
    for kv, layer in zip(got, (2, 5)):
        want = manual_kv(head, outs, layer)
        assert torch.allclose(kv[0], want[0]) and torch.allclose(kv[1], want[1])
    head.anchor_loop = False
    k, v = head._anchors(outs, 1)
    want = manual_kv(head, outs, 5)
    assert torch.allclose(k, want[0]) and torch.allclose(v, want[1])


def test_the_decoder_feeds_token_layer_l_its_own_anchors(monkeypatch):
    """With anchor_loop the decoder's layer l receives the l-th keys and values (layer 2's for the first token
    layer, layer 5's for the second); without it both receive the same pair (image sampling stubbed)."""
    monkeypatch.setattr(ObjectTokenLayer, 'sample', lambda self, feat, *a: feat.new_zeros(*feat.shape[:2], G, T * P, C // G))
    seen = []
    forward = ObjectTokenLayer.forward

    def recording(self, feat, box, anchors, *a):
        seen.append(anchors[1].detach().clone())
        return forward(self, feat, box, anchors, *a)
    monkeypatch.setattr(ObjectTokenLayer, 'forward', recording)
    torch.manual_seed(0)
    head = anchor_head(2, anchor_loop=True)
    outs = loop_outs()
    head._decode(outs)
    assert torch.allclose(seen[0], manual_kv(head, outs, 2)[1]) and torch.allclose(seen[1], manual_kv(head, outs, 5)[1])
    del seen[:]
    head.anchor_loop = False
    head._decode(outs)
    assert torch.equal(seen[0], seen[1]) and torch.allclose(seen[0], manual_kv(head, outs, 5)[1])


def test_anchor_grad_sends_the_tokens_gradient_into_the_read_layers_features_scaled_and_never_into_points(monkeypatch):
    """anchor_loop with two token layers reading trunk layers 2 and 5: at anchor_grad 0 no trunk feature or point gets
    a gradient; at 1 layers 2 and 5's frame-0 features do and no other layer's, nor any point; at 0.5 exactly half of
    the gradient at 1."""
    monkeypatch.setattr(ObjectTokenLayer, 'sample', lambda self, feat, *a: feat.new_zeros(*feat.shape[:2], G, T * P, C // G))
    grads = {}
    for g in (0.0, 1.0, 0.5):
        torch.manual_seed(0)
        head = anchor_head(2, anchor_loop=True, anchor_grad=g)
        outs = loop_outs()
        for t in outs['all_query_feats'] + outs['all_refine_pts']:
            t.requires_grad_(True)
        cls, box, feat = head._decode(outs)
        (feat.sum() + sum(c.sum() for c in cls)).backward()
        got = [f.grad for f in outs['all_query_feats']]
        assert all(p.grad is None for p in outs['all_refine_pts'])
        if g == 0.0:
            assert all(x is None or not x.abs().sum() for x in got)
        else:
            assert [l for l, x in enumerate(got) if x is not None and x.abs().sum() > 0] == [2, 5]
            assert all(x[1:].abs().sum() == 0 for x in (got[2], got[5]))                 # frame 0 only
        grads[g] = [None if x is None else x.clone() for x in got]
    assert all(torch.allclose(grads[0.5][l], 0.5 * grads[1.0][l]) for l in (2, 5))


# ------------------------------------------------------------- 22 Nov: the decoding kept at test time
def test_at_test_time_the_decoder_runs_once_per_sample_ring_setting_and_head_and_every_time_in_training(monkeypatch):
    """A head with 16 grid and 5 ring tokens (image sampling stubbed), in eval mode, on one sample's outs: token_boxes,
    predict and _decode itself together run the decoder once and get the decoder's own tensors; ring False runs it
    once more and decodes the 16 grid tokens; back to ring True nothing runs again. A second head with the same
    weights on the same outs gets its own decoding. In training every call runs the decoder, and what the test kept
    in outs is dropped."""
    monkeypatch.setattr(ObjectTokenLayer, 'sample', lambda self, feat, *a: feat.new_zeros(*feat.shape[:2], G, T * P, C // G))
    torch.manual_seed(0)
    head = small_head(det_range=56.0, ring_queries=5)
    twin = small_head(det_range=56.0, ring_queries=5)
    twin.load_state_dict(head.state_dict())
    runs = []
    for h in (head, twin):
        h._decoder = lambda outs, h=h, run=h._decoder: runs.append(h) or run(outs)
    head.eval()
    twin.eval()
    outs = toy_outs([])
    want = ObjectTokenHead._decoder(head, outs)                                 # the decoder itself, not counted
    head.token_boxes(outs)
    head.predict(outs, [dict(sem_pred=np.zeros(3, np.uint8))], steps=[0, 2, 4, 6])
    got = head._decode(outs)
    assert runs == [head] and got[2].shape == (1, 21, C)
    for a, b in zip(want[0] + want[1] + [want[2]], got[0] + got[1] + [got[2]]):
        assert torch.equal(a, b)
    head.test_cfg['ring'] = False
    grid = head._decode(outs)
    assert runs == [head, head] and grid[2].shape == (1, 16, C)
    head.test_cfg['ring'] = True
    assert head._decode(outs) is got and runs == [head, head]
    other = twin._decode(outs)
    assert runs == [head, head, twin] and other is not got and torch.equal(other[2], got[2])
    head.train()
    head._decode(outs)
    head._decode(outs)
    assert runs == [head, head, twin, head, head] and 'obj_decoded_test' not in outs


def test_the_canvas_boxes_and_predict_read_the_same_decoding():
    """A decoder whose n-th run puts token 0 (a car, the surest token) at x = n metres: at test time token_boxes (the
    canvas's boxes) and predict both read the first run, so the canvas's box and the saved centre are both at x = 1
    (before 22 Nov predict ran the decoder again and saved x = 2)."""
    head = small_head()
    calls = []
    cls = torch.full((1, 16, 10), -10.0)
    cls[0, 0, CAR - 1] = 10.0

    def decoder(outs):
        calls.append(len(calls) + 1)
        box = torch.zeros(1, 16, 10)
        box[0, :, 7] = 1.0
        box[0, 0, 0] = float(calls[-1])
        return [cls], [box], torch.zeros(1, 16, C)
    head._decoder = decoder
    head.eval()
    outs = toy_outs([])
    tok = head.token_boxes(outs)[0]
    saved = head.predict(outs, [dict(sem_pred=np.zeros(3, np.uint8))], steps=[0, 2, 4, 6])[0]['obj_boxes']
    assert calls == [1]
    assert float(tok['boxes'][0, 0, 0]) == 1.0
    assert int(saved['tokens'][0]) == 0 and float(saved['centres'][0, 0]) == 1.0

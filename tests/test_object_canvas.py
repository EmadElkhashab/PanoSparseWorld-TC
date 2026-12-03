"""Tests of the object canvas and the refiner's second stage that reads it (design 6's test, 11 Nov;
models/panoptic/object_canvas.py). Run from the repo root: pytest -q tests/test_object_canvas.py"""
import math

import numpy as np
import pytest
import torch

from models.panoptic.object_canvas import CanvasStage, box_canvas
from models.panoptic.object_token_head import ObjectTokenHead
from models.panoptic.voxel_refiner import VoxelRefiner

FREE, K = 17, 10
CAR, PED, CONE = 0, 8, 9                       # 0-based object classes, as the head's labels
RANGE, GRID = (-4.0, -4.0, -2.0, 4.0, 4.0, 4.4), (20, 20, 16)   # 0.4 m cells; centres at -3.8, -3.4, ..., 3.8


def box(x, y, z, w, length, h, yaw):
    return [x, y, z, math.log(w), math.log(length), math.log(h), math.sin(yaw), math.cos(yaw), 0.0, 0.0]


def draw(boxes, scores, labels, exist=None, **kw):
    b = torch.tensor(boxes, dtype=torch.float32).view(-1, 10)
    e = torch.ones(len(b)) if exist is None else torch.tensor(exist, dtype=torch.float32)
    return box_canvas(b, torch.tensor(scores, dtype=torch.float32), torch.tensor(labels), e, RANGE, GRID, K, **kw)


def test_canvas_of_one_box_has_hand_computed_cells_and_values():
    """A car 3.0 m long and 1.4 m wide at (1.0, -0.6), heading along +x: its footprint spans x from -0.5 to 2.5 and y
    from -1.3 to 0.1, so it holds the cell centres x = -0.2 .. 2.2 (indices 9 .. 15) and y = -1.0, -0.6, -0.2 (indices
    7 .. 9), and no others. The class channel holds its score there; u runs from -0.8 at the rear cell to 0.8 at the
    front one ((x - 1.0) / 1.5), v from -0.571 to 0.571 ((y + 0.6) / 0.7); its bottom at -0.25 m and top at 1.25 m are
    0.2734 and 0.5078 of the grid's height (-2.0 to 4.4 m); the last channel holds its existence probability."""
    c = draw([box(1.0, -0.6, 0.5, 1.4, 3.0, 1.5, 0.0)], [0.7], [CAR], [0.6])
    on = torch.zeros(20, 20, dtype=torch.bool)
    on[9:16, 7:10] = True
    assert c.shape == (K + 5, 20, 20)
    assert torch.equal(c[CAR] > 0, on) and torch.allclose(c[CAR][on], torch.tensor(0.7))
    assert not c[[k for k in range(K) if k != CAR]].any() and not c[:, ~on].any()
    u = torch.tensor([-0.8, -8 / 15, -4 / 15, 0.0, 4 / 15, 8 / 15, 0.8])
    assert torch.allclose(c[K][9:16, 7:10], u[:, None].expand(7, 3), atol=1e-5)
    v = torch.tensor([-4 / 7, 0.0, 4 / 7])
    assert torch.allclose(c[K + 1][9:16, 7:10], v[None].expand(7, 3), atol=1e-5)
    assert torch.allclose(c[K + 2][on], torch.tensor(1.75 / 6.4)) and torch.allclose(c[K + 3][on], torch.tensor(3.25 / 6.4))
    assert torch.allclose(c[K + 4][on], torch.tensor(0.6))


def test_canvas_follows_the_heading():
    """The same car turned to head along +y holds x = 0.6, 1.0, 1.4 (indices 11 .. 13) and y = -1.8 .. 0.6 (indices
    5 .. 11); u now grows with y, and v falls with x (the box's left is -x)."""
    c = draw([box(1.0, -0.6, 0.5, 1.4, 3.0, 1.5, math.pi / 2)], [0.7], [CAR])
    on = torch.zeros(20, 20, dtype=torch.bool)
    on[11:14, 5:12] = True
    assert torch.equal(c[CAR] > 0, on)
    assert torch.allclose(c[K][12, 5:12], torch.tensor([-0.8, -8 / 15, -4 / 15, 0.0, 4 / 15, 8 / 15, 0.8]), atol=1e-5)
    assert torch.allclose(c[K + 1][11:14, 8], torch.tensor([4 / 7, 0.0, -4 / 7]), atol=1e-5)


def brute_force(boxes, scores, labels, exist, score_thr=0.1, exist_thr=0.3):
    """box_canvas cell by cell, with its own geometry (numpy, no shared helper)."""
    out = np.zeros((K + 5, GRID[0], GRID[1]), np.float64)
    best = np.zeros(GRID[:2])
    for b, s, k, e in zip(boxes, scores, labels, exist):
        if s < score_thr or e < exist_thr:
            continue
        w, l, h = (math.exp(v) for v in b[3:6])
        yaw = math.atan2(b[6], b[7])
        half_l, half_w = max(l / 2, 0.4 * math.sqrt(0.5)), max(w / 2, 0.4 * math.sqrt(0.5))
        for i in range(GRID[0]):
            for j in range(GRID[1]):
                dx, dy = -4.0 + (i + 0.5) * 0.4 - b[0], -4.0 + (j + 0.5) * 0.4 - b[1]
                along = dx * math.cos(yaw) + dy * math.sin(yaw)
                across = -dx * math.sin(yaw) + dy * math.cos(yaw)
                if abs(along) > half_l or abs(across) > half_w:
                    continue
                out[k, i, j] = max(out[k, i, j], s)
                if s > best[i, j]:
                    best[i, j] = s
                    out[K:, i, j] = [along / half_l, across / half_w, min(max((b[2] - h / 2 + 2.0) / 6.4, 0), 1),
                                     min(max((b[2] + h / 2 + 2.0) / 6.4, 0), 1), e]
    return out


def test_canvas_equals_a_cell_by_cell_loop_over_yawed_overlapping_boxes():
    """Twelve boxes of three classes at random places and headings, some overlapping, some partly outside the grid,
    one below the score threshold and one that does not exist in the frame: the canvas equals a loop over cells
    written apart from it. Where boxes overlap, each class keeps its own best score and the surest box gives the
    box channels."""
    rng = np.random.RandomState(0)
    sizes = {CAR: (1.8, 4.2, 1.5), PED: (0.7, 0.7, 1.7), CONE: (0.4, 0.4, 0.7)}
    labels = [CAR, CAR, CAR, PED, PED, CONE, CONE, CAR, PED, CAR, CONE, CAR]
    boxes = [box(*rng.uniform(-4.4, 4.4, 2), rng.uniform(-1, 1), *sizes[k], rng.uniform(-math.pi, math.pi)) for k in labels]
    boxes[1][:2] = [boxes[0][0] + 0.9, boxes[0][1] + 0.5]          # a car across another
    boxes[3][:2] = boxes[0][:2]                                    # a pedestrian inside a car's footprint
    scores = rng.uniform(0.15, 0.95, 12).tolist()
    exist = rng.uniform(0.35, 1.0, 12).tolist()
    scores[7], exist[8] = 0.05, 0.2
    got = draw(boxes, scores, labels, exist).numpy()
    want = brute_force(boxes, scores, labels, exist)
    assert np.abs(got - want).max() < 1e-5
    shared = (want[CAR] > 0) & (want[PED] > 0)
    assert shared.any() and (want[:K] > 0).sum() > 100             # the scene does have overlaps and many drawn cells
    assert not draw([boxes[7]], [scores[7]], [labels[7]]).any() and not draw([boxes[8]], [0.9], [PED], [exist[8]]).any()


def test_a_box_smaller_than_a_cell_still_marks_the_cell_of_its_centre():
    """A 0.4 m cone can lie between the cell centres at any heading (a 0.4 m cell's centre is up to 0.28 m from a
    point in it). Its footprint is widened to a cell's diagonal, so the cell its centre is in is always marked."""
    rng = np.random.RandomState(1)
    for _ in range(200):
        x, y = rng.uniform(-3.9, 3.9, 2)
        c = draw([box(x, y, 0.0, 0.4, 0.4, 0.7, rng.uniform(-math.pi, math.pi))], [0.5], [CONE])
        assert c[CONE, int((x + 4.0) / 0.4), int((y + 4.0) / 0.4)] == 0.5


def stage(hidden=16, arms=('canvas', 'ctrl'), grid=(12, 12, 4), bev_dims=6, **kw):
    s = CanvasStage(num_classes=17, num_things=K, bev_dims=bev_dims, hidden=hidden, blocks=2, grid=grid,
                    pc_range=(-2.4, -2.4, -1.0, 2.4, 2.4, 0.6), arms=arms, **kw)
    s.init_weights()
    return s


def stage_inputs(N, grid=(12, 12, 4), bev_dims=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    X, Y, Z = grid
    return (torch.randn(N, bev_dims, X, Y, generator=g), torch.randn(N, X, Y, Z, generator=g),
            torch.randn(N, 17, X, Y, Z, generator=g), torch.rand(N, K + 5, X, Y, generator=g))


def test_an_untrained_stage_returns_the_refiners_logits_exactly():
    s = stage()
    bev, occ, cls, canvas = stage_inputs(8)
    for arm in ('canvas', 'ctrl'):
        o, c = s(bev, occ, cls, canvas, 4, arm)
        assert torch.equal(o, occ) and torch.equal(c, cls)


def test_each_arm_reads_the_features_the_time_of_each_frame_and_only_canvas_reads_the_canvas():
    """What reaches an arm's first layer, for 2 samples and 4 frames in the refiner's frame-major order (row t * 2 + b):
    the BEV features, then the canvas (zeros in arm 'ctrl'), then the frame's time t / 3. With the last layer no longer
    zero, the canvas changes arm 'canvas' and not arm 'ctrl', and the change lands on the right height and class: the
    layer's channel (1 + class) * Z + height is read back as [N, 1 + S, X, Y, Z]."""
    s = stage()
    bev, occ, cls, canvas = stage_inputs(8)
    seen = {}
    for arm in ('canvas', 'ctrl'):
        s.nets[arm][0].register_forward_hook(lambda m, inp, out, arm=arm: seen.__setitem__(arm, inp[0]))
        s(bev, occ, cls, canvas, 4, arm)
        x = seen[arm]
        assert torch.equal(x[:, :6], bev)
        assert torch.equal(x[:, 6:-1], canvas if arm == 'canvas' else torch.zeros_like(canvas))
        want = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]) / 3
        assert torch.allclose(x[:, -1], want[:, None, None].expand(8, 12, 12))
    torch.manual_seed(0)
    for net in s.nets.values():
        torch.nn.init.normal_(net[-1].weight, std=0.5)
    other = canvas.flip(0)
    assert torch.equal(s(bev, occ, cls, canvas, 4, 'ctrl')[0], s(bev, occ, cls, other, 4, 'ctrl')[0])
    assert not torch.allclose(s(bev, occ, cls, canvas, 4, 'canvas')[0], s(bev, occ, cls, other, 4, 'canvas')[0])
    # the output layout: only the last layer's channel for (class logit 5, height 2) set
    for net in s.nets.values():
        torch.nn.init.zeros_(net[-1].weight)
        torch.nn.init.zeros_(net[-1].bias)
    with torch.no_grad():
        s.nets['canvas'][-1].bias[(1 + 5) * 4 + 2] = 1.0
        s.nets['canvas'][-1].bias[0 * 4 + 3] = 2.0
    o, c = s(bev, occ, cls, canvas, 4, 'canvas')
    d_cls, d_occ = c - cls, o - occ
    assert torch.allclose(d_cls[:, 5, :, :, 2], torch.ones(8, 12, 12))
    assert torch.allclose(d_occ[..., 3], torch.full((8, 12, 12), 2.0))
    d_cls[:, 5, :, :, 2], d_occ[..., 3] = 0, 0
    assert d_cls.abs().max() < 1e-6 and d_occ.abs().max() < 1e-6


def test_canvases_are_stacked_frame_major_from_each_samples_boxes_in_each_frame():
    """Two samples, three frames, one token each that moves 0.8 m per frame along x (sample 0) or y (sample 1), and
    that does not exist in sample 1's last frame: row t * 2 + b of the stack is the canvas of sample b's boxes at
    frame t."""
    s = stage()
    tokens = []
    for b in range(2):
        frames = torch.tensor([box(0.8 * t * (b == 0), 0.8 * t * (b == 1), 0.0, 0.6, 0.6, 1.0, 0.3) for t in range(3)])
        tokens.append(dict(boxes=frames[None], score=torch.tensor([0.8]), label=torch.tensor([PED]),
                           exist=torch.tensor([[1.0, 0.9, 0.9 if b == 0 else 0.1]])))
    c = s.canvas(tokens, 3)
    assert c.shape == (6, K + 5, 12, 12)
    for t in range(3):
        for b in range(2):
            want = box_canvas(tokens[b]['boxes'][:, t], tokens[b]['score'], tokens[b]['label'], tokens[b]['exist'][:, t],
                              s.pc_range, s.grid, K)
            assert torch.equal(c[t * 2 + b], want)
            centre = (6 + 2 * t, 6) if b == 0 else (6, 6 + 2 * t)          # 0.8 m = 2 cells; (0, 0) is cell 6's corner
            assert (c[t * 2 + b, PED, centre[0], centre[1]] > 0) == (not (b == 1 and t == 2))
    assert not c[5].any()


def toy_refiner(grid=(12, 12, 4)):
    return VoxelRefiner(num_classes=17, embed_dims=8, feat_dims=2, hidden=16, grid=grid,
                        pc_range=(-2.4, -2.4, -1.0, 2.4, 2.4, 0.6))


def test_losses_are_the_refiners_on_each_arms_logits_and_train_the_stage_alone():
    """Both arms' losses equal the refiner's own losses on its logits while the stage is untrained (its change is
    zero). Their gradients reach every arm's last layer, and nothing of the frozen model's features. The refiner's own
    losses are also returned for the log, under names without 'loss' (mmdet sums the entries whose name has it) and
    without a gradient."""
    s, refiner = stage(), toy_refiner()
    bev, occ, cls, _ = stage_inputs(4)
    feats = [f.requires_grad_() for f in (bev, occ, cls)]
    g = torch.Generator().manual_seed(1)
    sem = torch.randint(0, 18, (4, 12, 12, 4), generator=g)
    mask = torch.rand(4, 12, 12, 4, generator=g) < 0.8
    tokens = [dict(boxes=torch.tensor([box(0.2, 0.2, 0.0, 0.8, 1.6, 1.0, 0.5)] * 2)[None], score=torch.tensor([0.9]),
                   label=torch.tensor([CAR]), exist=torch.ones(1, 2)) for _ in range(2)]
    losses = s.loss(refiner, feats, tokens, sem, mask)
    own = refiner.loss(None, sem, mask, logits=(occ, cls))
    trained = {k: v for k, v in losses.items() if 'loss' in k}
    logged = {k: v for k, v in losses.items() if 'loss' not in k}
    assert set(trained) == {f'{arm}.{k}' for arm in ('canvas', 'ctrl') for k in own}
    assert set(logged) == {'base.refine_occ', 'base.refine_cls'} and not any(v.requires_grad for v in logged.values())
    for k, v in own.items():
        assert torch.allclose(logged['base.' + k[5:]], v)
        for arm in ('canvas', 'ctrl'):
            assert torch.allclose(trained[f'{arm}.{k}'], v)
    sum(trained.values()).backward()
    assert all(f.grad is None for f in feats)
    for net in s.nets.values():
        assert net[-1].weight.grad.abs().sum() > 0 and net[-1].bias.grad.abs().sum() > 0


def toy_scene(rng, grid=(12, 12, 4), lo=(-2.4, -2.4, -1.0), n_frames=2):
    """A scene the refiner knows nothing about: its occupancy logits say free everywhere and its features are noise.
    One to two objects per frame (cars 0.9 x 1.9 x 0.8 m and pedestrians 0.5 x 0.5 x 1.2 m at random places and
    headings); the labels hold each object's class on the voxels whose centres lie in its box (computed here, apart
    from box_canvas), free elsewhere. The tokens: the objects' boxes with scores of 0.5 to 0.9, and two more tokens
    under the score threshold at random places."""
    X, Y, Z = grid
    sem = np.full((n_frames, X, Y, Z), FREE, np.int64)
    boxes = np.zeros((4, n_frames, 10), np.float32)
    boxes[..., 7] = 1.0
    score, label = np.array([0.0, 0.0, 0.05, 0.05], np.float32), np.zeros(4, np.int64)
    n = rng.randint(1, 3)
    for q in range(4):
        k = [CAR, PED][rng.randint(2)]
        w, l, h = (0.9, 1.9, 0.8) if k == CAR else (0.5, 0.5, 1.2)
        label[q] = k
        if q < n:
            score[q] = rng.uniform(0.5, 0.9)
        for t in range(n_frames):
            x, y, yaw = rng.uniform(-1.6, 1.6), rng.uniform(-1.6, 1.6), rng.uniform(-math.pi, math.pi)
            z = lo[2] + h / 2
            boxes[q, t] = box(x, y, z, w, l, h, yaw)
            if q >= n:
                continue
            for i in range(X):
                for j in range(Y):
                    dx, dy = lo[0] + (i + 0.5) * 0.4 - x, lo[1] + (j + 0.5) * 0.4 - y
                    along, across = dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)
                    if abs(along) <= l / 2 and abs(across) <= w / 2:
                        for m in range(Z):
                            if abs(lo[2] + (m + 0.5) * 0.4 - z) <= h / 2:
                                sem[t, i, j, m] = k + 1
    tokens = [dict(boxes=torch.from_numpy(boxes), score=torch.from_numpy(score), label=torch.from_numpy(label),
                   exist=torch.ones(4, n_frames))]
    g = torch.Generator().manual_seed(int(rng.randint(1 << 30)))
    feats = (torch.randn(n_frames, 6, X, Y, generator=g), torch.full((n_frames, X, Y, Z), -3.0),
             torch.zeros(n_frames, 17, X, Y, Z))
    return feats, tokens, torch.from_numpy(sem)


def object_iou(s, refiner, scenes, arm):
    """Over scenes: the IoU of the voxels an arm calls occupied with the objects' voxels, and the share of the
    objects' voxels that get their class."""
    inter = union = right = total = 0
    for feats, tokens, sem in scenes:
        r = s.refined(refiner, feats, tokens, arm)
        occ, cls = r['occupied'], r['cls'].argmax(1)
        obj = sem != FREE
        inter, union = inter + int((occ & obj).sum()), union + int((occ | obj).sum())
        right, total = right + int((cls[obj] == sem[obj]).sum()), total + int(obj.sum())
    return inter / max(union, 1), right / max(total, 1)


def test_the_canvas_arm_learns_objects_the_refiner_misses_on_scenes_it_did_not_train_on():
    """Trained on a new random scene every step, the arm with the canvas finds the objects of 30 scenes drawn
    afterwards (occupancy IoU above 0.85, the right class on over 95% of their voxels; measured over five seeds: 0.91
    to 0.95 and 0.99), from the boxes alone: the
    refiner's logits call everything free and its features are noise. The arm without the canvas has nothing to find
    them by and stays under an IoU of 0.1. The labels are computed in this file from the boxes, so a canvas that put
    a box on the wrong cells, or drew the tokens under the threshold, would not reach this."""
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    s, refiner = stage(hidden=32), toy_refiner()
    opt = torch.optim.Adam(s.parameters(), lr=3e-3)
    for step in range(800):
        if step == 500:
            opt.param_groups[0]['lr'] = 5e-4
        feats, tokens, sem = toy_scene(rng)
        losses = s.loss(refiner, feats, tokens, sem, torch.ones_like(sem, dtype=torch.bool))
        loss = sum(v for k, v in losses.items() if 'loss' in k)
        opt.zero_grad()
        loss.backward()
        opt.step()
    scenes = [toy_scene(rng) for _ in range(30)]
    iou, acc = object_iou(s, refiner, scenes, 'canvas')
    ctrl_iou, _ = object_iou(s, refiner, scenes, 'ctrl')
    assert iou > 0.85 and acc > 0.95, (iou, acc)
    assert ctrl_iou < 0.1, ctrl_iou


def test_token_boxes_are_what_predict_decodes_each_in_its_frames_ego_frame(monkeypatch):
    """The head's token_boxes against hand-computed values, the ego driving 0.5 m per frame along x and turning by
    0.1 rad per frame. Token 0: a car at (4, 1), heading 0.3, that the forecast moves by (1, 0.5) per frame; token 1:
    a pedestrian at (-2, 3) that stays. In frame t's ego frame a centre c of the current frame is R(-0.1 t)(c -
    (0.5 t, 0)), and the heading falls by 0.1 t. Scores, classes and existence are the head's; the boxes at 0 s and
    the future centres agree with what predict saves (obj_boxes, in the current ego frame)."""
    head = ObjectTokenHead(num_queries=4, embed_dims=16, num_layers=1, num_groups=2, num_points=2, num_frames=2,
                           anchor_attention=False)
    head.init_weights()
    b = torch.tensor([box(4.0, 1.0, 0.5, 1.9, 4.2, 1.5, 0.3), box(-2.0, 3.0, 0.4, 0.7, 0.7, 1.7, 1.0),
                      box(60.0, 60.0, 0.0, 1.0, 1.0, 1.0, 0.0), box(60.0, 60.0, 0.0, 1.0, 1.0, 1.0, 0.0)])
    logits = torch.full((4, 10), -10.0)
    logits[0, CAR], logits[1, PED] = math.log(0.8 / 0.2), math.log(0.6 / 0.4)
    fut = torch.zeros(4, 3, 6)
    fut[:, :, 3:5], fut[:, :, 5] = b[:, None, 6:8], 3.0
    fut[0, :, 0] = torch.tensor([1.0, 2.0, 3.0])
    fut[0, :, 1] = torch.tensor([0.5, 1.0, 1.5])
    fut[1, 2, 5] = -3.0
    monkeypatch.setattr(head, '_decode', lambda outs: ([logits[None]], [b[None]], torch.zeros(1, 4, 16)))
    monkeypatch.setattr(head, '_future', lambda feat, outs: fut[None])

    def pose(t):
        a = 0.1 * t
        return torch.tensor([[math.cos(a), -math.sin(a), 0, 0.5 * t], [math.sin(a), math.cos(a), 0, 0],
                             [0, 0, 1, 0], [0, 0, 0, 1]])[None]
    outs = dict(fut2cur=[pose(t) for t in range(4)])
    tok = head.token_boxes(outs)
    assert len(tok) == 1
    tok = tok[0]
    assert torch.allclose(tok['score'][:2], torch.tensor([0.8, 0.6])) and tok['label'][:2].tolist() == [CAR, PED]
    assert torch.allclose(tok['exist'][0], torch.tensor([1.0, 0.9526, 0.9526, 0.9526]), atol=1e-4)
    assert torch.allclose(tok['exist'][1], torch.tensor([1.0, 0.9526, 0.9526, 0.0474]), atol=1e-4)
    for t in range(4):
        a = -0.1 * t
        for q, (cx, cy, yaw) in enumerate(((4.0 + 1.0 * t, 1.0 + 0.5 * t, 0.3), (-2.0, 3.0, 1.0))):
            dx, dy = cx - 0.5 * t, cy
            want = (dx * math.cos(a) - dy * math.sin(a), dx * math.sin(a) + dy * math.cos(a))
            got = tok['boxes'][q, t]
            assert torch.allclose(got[:2], torch.tensor(want), atol=1e-5), (q, t)
            assert abs(math.atan2(float(got[6]), float(got[7])) - (yaw - 0.1 * t)) < 1e-5
            assert torch.allclose(got[3:6], b[q, 3:6])
    saved = head.predict(outs, [dict(sem_pred=np.zeros(0, np.uint8)) for _ in range(4)], [0, 2, 4, 6])[0]['obj_boxes']
    order = saved['tokens'].tolist()
    for q in (0, 1):
        k = order.index(q)
        assert np.allclose(saved['centres'][k], tok['boxes'][q, 0, :3].numpy(), atol=1e-5)
        assert np.isclose(saved['scores'][k], float(tok['score'][q])) and saved['classes'][k] == int(tok['label'][q]) + 1
        assert np.allclose(saved['future_exist'][k], tok['exist'][q, 1:].numpy(), atol=1e-6)
        for t in (1, 2, 3):   # predict's future centres are in the current ego frame: moved into frame t they agree
            c = torch.tensor(saved['future_centres'][k][t - 1])
            inv = torch.linalg.inv(pose(t)[0])
            assert torch.allclose(c @ inv[:3, :3].T + inv[:3, 3], tok['boxes'][q, t, :3], atol=1e-5)


def test_still_tokens_keep_their_0s_box_in_every_future_frame_and_the_others_their_forecast(monkeypatch):
    """test_cfg still_below (a hand rule): the ego drives 0.5 m per frame along x and turns by 0.1 rad per frame. Token
    0, a car at (4, 1) heading 0.3, is 0.3 m/s slow; the forecast would move it by (1, 0.5) per frame and turn it to
    1.2 rad. Token 1, a pedestrian at (-2, 3) heading 1.0, walks at 0.67 m/s; the forecast moves it by (-1, 0.5) per
    frame, heading 2.0. With still_below 0.5 the car's box in frame t is its 0 s box seen from there, R(-0.1 t)((4, 1)
    - (0.5 t, 0)) with heading 0.3 - 0.1 t, and the pedestrian's is the forecast's. Without the rule both follow the
    forecast. Existence stays the head's, and predict saves the same future centres."""
    head = ObjectTokenHead(num_queries=2, embed_dims=16, num_layers=1, num_groups=2, num_points=2, num_frames=2,
                           anchor_attention=False)
    head.init_weights()
    b = torch.tensor([box(4.0, 1.0, 0.5, 1.9, 4.2, 1.5, 0.3), box(-2.0, 3.0, 0.4, 0.7, 0.7, 1.7, 1.0)])
    b[0, 8:10], b[1, 8:10] = torch.tensor([0.18, 0.24]), torch.tensor([0.3, 0.6])
    logits = torch.full((2, 10), -10.0)
    logits[0, CAR], logits[1, PED] = 2.0, 1.0
    fut = torch.zeros(2, 3, 6)
    steps = torch.tensor([1.0, 2.0, 3.0])
    fut[0, :, 0], fut[0, :, 1], fut[0, :, 3], fut[0, :, 4] = steps, 0.5 * steps, math.sin(1.2), math.cos(1.2)
    fut[1, :, 0], fut[1, :, 1], fut[1, :, 3], fut[1, :, 4] = -steps, 0.5 * steps, math.sin(2.0), math.cos(2.0)
    fut[:, :, 5] = torch.tensor([[3.0, 3.0, -3.0], [3.0, -3.0, 3.0]])
    monkeypatch.setattr(head, '_decode', lambda outs: ([logits[None]], [b[None]], torch.zeros(1, 2, 16)))
    monkeypatch.setattr(head, '_future', lambda feat, outs: fut[None].clone())

    def pose(t):
        a = 0.1 * t
        return torch.tensor([[math.cos(a), -math.sin(a), 0, 0.5 * t], [math.sin(a), math.cos(a), 0, 0],
                             [0, 0, 1, 0], [0, 0, 0, 1]])[None]
    outs = dict(fut2cur=[pose(t) for t in range(4)])
    forecast = {0: lambda t: (4.0 + t, 1.0 + 0.5 * t, 1.2 if t else 0.3),
                1: lambda t: (-2.0 - t, 3.0 + 0.5 * t, 2.0 if t else 1.0)}
    for still, want in ((0.5, {0: lambda t: (4.0, 1.0, 0.3), 1: forecast[1]}), (None, forecast),
                        (0.7, {0: lambda t: (4.0, 1.0, 0.3), 1: lambda t: (-2.0, 3.0, 1.0)})):
        head.test_cfg['still_below'] = still
        assert head.boxes_key() == (repr(still), '0.5', 'True')    # still_below, moving_thr, ring
        tok = head.token_boxes(outs)[0]
        for q in (0, 1):
            for t in range(4):
                cx, cy, yaw = want[q](t)
                a, dx = -0.1 * t, cx - 0.5 * t
                got = tok['boxes'][q, t]
                assert torch.allclose(got[:2], torch.tensor([dx * math.cos(a) - cy * math.sin(a),
                                                             dx * math.sin(a) + cy * math.cos(a)]), atol=1e-5), (still, q, t)
                assert abs(math.atan2(float(got[6]), float(got[7])) - (yaw - 0.1 * t)) < 1e-5, (still, q, t)
                assert torch.allclose(got[2:6], b[q, 2:6])
        assert torch.allclose(tok['exist'], torch.tensor([[1.0, 0.9526, 0.9526, 0.0474], [1.0, 0.9526, 0.0474, 0.9526]]),
                              atol=1e-4)
        saved = head.predict(outs, [dict(sem_pred=np.zeros(0, np.uint8)) for _ in range(4)], [0, 2, 4, 6])[0]['obj_boxes']
        for k, q in enumerate(saved['tokens'].tolist()):
            for t in (1, 2, 3):
                assert np.allclose(saved['future_centres'][k][t - 1][:2], want[q](t)[:2], atol=1e-5), (still, q, t)
                assert abs(float(saved['future_yaw'][k][t - 1]) - want[q](t)[2]) < 1e-5


def test_the_test_path_draws_the_canvas_again_only_for_a_setting_that_changes_the_boxes():
    """SparseWorldPanoptic.refined_for on one forward pass (infer_sweep.py decodes several settings from it): the
    refiner's features are computed once; the tokens' boxes once per value of the head's box options (boxes_key), so a
    setting that moves the boxes gives the stage its own canvas and a repeated one reuses the first; canvas_arm None
    gives the refiner's own forecast."""
    from models.sparse_world_panoptic import SparseWorldPanoptic
    calls = dict(features=0, boxes=0)

    class Refiner:
        def features(self, outs):
            calls['features'] += 1
            return ('bev', 'occ', 'cls')

        def as_refined(self, bev, occ, cls, grad=1.0):
            return ('own', bev, occ, cls)

    class Head:
        test_cfg = dict(still_below=None)

        def boxes_key(self):
            return (repr(self.test_cfg.get('still_below')),)

        def token_boxes(self, outs):
            calls['boxes'] += 1
            assert outs['refined'] == ('own', 'bev', 'occ', 'cls')
            return ('boxes', self.test_cfg['still_below'])

    class Stage:
        test_arm = 'canvas'

        def refined(self, refiner, feats, tokens, arm):
            return ('stage', feats, tokens, arm)

    det = object.__new__(SparseWorldPanoptic)
    torch.nn.Module.__init__(det)
    det.voxel_refiner, det.instance_head, det.canvas_stage = Refiner(), Head(), Stage()
    outs = {}
    feats = ('bev', 'occ', 'cls')
    assert det.refined_for(outs) == ('stage', feats, ('boxes', None), 'canvas')
    det.instance_head.test_cfg = dict(still_below=0.5)
    assert det.refined_for(outs) == ('stage', feats, ('boxes', 0.5), 'canvas')
    det.instance_head.test_cfg = dict(still_below=None, canvas_arm='ctrl')
    assert det.refined_for(outs) == ('stage', feats, ('boxes', None), 'ctrl')
    det.instance_head.test_cfg = dict(still_below=0.5, canvas_arm=None)
    assert det.refined_for(outs) == ('own', 'bev', 'occ', 'cls')
    assert calls == dict(features=1, boxes=2)


@pytest.mark.parametrize('quality', [0.25, 0.9])
def test_token_scores_carry_the_quality_of_a_head_that_has_one(monkeypatch, quality):
    head = ObjectTokenHead(num_queries=2, embed_dims=16, num_layers=1, num_groups=2, num_points=2, num_frames=2,
                           anchor_attention=False, masks=True, bev_dims=8, num_freqs=0, quality_weight=1.0)
    head.init_weights()
    b = torch.tensor([box(4.0, 1.0, 0.5, 1.9, 4.2, 1.5, 0.3), box(-2.0, 3.0, 0.4, 0.7, 0.7, 1.7, 1.0)])
    logits = torch.full((2, 10), -10.0)
    logits[0, CAR], logits[1, PED] = math.log(0.8 / 0.2), math.log(0.6 / 0.4)
    monkeypatch.setattr(head, '_decode', lambda outs: ([logits[None]], [b[None]], torch.zeros(1, 2, 16)))
    monkeypatch.setattr(head, '_future', lambda feat, outs: torch.zeros(1, 2, 3, 6))
    last = [m for m in head.quality.modules() if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():   # the quality head's output: the last layer's bias
        last.weight.zero_()
        last.bias.fill_(math.log(quality / (1 - quality)))
    tok = head.token_boxes(dict(fut2cur=[torch.eye(4)[None] for _ in range(4)]))[0]
    assert torch.allclose(tok['score'], torch.tensor([0.8, 0.6]) * quality, atol=1e-6)


# ---------------------------------------------------------------- design 6: the stage trained with the model
def one_car(x):
    """Per sample (two) one token: a car at (x, 0.2) in both frames."""
    return [dict(boxes=torch.tensor([box(x, 0.2, 0.0, 0.8, 1.6, 1.0, 0.5)] * 2)[None], score=torch.tensor([0.9]),
                 label=torch.tensor([CAR]), exist=torch.ones(1, 2)) for _ in range(2)]


def labels(n, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 18, (n, 12, 12, 4), generator=g), torch.rand(n, 12, 12, 4, generator=g) < 0.8


def test_joint_losses_are_the_refiners_on_the_test_arms_corrected_logits_and_leave_the_refiner_alone():
    """CanvasStage.joint, the stage's part of a training step of the whole model. Untrained, it returns the refiner's
    logits and the refiner's own losses, under names mmdet sums ('loss' in them), for the stage's test arm only; the
    gradient reaches that arm and nothing of the refiner's features. With a last layer that is no longer zero, the
    logits are the arm's forward pass on the canvas of the tokens it was given (computed apart here), the losses are
    the refiner's on those logits, and a box at another place gives another correction."""
    refiner = toy_refiner()
    bev, occ, cls, _ = stage_inputs(4)
    sem, mask = labels(4)
    own = refiner.loss(None, sem, mask, logits=(occ, cls))
    for arm, other in (('canvas', 'ctrl'), ('ctrl', 'canvas')):
        s = stage(test_arm=arm)
        feats = [f.clone().requires_grad_() for f in (bev, occ, cls)]
        losses, logits = s.joint(refiner, feats, one_car(0.2), sem, mask)
        assert torch.equal(logits[0], occ) and torch.equal(logits[1], cls)
        assert set(losses) == {f'{arm}.{k}' for k in own} and all('loss' in k for k in losses)
        for k, v in own.items():
            assert torch.allclose(losses[f'{arm}.{k}'], v)
        sum(losses.values()).backward()
        assert all(f.grad is None for f in feats)
        assert s.nets[arm][-1].weight.grad.abs().sum() > 0 and s.nets[other][-1].weight.grad is None
    s = stage(arms=('canvas',))
    torch.manual_seed(0)
    torch.nn.init.normal_(s.nets['canvas'][-1].weight, std=0.5)
    losses, logits = s.joint(refiner, (bev, occ, cls), one_car(0.2), sem, mask)
    want = s(bev, occ, cls, s.canvas(one_car(0.2), 2), 2, 'canvas')
    assert torch.equal(logits[0], want[0]) and torch.equal(logits[1], want[1])
    assert not torch.allclose(logits[0], occ)
    for k, v in refiner.loss(None, sem, mask, logits=want).items():
        assert torch.allclose(losses['canvas.' + k], v) and not torch.allclose(v, own[k])
    moved = s.joint(refiner, (bev, occ, cls), one_car(-1.4), sem, mask)[1]
    assert not torch.allclose(moved[0], logits[0])


def test_joint_step_decodes_the_tokens_once_and_hands_the_head_the_forecast_corrected_from_its_own_boxes(monkeypatch):
    """CanvasStage.joint_refined with a real head (its image sampling stubbed) between a toy refiner and the head's
    losses, one sample of four frames. Every token is drawn (thresholds 0), so the canvas holds the head's own boxes.
      - The tokens' decoder runs once: its output is kept for the canvas and returned again to the head's losses and
        to token_boxes, with its gradient.
      - What the head then reads (outs['refined']) is the stage's forecast on the canvas of those boxes, computed
        apart here: not the refiner's own forecast and not that of a stage that sees no box. The BEV features stay
        the refiner's.
      - With the head's refiner_grad of 0 that reading carries no gradient; the stage's losses reach the stage, and
        neither the refiner's features nor the tokens (the canvas is drawn without a gradient, though its box
        coordinates and scores would carry one). With a grad of 1 the reading carries the head's gradient.
      - The head's losses then train the tokens through that one decoder pass."""
    from models.panoptic.object_token_head import ObjectTokenLayer
    monkeypatch.setattr(ObjectTokenLayer, 'sample', lambda self, feat, *a: feat.new_zeros(*feat.shape[:2], 2, 2 * 2, 8))
    torch.manual_seed(0)
    head = ObjectTokenHead(num_queries=6, embed_dims=16, num_layers=2, num_groups=2, num_points=2, num_frames=2,
                           anchor_attention=False, pc_range=(-2.4, -2.4, -1.0, 2.4, 2.4, 0.6), masks=True,
                           grid=(12, 12, 4), bev_dims=6, num_freqs=0, mask_points=32)
    head.init_weights()
    runs = []
    head.layers[0].register_forward_hook(lambda *a: runs.append(1))
    s, refiner = stage(arms=('canvas',), score_thr=0.0, exist_thr=0.0), toy_refiner()
    torch.nn.init.normal_(s.nets['canvas'][-1].weight, std=0.5)
    bev, occ, cls, _ = stage_inputs(4)
    feats = [f.requires_grad_() for f in (bev, occ, cls)]
    sem, mask = labels(4)
    metas = [dict(lidar2img=np.tile(np.eye(4), (12, 1, 1)), ego2lidar=np.eye(4), img_timestamp=[0.0] * 12,
                  img_shape=[(256, 704, 3)] * 12)]
    car = np.asarray([(0.2, 0.2, 0.0, 0.8, 1.6, 1.0, 0.5, 0, 0, 4, 1, 10)], np.float32)   # the head's target rows
    base = dict(img_metas=metas, neck_feats=[torch.zeros(1, 12, 16, 4, 4)], gt_boxes=[[car] * 4],
                fut2cur=[torch.eye(4)[None] for _ in range(4)], mask_camera=torch.ones(4, 12, 12, 4, dtype=torch.bool))
    outs = dict(base)
    losses = s.joint_refined(refiner, head, outs, feats, sem, mask, grad=0.0)
    assert len(runs) == 1
    decoded = outs['obj_decoded']
    assert decoded[1][-1].requires_grad and head._decode(outs) is decoded
    tokens = head.token_boxes(outs)
    assert len(runs) == 1 and len(tokens) == 1 and tokens[0]['boxes'].shape == (6, 4, 10)
    canvas = s.canvas(tokens, 4)
    assert canvas.abs().sum() > 0
    want = s(bev.detach(), occ.detach(), cls.detach(), canvas, 4, 'canvas')
    r = outs['refined']
    assert torch.equal(r['bev'], bev)
    assert torch.allclose(r['occ'], want[0].sigmoid()) and torch.allclose(r['cls'], want[1].softmax(1))
    assert torch.equal(r['occupied'], want[0].sigmoid() > refiner.test_cfg['occ_thr'])
    assert not torch.allclose(r['occ'], occ.sigmoid())
    blind = s(bev.detach(), occ.detach(), cls.detach(), torch.zeros_like(canvas), 4, 'canvas')
    assert not torch.allclose(r['occ'], blind[0].sigmoid())
    again = refiner.loss(None, sem, mask, logits=want)
    assert set(losses) == {'canvas.' + k for k in again}
    for k, v in again.items():
        assert torch.allclose(losses['canvas.' + k], v)
    assert not any(r[k].requires_grad for k in ('bev', 'occ', 'cls'))
    sum(losses.values()).backward(retain_graph=True)
    assert all(f.grad is None for f in feats)
    assert all(p.grad is None for p in head.parameters())
    assert s.nets['canvas'][-1].weight.grad.abs().sum() > 0
    inst = torch.zeros(4, 12, 12, 4, dtype=torch.long)
    head_losses = head.loss(outs, None, inst, steps=[0, 2, 4, 6])
    assert len(runs) == 1 and all(torch.isfinite(v) for v in head_losses.values())
    head_losses['loss_obj_box'].backward()
    assert head.layers[-1].reg_branch[-1].weight.grad.abs().sum() > 0
    again = dict(base)
    s.joint_refined(refiner, head, again, feats, sem, mask, grad=1.0)
    assert len(runs) == 2 and again['refined']['bev'].requires_grad and again['refined']['occ'].requires_grad


def test_detector_gives_the_head_the_canvas_stages_forecast_when_they_train_together():
    """SparseWorldPanoptic.forward_train's order with every part replaced by a recorder: the trunk's loss, the
    refiner's features once and its loss on them, then the canvas stage's joint step with those features, the head
    and the head's refiner_grad, and last the head's loss, which reads what the stage left in outs['refined'].
    Without a canvas stage the head reads the refiner's own forecast, as before."""
    from models.sparse_world_panoptic import SparseWorldPanoptic
    log = []

    class Trunk(torch.nn.Module):
        def forward(self, feats, metas, fut2cur, fut_list):
            return dict(trunk='outs')

        def loss(self, sem, mask, outs):
            return dict(loss_trunk=torch.tensor(1.0))

    class Refiner:
        def features(self, outs):
            log.append('features')
            return ('bev', 'occ', 'cls')

        def loss(self, outs, sem, mask, seg, depth, logits=None):
            log.append(('refiner loss', logits))
            return dict(loss_refine_occ=torch.tensor(2.0))

        def as_refined(self, bev, occ, cls, grad=1.0):
            return ('own', bev, occ, cls, grad)

    class Head:
        needs_refined, refiner_grad = True, 0.0

        def loss(self, outs, sem, inst, steps):
            log.append(('head loss', outs['refined']))
            return dict(loss_obj=torch.tensor(3.0))

    class Stage:
        def joint_refined(self, refiner, head, outs, feats, sem, mask, grad=1.0):
            log.append(('stage', feats, grad, tuple(sem.shape), tuple(mask.shape)))
            assert refiner is det.voxel_refiner and head is det.instance_head and 'refined' not in outs
            outs['refined'] = 'the stage\'s forecast'
            return {'canvas.loss_refine_occ': torch.tensor(4.0)}

    det = object.__new__(SparseWorldPanoptic)
    torch.nn.Module.__init__(det)
    det.freeze_trunk, det.freeze_refiner, det.freeze_instance_head, det.canvas_alone = False, False, False, False
    det.extract_feat = lambda img, metas: ['feat']
    det.pts_bbox_head, det.voxel_refiner, det.instance_head = Trunk(), Refiner(), Head()
    frames = [torch.zeros(1, 2, 2, 1, dtype=torch.long) for _ in range(4)]
    args = dict(img_metas=[{}], img=None, voxel_semantics=frames, voxel_instances=frames,
                mask_camera=[f.bool() for f in frames], fut2cur=[torch.eye(4)[None]] * 4, fut_list=[0, 2, 4, 6])
    for stage_ in (Stage(), None):
        det.canvas_stage = stage_
        del log[:]
        losses = det.forward_train(**args)
        if stage_ is not None:
            assert log == ['features', ('refiner loss', ('occ', 'cls')), ('stage', ('bev', 'occ', 'cls'), 0.0,
                                                                          (4, 2, 2, 1), (4, 2, 2, 1)),
                           ('head loss', 'the stage\'s forecast')]
            assert {k: float(v) for k, v in losses.items()} == {
                'loss_trunk': 1.0, 'loss_refine_occ': 2.0, 'canvas.loss_refine_occ': 4.0, 'loss_obj': 3.0}
        else:
            assert log == ['features', ('refiner loss', ('occ', 'cls')), ('head loss', ('own', 'bev', 'occ', 'cls', 0.0))]
            assert {k: float(v) for k, v in losses.items()} == {'loss_trunk': 1.0, 'loss_refine_occ': 2.0, 'loss_obj': 3.0}


# ---------------------------------------------------------------- motion channels (design 7)
def test_motion_channels_say_how_far_a_drawn_box_has_come_and_where_a_token_has_left():
    """Hand-computed, one frame. A: a car (3.0 x 1.4 m, heading +x, score 0.7) now at (1.0, -0.6) that stood at
    (-2.0, -0.6) at 0 s: 3 m away, so `moved` is 0.3 on its cells (x indices 9 .. 15, y 7 .. 9) and `left` is 0.7 on
    the cells of where it stood (x from -3.5 to -0.5: indices 1 .. 8, y 7 .. 9). B: a pedestrian (score 0.5) at
    (-2.2, 2.2), 0.6 m from where it stood: `moved` 0.06 on its one cell (4, 15), and it has not left (below 1 m).
    C: a car (score 0.9) that no longer exists in this frame (existence 0.1): not drawn, and `left` is 0.9 where it
    stood, heading +y at (2.0, 2.6): x indices 13 .. 16, y 13 .. 19. D: a token below the score threshold that moved
    far: nothing. E: a standing car (score 0.6): drawn, `moved` 0, not left. The other channels are those of a canvas
    without motion channels."""
    car = (0.5, 1.4, 3.0, 1.5)
    boxes = [box(1.0, -0.6, *car, 0.0), box(-2.2, 2.2, 0.9, 0.7, 0.7, 1.7, 0.0), box(2.0, 2.6, *car, math.pi / 2),
             box(3.0, -3.0, *car, 0.0), box(-1.0, -3.0, *car, 0.0)]
    start = [box(-2.0, -0.6, *car, 0.0), box(-2.2, 1.6, 0.9, 0.7, 0.7, 1.7, 0.0), box(2.0, 2.6, *car, math.pi / 2),
             box(-3.0, 3.0, *car, 0.0), box(-1.0, -3.0, *car, 0.0)]
    scores, labels, exist = [0.7, 0.5, 0.9, 0.05, 0.6], [CAR, PED, CAR, CAR, CAR], [1.0, 1.0, 0.1, 1.0, 1.0]
    c = draw(boxes, scores, labels, exist, start=torch.tensor(start))
    assert c.shape == (K + 7, 20, 20)
    assert torch.equal(c[:K + 5], draw(boxes, scores, labels, exist))
    moved = torch.zeros(20, 20)
    moved[9:16, 7:10], moved[4, 15] = 0.3, 0.06
    assert torch.allclose(c[K + 5], moved, atol=1e-6)
    left = torch.zeros(20, 20)
    left[1:9, 7:10], left[13:17, 13:20] = 0.7, 0.9
    assert torch.allclose(c[K + 6], left, atol=1e-6)
    # a higher threshold: A has not left either; at 0 s (every box where it stood, every token there): no motion
    assert torch.allclose(draw(boxes, scores, labels, exist, start=torch.tensor(start), moved_thr=3.5)[K + 6],
                          torch.where(left == 0.9, left, torch.zeros(())))
    assert not draw(start, scores, labels, start=torch.tensor(start))[K + 5:].any()
    # 14 m: the moved channel ends at 1; where it stood is outside the grid
    far = draw([box(3.0, 0.0, *car, 0.0)], [0.8], [CAR], start=torch.tensor([box(-11.0, 0.0, *car, 0.0)]))
    assert float(far[K + 5].max()) == 1.0 and not far[K + 6].any()
    # only a token that has left, nothing drawn: the canvas still holds where it stood
    gone = draw([boxes[2]], [0.9], [CAR], [0.1], start=torch.tensor([start[2]]))
    assert not gone[:K + 6].any() and torch.allclose(gone[K + 6], torch.where(left == 0.9, left, torch.zeros(())))


def test_motion_channels_equal_a_cell_by_cell_loop_over_yawed_overlapping_boxes():
    """Twelve boxes as in the canvas's own loop test, each with a 0 s box: four stand, four stood less than 1 m
    away and four 1.2 m or more, at another heading; two of the starts overlap. `moved` is the displacement of the surest drawn box on the
    cell; `left` the best score among the tokens that stood on the cell and are gone (moved 1 m or more, or no longer
    existing; a token below the score threshold never counts)."""
    rng = np.random.RandomState(3)
    sizes = {CAR: (1.8, 4.2, 1.5), PED: (0.7, 0.7, 1.7), CONE: (0.4, 0.4, 0.7)}
    labels = [CAR, CAR, CAR, PED, PED, CONE, CONE, CAR, PED, CAR, CONE, CAR]
    boxes = [box(*rng.uniform(-3.0, 3.0, 2), rng.uniform(-1, 1), *sizes[k], rng.uniform(-math.pi, math.pi)) for k in labels]
    boxes[1][:2] = [boxes[0][0] + 0.9, boxes[0][1] + 0.5]
    start = [list(b) for b in boxes]
    for q in range(4, 12):   # even: a short way (it has not left); odd: 1.2 m or more
        d, a = rng.uniform(0.3, 0.9) if q % 2 == 0 else rng.uniform(1.2, 2.5), rng.uniform(-math.pi, math.pi)
        yaw = rng.uniform(-math.pi, math.pi)
        start[q][0], start[q][1] = boxes[q][0] + d * math.cos(a), boxes[q][1] + d * math.sin(a)
        start[q][6], start[q][7] = math.sin(yaw), math.cos(yaw)
    start[9][:2] = [start[11][0] + 0.8, start[11][1] - 0.4]
    scores = rng.uniform(0.15, 0.95, 12).tolist()
    exist = rng.uniform(0.35, 1.0, 12).tolist()
    scores[7], exist[8] = 0.05, 0.2
    got = draw(boxes, scores, labels, exist, start=torch.tensor(start)).numpy()
    assert np.abs(got[:K + 5] - brute_force(boxes, scores, labels, exist)).max() < 1e-5
    moved, left, best, stood = np.zeros(GRID[:2]), np.zeros(GRID[:2]), np.zeros(GRID[:2]), np.zeros(GRID[:2])

    def covers(b, i, j):
        w, l = math.exp(b[3]), math.exp(b[4])
        yaw = math.atan2(b[6], b[7])
        dx, dy = -4.0 + (i + 0.5) * 0.4 - b[0], -4.0 + (j + 0.5) * 0.4 - b[1]
        along, across = dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)
        return abs(along) <= max(l / 2, 0.4 * math.sqrt(0.5)) and abs(across) <= max(w / 2, 0.4 * math.sqrt(0.5))

    for b, b0, s, e in zip(boxes, start, scores, exist):
        dist = math.hypot(b[0] - b0[0], b[1] - b0[1])
        for i in range(GRID[0]):
            for j in range(GRID[1]):
                if s >= 0.1 and e >= 0.3 and covers(b, i, j) and s > best[i, j]:
                    best[i, j], moved[i, j] = s, min(dist / 10.0, 1.0)
                if s >= 0.1 and (dist >= 1.0 or e < 0.3) and covers(b0, i, j):
                    left[i, j] = max(left[i, j], s)
                    stood[i, j] += 1
    assert np.abs(got[K + 5] - moved).max() < 1e-5 and np.abs(got[K + 6] - left).max() < 1e-5
    # the scene does hold drawn boxes that moved, several tokens that left, and cells where two of them stood
    assert (moved > 0).sum() > 30 and (left > 0).sum() > 30 and len(np.unique(left)) >= 4 and (stood >= 2).any()


def test_a_stage_with_motion_reads_the_wider_canvas_built_from_each_frames_start_boxes():
    """CanvasStage(motion=True): its canvas has two more channels and its first layer as many more inputs; canvas()
    gives box_canvas each frame's 0 s boxes (token_boxes' start), frame-major; untrained it still returns the
    refiner's logits; a stage without motion ignores start."""
    s, plain = stage(motion=True, arms=('canvas',), test_arm='canvas'), stage(arms=('canvas',), test_arm='canvas')
    assert s.canvas_dims == K + 7 and s.nets['canvas'][0][0].in_channels == 6 + K + 7 + 1
    assert plain.nets['canvas'][0][0].in_channels == 6 + K + 5 + 1
    car = (0.2, 0.8, 1.6, 0.6)
    tok = dict(boxes=torch.tensor([[box(-1.0, 0.0, *car, 0.0), box(1.0, 0.0, *car, 0.0)]]),
               start=torch.tensor([[box(-1.0, 0.0, *car, 0.0), box(-1.4, 0.0, *car, 0.0)]]),
               score=torch.tensor([0.8]), label=torch.tensor([CAR]), exist=torch.ones(1, 2))
    canvas = s.canvas([tok], 2)
    assert canvas.shape == (2, K + 7, 12, 12)
    for t in range(2):
        want = box_canvas(tok['boxes'][:, t], tok['score'], tok['label'], tok['exist'][:, t], s.pc_range, s.grid, K,
                          start=tok['start'][:, t])
        assert torch.equal(canvas[t], want)
    assert not canvas[0, K + 5:].any()                                   # frame 0: the box is where it stood
    assert torch.allclose(canvas[1, K + 5].max(), torch.tensor(0.24)) and abs(float(canvas[1, K + 6].max()) - 0.8) < 1e-6
    far = stage(motion=True, moved_thr=3.0, arms=('canvas',), test_arm='canvas').canvas([tok], 2)
    assert not far[1, K + 6].any() and torch.equal(far[:, :K + 6], canvas[:, :K + 6])   # 2.4 m is not 3 m: not left
    assert plain.canvas([tok], 2).shape == (2, K + 5, 12, 12)
    assert torch.equal(plain.canvas([tok], 2), canvas[:, :K + 5])
    bev, occ, cls, _ = stage_inputs(2)
    o, c = s(bev, occ, cls, canvas, 2, 'canvas')
    assert torch.equal(o, occ) and torch.equal(c, cls)

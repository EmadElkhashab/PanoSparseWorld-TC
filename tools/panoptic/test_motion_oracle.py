"""Tests for the motion oracle (tools/panoptic/analysis/motion_oracle.py). Run from the repo root:
pytest -q tools/panoptic/test_motion_oracle.py
"""
import math
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, '.')
from tools.panoptic.analysis import motion_oracle  # noqa: E402
from tools.panoptic.analysis.motion_oracle import true_motion  # noqa: E402

CAR, PED, BARRIER = 4, 7, 1


def boxes(*rows):
    """True boxes from (x, y, z, yaw, class, id) rows."""
    r = np.asarray(rows, np.float32).reshape(-1, 6)
    return dict(centres=r[:, :3], yaw=r[:, 3], classes=r[:, 4].astype(np.uint8), ids=r[:, 5].astype(np.uint16))


def pose(s):
    """Frame s -> the current one: the ego drives 5 m per frame along x and turns by 0.2 rad per frame."""
    a = 0.2 * s
    return np.array([[math.cos(a), -math.sin(a), 0, 5.0 * s], [math.sin(a), math.cos(a), 0, 0], [0, 0, 1, 0],
                     [0, 0, 0, 1]], np.float32)


def in_frame(s, x, y, z, yaw):
    """A pose of the current ego frame, in frame s's."""
    a = -0.2 * s
    dx, dy = x - 5.0 * s, y
    return dx * math.cos(a) - dy * math.sin(a), dx * math.sin(a) + dy * math.cos(a), z, yaw - 0.2 * s


def scene():
    """A car (ID 7) at (10, 0) that drives 4 m per frame along x and turns by 0.1 rad per frame, labelled at 0, 1 and
    2 s only; a pedestrian (ID 9) at (-5.5, 5) that is 0.1 m further along x at 3 s; a car (ID 8) at (33, 30) that
    stands. Tokens: 0 a car 0.5 m from car 7 scoring 0.9; 1 a car 0.36 m from car 7 scoring 0.5 (the surer token is
    served first); 2 a pedestrian 0.5 m from the pedestrian; 3 a car 3 m from car 8 (too far); 4 a barrier on car
    8 (the wrong class)."""
    gt = boxes((10, 0, 0.5, 0.0, CAR, 7), (-5.5, 5, 0.9, 0.4, PED, 9), (33, 30, 0.5, 1.0, CAR, 8))
    chain = []
    for s in (1, 2, 3):
        rows = [(*in_frame(s, -5.5 + (0.1 if s == 3 else 0.0), 5, 0.9, 0.4), PED, 9), (*in_frame(s, 33, 30, 0.5, 1.0), CAR, 8)]
        if s < 3:
            rows.append((*in_frame(s, 10 + 4.0 * s, 0, 0.5, 0.1 * s), CAR, 7))
        chain.append(boxes(*rows))
    centres = np.array([[10.5, 0, 0.6], [10.2, 0.3, 0.5], [-5.0, 5, 1.0], [30, 30, 0.5], [33, 30, 0.5]], np.float32)
    yaw = np.array([0.1, 0.0, 1.0, 0.0, 0.0], np.float32)
    labels = np.array([CAR, CAR, PED, CAR, BARRIER])
    scores = np.array([0.9, 0.5, 0.4, 0.8, 0.7], np.float32)
    return centres, yaw, labels, scores, gt, chain, [pose(s) for s in range(4)]


def test_matched_tokens_take_their_objects_true_displacement_and_turn_in_the_current_ego_frame():
    q, off, heading, on = true_motion(*scene(), 'all')
    assert q.tolist() == [0, 2]                                     # by score; tokens 1, 3 and 4 have no object
    assert on.tolist() == [[True, True, False], [True, True, True]]
    assert np.allclose(off[0, :2], [[4, 0, 0], [8, 0, 0]], atol=1e-4)   # the car: 4 m per frame, whatever the ego does
    assert np.allclose(heading[0, :2], [0.2, 0.3], atol=1e-5)          # the token's 0.1 turned by the car's 0.1 per frame
    assert np.allclose(off[1], [[0, 0, 0], [0, 0, 0], [0.1, 0, 0]], atol=1e-4)
    assert np.allclose(heading[1], 1.0, atol=1e-5)


def test_modes_split_the_matched_tokens_by_their_objects_true_speed():
    """The car covers 8 m in the 2 s it is labelled for (4 m/s); the pedestrian 0.1 m in 3 s."""
    assert true_motion(*scene(), 'moving')[0].tolist() == [0]
    assert true_motion(*scene(), 'standing')[0].tolist() == [2]


def test_no_match_gives_empty_arrays_of_the_right_shape():
    centres, yaw, labels, scores, gt, chain, fut2cur = scene()
    q, off, heading, on = true_motion(centres[3:], yaw[3:], labels[3:], scores[3:], gt, chain, fut2cur, 'all')
    assert q.shape == (0,) and off.shape == (0, 3, 3) and heading.shape == (0, 3) and on.shape == (0, 3)


def test_patch_replaces_only_the_matched_tokens_motion_in_the_frames_their_object_is_labelled(tmp_path, monkeypatch):
    """The patched head on the scene above: with motion_oracle unset the forecast is the head's; with 'all', token 0's
    offsets and heading at 1 and 2 s and token 2's at every frame are the true ones, and the rest (token 0 at 3 s,
    the other tokens, every existence logit) is the head's. The decoder runs once per sample, and motion_oracle joins
    the head's box options."""
    centres, yaw, labels, scores, gt, chain, fut2cur = scene()
    infos = [dict(token=f't{k}', scene_name='s', next=f't{k + 1}' if k < 6 else '') for k in range(7)]
    ann = tmp_path / 'infos.pkl'
    with open(ann, 'wb') as f:
        pickle.dump(dict(infos=infos), f)
    truth = {'t0': gt, 't2': chain[0], 't4': chain[1], 't6': chain[2]}
    monkeypatch.setattr(motion_oracle, 'load_boxes', lambda scene_name, token: truth[token])
    box = torch.zeros(1, 5, 10)
    box[0, :, :3], box[0, :, 6], box[0, :, 7] = torch.tensor(centres), torch.tensor(yaw).sin(), torch.tensor(yaw).cos()
    cls = torch.full((1, 5, 10), -10.0)
    for k, (label, score) in enumerate(zip(labels, scores)):
        cls[0, k, label - 1] = math.log(score / (1 - score))
    own = torch.arange(5 * 3 * 6, dtype=torch.float).view(1, 5, 3, 6) / 10
    decodes = []

    class Head:
        test_cfg, box_cfg_keys = {}, ('still_below',)

        def _decode(self, outs):
            decodes.append(1)
            return [cls], [box], torch.zeros(1, 5, 4)

        def _future(self, feat, outs):
            return own.clone()

    class Model:
        head, sample_token = Head(), 't0'

        def instances(self):
            return self.head

    class Cfg:
        future_frames = [0, 2, 4, 6]

        class data:
            class val:
                ann_file = str(ann)

    model = Model()
    motion_oracle.patch(model, Cfg)
    head = model.head
    assert head.box_cfg_keys == ('still_below', 'motion_oracle')
    outs = dict(fut2cur=[torch.tensor(m)[None] for m in fut2cur])
    assert torch.equal(head._future(None, outs), own)
    head.test_cfg = dict(motion_oracle='all')
    fut = head._future(None, outs)
    assert torch.allclose(fut[0, 0, :2, :3], torch.tensor([[4.0, 0, 0], [8.0, 0, 0]]), atol=1e-4)
    assert torch.allclose(fut[0, 0, :2, 3:5], torch.tensor([[math.sin(0.2), math.cos(0.2)], [math.sin(0.3), math.cos(0.3)]]),
                          atol=1e-5)
    assert torch.allclose(fut[0, 2, :, :3], torch.tensor([[0.0, 0, 0], [0.0, 0, 0], [0.1, 0, 0]]), atol=1e-4)
    assert torch.allclose(fut[0, 2, :, 3:5], torch.tensor([math.sin(1.0), math.cos(1.0)]).expand(3, 2), atol=1e-5)
    untouched = torch.ones(5, 3, 6, dtype=torch.bool)
    untouched[0, :2, :5] = untouched[2, :, :5] = False
    assert torch.equal(fut[0][untouched], own[0][untouched])
    head._future(None, outs)
    assert len(decodes) == 1 and len(head._decode(outs)) == 3


def test_decode_switches_give_constant_velocity_or_the_old_offsets_and_leave_the_default_alone():
    """motion_decode's patch on a head whose _forecast and _future are recorders: by default the head's own forecast;
    cv: each token moves by its velocity times 1, 2, 3 s (frame_dt 1) with its 0 s heading and the head's existence;
    cv with still_below 1.0: the token slower than that stays; motion_off: _future's forecast as it is."""
    from tools.panoptic.analysis import motion_decode
    from models.panoptic.object_token_head import ObjectTokenHead
    head = ObjectTokenHead(num_queries=2, embed_dims=16, num_layers=1, num_groups=2, num_points=2, num_frames=2,
                           anchor_attention=False, motion=True)
    own = torch.arange(2 * 3 * 6, dtype=torch.float).view(1, 2, 3, 6) / 7
    mine = torch.full((1, 2, 3, 6), 9.0)
    head._future = lambda feat, outs: own.clone()
    head._forecast_orig = head._forecast
    head._forecast = lambda feat, box, outs, with_moving=False: (mine, 'logits') if with_moving else mine

    class Model:
        def instances(self):
            return head
    motion_decode.patch(Model(), None)
    assert head.box_cfg_keys[-2:] == ('motion_off', 'cv')
    box = torch.zeros(1, 2, 10)
    box[0, 0, 6:10] = torch.tensor([math.sin(0.5), math.cos(0.5), 2.0, -1.0])
    box[0, 1, 6:10] = torch.tensor([0.0, 2.0, 0.3, 0.4])
    assert head._forecast(None, box, {}) is mine and head._forecast(None, box, {}, True) == (mine, 'logits')
    head.test_cfg.update(cv=True, moving_thr=None)
    fut = head._forecast(None, box, {})
    t = torch.tensor([1.0, 2.0, 3.0])[:, None]
    assert torch.allclose(fut[0, 0, :, :3], torch.cat([t * torch.tensor([2.0, -1.0]), torch.zeros(3, 1)], 1))
    assert torch.allclose(fut[0, 1, :, :2], t * torch.tensor([0.3, 0.4]))
    assert torch.allclose(fut[0, 0, :, 3:5], torch.tensor([math.sin(0.5), math.cos(0.5)]).expand(3, 2))
    assert torch.allclose(fut[0, 1, :, 3:5], torch.tensor([0.0, 1.0]).expand(3, 2))
    assert torch.equal(fut[..., 5], own[..., 5])
    head.test_cfg.update(still_below=1.0)
    fut = head._forecast(None, box, {})
    assert not fut[0, 1, :, :3].any() and torch.allclose(fut[0, 0, :, :2], t * torch.tensor([2.0, -1.0]))
    head.test_cfg.update(cv=False, still_below=None, motion_off=True)
    fut, moving = head._forecast(None, box, {}, True)
    assert torch.equal(fut, own) and moving is None

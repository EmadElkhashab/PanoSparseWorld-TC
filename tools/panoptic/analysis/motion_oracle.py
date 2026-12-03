#!/usr/bin/env python3
"""Oracle: what the object tokens' forecasts could buy if their motion were true (12 Nov; an offline check with the
true boxes, which never enter a model's own decoding; docs/panoptic_plan.md 0b).

A patch for infer_sweep.py (--patch tools.panoptic.analysis.motion_oracle). With test_cfg motion_oracle set, the tokens
matched to a true object at 0 s (ranked by score, each takes the nearest unmatched true box of its class within 2 m
of its centre, as eval_boxes.py's true positives) forecast with the object's true motion: in each future frame where
the object is labelled, the token's own 0 s centre moved by the true displacement and its own 0 s heading turned by
the true turn. Their 0 s boxes, their existence and every other token keep the model's values, so only the motion
changes. motion_oracle:
  'all'       every matched token
  'standing'  only the tokens of standing objects (true mean speed to their last labelled frame below 0.5 m/s)
  'moving'    only the tokens of moving objects
"""
import os.path as osp
import pickle

import numpy as np
import torch

GT_ROOT = 'data/nuscenes/occ3d_panoptic_tc'
MOVING = 0.5   # m/s


def true_motion(centres, yaw, labels, scores, gt, chain, fut2cur, mode, radius=2.0):
    """The forecasts of the matched tokens: (token indices [m], offsets [m, F, 3] from the 0 s centre in the current
    ego frame, headings [m, F], and which frames they hold for [m, F]).
    centres [Q, 3], yaw [Q], labels [Q] (Occ3D classes), scores [Q]: the tokens at 0 s; gt: the true boxes at 0 s
    (boxes.npz: centres, yaw, classes, ids); chain: the true boxes at each future frame, in that frame's ego frame;
    fut2cur [F + 1, 4, 4]: frame s -> the current one."""
    F_ = len(chain)
    taken = np.zeros(len(gt['ids']), bool)
    out = []
    for q in np.argsort(-scores):
        cand = np.nonzero((gt['classes'] == labels[q]) & ~taken)[0]
        if not len(cand):
            continue
        d = np.linalg.norm(gt['centres'][cand, :2] - centres[q, :2], axis=1)
        if d.min() >= radius:
            continue
        j = cand[int(d.argmin())]
        taken[j] = True
        off, head, on = np.zeros((F_, 3), np.float32), np.zeros(F_, np.float32), np.zeros(F_, bool)
        for s, fb in enumerate(chain):
            hit = np.nonzero(fb['ids'] == gt['ids'][j])[0]
            if not len(hit):
                continue
            m = fut2cur[s + 1]
            off[s] = fb['centres'][hit[0]] @ m[:3, :3].T + m[:3, 3] - gt['centres'][j]
            head[s] = yaw[q] + fb['yaw'][hit[0]] + np.arctan2(m[1, 0], m[0, 0]) - gt['yaw'][j]
            on[s] = True
        if not on.any():
            continue
        last = int(np.nonzero(on)[0][-1])
        moving = np.linalg.norm(off[last, :2]) / (last + 1) >= MOVING
        if mode == 'all' or (mode == 'moving') == bool(moving):
            out.append((int(q), off, head, on))
    if not out:
        return np.zeros(0, np.int64), np.zeros((0, F_, 3), np.float32), np.zeros((0, F_), np.float32), \
            np.zeros((0, F_), bool)
    return tuple(np.stack(v) for v in zip(*out))


def load_boxes(scene, token):
    return dict(np.load(osp.join(GT_ROOT, scene, token, 'boxes.npz')))


def patch(model, cfg):
    head = model.instances()
    with open(cfg.data.val.ann_file, 'rb') as f:
        infos = pickle.load(f)['infos']
    index = {info['token']: i for i, info in enumerate(infos)}
    steps = list(cfg.future_frames)
    head.box_cfg_keys = tuple(head.box_cfg_keys) + ('motion_oracle',)
    decode, future = head._decode, head._future

    def decode_once(outs):  # the oracle reads the boxes the forecast belongs to
        if 'obj_decoded' not in outs:
            outs['obj_decoded'] = decode(outs)
        return outs['obj_decoded']

    def oracle_future(feat, outs):
        fut = future(feat, outs)
        mode = head.test_cfg.get('motion_oracle')
        if mode is None:
            return fut
        assert mode in ('all', 'standing', 'moving'), mode
        cls_all, box_all, _ = decode_once(outs)
        fut = fut.clone()
        assert fut.shape[0] == 1, 'one sample per forward pass (infer_sweep.py names it in model.sample_token)'
        for b in range(1):
            i = index[model.sample_token]
            chain, n = [], i
            for k in range(1, steps[-1] + 1):
                nxt = infos[n].get('next', '')
                n = index.get(nxt, n) if nxt else n
                if k in steps:
                    chain.append(load_boxes(infos[n]['scene_name'], infos[n]['token']))
            box = box_all[-1][b].float()
            score, label = cls_all[-1][b].float().sigmoid().max(-1)
            fut2cur = [np.asarray(m[b].float().cpu()) for m in outs['fut2cur']]
            q, off, heading, on = true_motion(
                box[:, :3].cpu().numpy(), torch.atan2(box[:, 6], box[:, 7]).cpu().numpy(),
                label.cpu().numpy() + 1, score.cpu().numpy(), load_boxes(infos[i]['scene_name'], infos[i]['token']),
                chain, fut2cur, mode)
            if not len(q):
                continue
            q, on = torch.as_tensor(q, device=fut.device), torch.as_tensor(on, device=fut.device)
            new = torch.cat([torch.as_tensor(off), torch.as_tensor(np.sin(heading))[..., None],
                             torch.as_tensor(np.cos(heading))[..., None]], -1).to(fut)
            fut[b, q, :, :5] = torch.where(on[..., None], new, fut[b, q, :, :5])
        return fut

    head._decode, head._future = decode_once, oracle_future

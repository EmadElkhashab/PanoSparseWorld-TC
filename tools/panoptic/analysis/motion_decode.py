#!/usr/bin/env python3
"""Decoding switches for the motion diagnosis (13 Nov; docs/panoptic_plan.md 0b, design 7's first epochs). A patch for
infer_sweep.py (--patch tools.panoptic.analysis.motion_decode); the model's own decoding is unchanged unless a
setting names one of these test_cfg entries:
  motion_off  (a head with motion) forecast with the old per-frame offsets of _future, which a moving head still
              holds from its start checkpoint (only their existence column trains), with no moving gate
  cv          forecast every token at its own 0 s velocity and heading, frame_dt apart, with no gate (still_below, if
              set, still holds slow tokens)
Read-only diagnostics: they show whether a model's scores follow its boxes or its weights.
"""
import torch
import torch.nn.functional as F


def patch(model, cfg):
    head = model.instances()
    head.box_cfg_keys = tuple(head.box_cfg_keys) + ('motion_off', 'cv')
    forecast = head._forecast

    def switched(feat, box, outs, with_moving=False):
        cfg_ = head.test_cfg
        if not (cfg_.get('motion_off') or cfg_.get('cv')):
            return forecast(feat, box, outs, with_moving)
        fut = head._future(feat, outs).float()
        if cfg_.get('cv'):
            t = torch.arange(1, fut.shape[-2] + 1, device=fut.device, dtype=fut.dtype) * getattr(head, 'frame_dt', 1.0)
            off = box[..., None, 8:10].float() * t[:, None]
            heading = F.normalize(box[..., None, 6:8].float(), dim=-1).expand_as(fut[..., 3:5])
            fut = torch.cat([off, torch.zeros_like(fut[..., 2:3]), heading, fut[..., 5:]], -1)
        fut = head._keep_standing(fut, box, None)
        return (fut, None) if with_moving else fut

    head._forecast = switched

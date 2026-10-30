#!/usr/bin/env python3
"""Initial weights for A9 (ObjectPointHead, 27 Oct): the released SparseWorld-TC checkpoint plus a copy of its
decoder as the object anchors' own (instance_head.obj_transformer.*), so that the object anchors start as the trunk's
scene anchors do; their start points are every third of the released scene anchors' learned start points. The object
anchors' features start at zero, as the scene anchors' do; the class head is not in the checkpoint and starts random.
Usage: python tools/panoptic/convert_obj_decoder.py --out work_dirs/init/sw-tc-small-objdec.pth
"""
import argparse

import torch

SRC, DST = 'pts_bbox_head.transformer.', 'instance_head.obj_transformer.'


def convert(state_dict, num_queries=200):
    """The released state dict with the decoder copied for the object anchors and their start points."""
    out = dict(state_dict)
    for k, v in state_dict.items():
        if k.startswith(SRC):
            out[DST + k[len(SRC):]] = v.clone()
    starts = state_dict['pts_bbox_head.init_points.weight']
    step = max(len(starts) // num_queries, 1)
    out['instance_head.obj_init_points.weight'] = starts[::step][:num_queries].clone()
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='configs/sw-tc-small.pth')
    ap.add_argument('--out', default='work_dirs/init/sw-tc-small-objdec.pth')
    ap.add_argument('--num-queries', type=int, default=200)
    args = ap.parse_args()
    ckpt = torch.load(args.src, map_location='cpu')
    sd = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
    new = convert(sd, args.num_queries)
    torch.save(dict(state_dict=new, meta=ckpt.get('meta', {}) if isinstance(ckpt, dict) else {}), args.out)
    print(f'{len(new) - len(sd)} keys added -> {args.out}')

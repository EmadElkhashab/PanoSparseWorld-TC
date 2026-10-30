#!/usr/bin/env python3
"""Warm start for the single-class-anchor model (23 Oct): the released SparseWorld-TC checkpoint with each
decoder layer's class head turned from a class per point into one class per anchor plus an occupancy per
point (transformer.anchor_class). The anchor's class rows are the mean of the released per-point class rows,
so its class logits start as the released per-point logits averaged over the anchor's points; the occupancy
rows start at zero with a bias that gives every point the occupancy --occ-init. Everything else (decoder,
image sampling, deltas, image encoder) is copied; the prototypes are not in the checkpoint and start random.
Usage: python tools/panoptic/convert_anchor_class.py --out work_dirs/init/sw-tc-small-anchorclass.pth
"""
import argparse
import math
import re

import torch

NUM_REFINES = (1, 4, 16, 32, 64, 128)   # points per anchor in the six layers (configs/sw-tc.py)


def convert_layer(weight, bias, num_points, num_classes, occ_init):
    """Final Linear of one layer's class head: weight [P*C, D], bias [P*C] (rows p*C + c) ->
    weight [C + P, D], bias [C + P] (the anchor's C class logits, then P occupancy logits)."""
    w_cls = weight.view(num_points, num_classes, -1).mean(0)
    b_cls = bias.view(num_points, num_classes).mean(0)
    w_occ = weight.new_zeros(num_points, weight.shape[1])
    b_occ = bias.new_full((num_points,), math.log(occ_init / (1 - occ_init)))
    return torch.cat([w_cls, w_occ]), torch.cat([b_cls, b_occ])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default='configs/sw-tc-small.pth')
    ap.add_argument('--out', default='work_dirs/init/sw-tc-small-anchorclass.pth')
    ap.add_argument('--num-classes', type=int, default=17)
    ap.add_argument('--occ-init', type=float, default=0.8)
    args = ap.parse_args(argv)

    ckpt = torch.load(args.src, map_location='cpu')
    sd = dict(ckpt['state_dict'])
    pattern = re.compile(r'pts_bbox_head\.transformer\.decoder\.decoder_layers\.(\d+)\.cls_branch\.6\.weight')
    converted = 0
    for key in list(sd):
        match = pattern.fullmatch(key)
        if not match:
            continue
        layer = int(match.group(1))
        bias_key = key[:-len('weight')] + 'bias'
        sd[key], sd[bias_key] = convert_layer(sd[key], sd[bias_key], NUM_REFINES[layer], args.num_classes, args.occ_init)
        converted += 1
    assert converted == len(NUM_REFINES), f'converted {converted} class heads, expected {len(NUM_REFINES)}'
    torch.save({'state_dict': sd, 'meta': {'source': args.src, 'note': __doc__.splitlines()[0]}}, args.out)
    print(f'{converted} class heads converted -> {args.out}')


if __name__ == '__main__':
    main()

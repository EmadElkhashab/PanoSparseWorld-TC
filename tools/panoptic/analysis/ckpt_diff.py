"""Which top-level modules differ between checkpoints (max abs difference per prefix)."""
import sys
from collections import defaultdict

import torch

sds = [torch.load(p, map_location='cpu')['state_dict'] for p in sys.argv[1:]]
base = sds[0]
for p, sd in zip(sys.argv[2:], sds[1:]):
    diff, missing = defaultdict(float), set(base) ^ set(sd)
    for k in set(base) & set(sd):
        if base[k].shape != sd[k].shape:
            diff[k.split('.')[0]] = float('inf')
        elif base[k].is_floating_point():
            diff[k.split('.')[0]] = max(diff[k.split('.')[0]], (base[k].float() - sd[k].float()).abs().max().item())
    print(p, {k: round(v, 6) for k, v in sorted(diff.items())}, 'only in one:', sorted({k.split('.')[0] for k in missing}))

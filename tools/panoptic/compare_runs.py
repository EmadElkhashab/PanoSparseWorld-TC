"""Full-val comparison of runs: semantics from val.log, panoptic metrics from panoptic_metrics.json.

usage: python tools/panoptic/compare_runs.py <work dir> [...]
"""
import json
import os
import re
import sys


def fmt(xs, scale=1.0):
    return ' / '.join(f'{x * scale:.1f}' if x is not None else '-' for x in xs)


print('| Run | mIoU 0/1/2/3 s | IoU 0/1/2/3 s | Object PQ 0/1/2/3 s | AP 0/1/2/3 s | Stuff PQ 0 s | VPQ | ID switches | Car PQ 0/3 s |')
print('|---|---|---|---|---|---|---|---|---|')
for w in sys.argv[1:]:
    sem = []
    if os.path.exists(f'{w}/val.log'):
        sem = [float(x) for x in re.findall(r'===> mIoU of \d+ samples: ([0-9.]+)', open(f'{w}/val.log').read())]
    miou, iou = sem[0::2][:4], sem[1::2][:4]
    row = [os.path.basename(w.rstrip('/')), fmt(miou), fmt(iou)]
    p = f'{w}/panoptic_metrics.json'
    if os.path.exists(p):
        d = json.load(open(p))
        hs = sorted(d['per_horizon'], key=float)
        get = lambda k: [d['per_horizon'][h][k] for h in hs]
        car = [d['per_horizon'][h]['PQ_per_class'].get('car') for h in (hs[0], hs[-1])]
        row += [fmt(get('PQ_th'), 100), fmt(get('AP'), 100), f"{d['per_horizon'][hs[0]]['PQ_st'] * 100:.1f}",
                f"{d['VPQ'] * 100:.1f}", f"{d['id_switch_rate'] * 100:.1f}%", fmt(car, 100)]
    print('| ' + ' | '.join(row) + ' |')

"""Mean training losses per window of steps, from mmcv json logs.

usage: python tools/panoptic/loss_trend.py <name>=<log.json> [...] [--window=500] [--max-steps=N]
Semantic: loss_cls / loss_pts of the last trunk layer; instance: the last stage, as logged.
"""
import json
import sys
from collections import defaultdict

KEYS = [('sem_cls', 'loss_cls'), ('sem_pts', 'loss_pts'), ('init_pts', 'init_loss_pts'),
        ('i_cls', 'loss_inst_cls'), ('i_mask', 'loss_inst_mask'), ('i_dice', 'loss_inst_dice'),
        ('i_ctr', 'loss_inst_centre'), ('gnorm', 'grad_norm')]


def trend(path, window, max_steps):
    rows = [json.loads(l) for l in open(path) if '"mode": "train"' in l]
    per_epoch = max(r['iter'] for r in rows if r['epoch'] == 1)
    buckets = defaultdict(lambda: defaultdict(list))
    for r in rows:
        step = (r['epoch'] - 1) * per_epoch + r['iter']
        if step > max_steps:
            continue
        b = (step - 1) // window
        for short, key in KEYS:
            if key in r:
                buckets[b][short].append(r[key])
    return buckets


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    opts = dict(a[2:].split('=') for a in sys.argv[1:] if a.startswith('--'))
    window, max_steps = int(opts.get('window', 500)), int(opts.get('max-steps', 10 ** 9))
    for arg in args:
        name, path = arg.split('=', 1)
        buckets = trend(path, window, max_steps)
        print(f'== {name}')
        print(f'{"steps":>11} ' + ' '.join(f'{s:>8}' for s, _ in KEYS))
        for b in sorted(buckets):
            vals = buckets[b]
            cells = [f'{sum(vals[s]) / len(vals[s]):8.3f}' if vals[s] else f'{"-":>8}' for s, _ in KEYS]
            print(f'{b * window + 1:>5}-{(b + 1) * window:<5} ' + ' '.join(cells))


if __name__ == '__main__':
    main()

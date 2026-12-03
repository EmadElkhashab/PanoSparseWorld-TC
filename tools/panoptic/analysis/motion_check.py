#!/usr/bin/env python3
"""What the object tokens' motion forecasts are worth (12 Nov; before the motion design, docs/panoptic_plan.md 0b).

For the tokens matched to a true object at 0 s (eval_boxes.py's true positives at 2 m), the BEV centre error at each
future frame of five forecasts of the object's box, every one in the current ego frame:
  head      the token's own forecast (ObjectTokenHead._future: an offset from 0 s per frame)
  static    the 0 s box, unmoved
  cv        the 0 s box moved along the token's own velocity
  cv true   the 0 s box moved along the true velocity (what a constant velocity can reach)
  oracle    the 0 s box moved by the object's true motion (the 0 s error: what a perfect motion forecast leaves)
and the heading error of the head's forecast against the 0 s heading kept. Split into objects that move (true mean
speed to their last frame of at least 0.5 m/s) and objects that stand. Read-only, CPU.

  python tools/panoptic/analysis/motion_check.py <boxes.pkl from eval_boxes.py --save> <infos.pkl>
"""
import pickle
import sys

import numpy as np

sys.path.insert(0, '.')
from tools.panoptic.eval_boxes import NAMES, average_precision, in_range, load_boxes  # noqa: E402

GROUPS = {'vehicles': (3, 4, 5, 9, 10), 'riders and pedestrians': (2, 6, 7), 'barriers and cones': (1, 8)}
STEPS = (2, 4, 6)   # keyframes ahead: 1, 2, 3 s


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def main(argv):
    preds = {p['token']: p for p in pickle.load(open(argv[0], 'rb'))}
    infos = pickle.load(open(argv[1], 'rb'))['infos']
    index = {info['token']: i for i, info in enumerate(infos)}
    rows = []   # (class, moving, s, head, static, cv, cv true, oracle, yaw head, yaw kept, speed error)
    scored = [i for i, info in enumerate(infos) if info['token'] in preds]   # the samples the boxes were saved for
    for c in NAMES:
        cp, cg = [], {}
        for i in scored:
            info = infos[i]
            b, g = preds[info['token']]['boxes'], load_boxes(info['scene_name'], info['token'])
            keep = (b['classes'] == c) & in_range(b['centres'][:, :2], b['classes'])
            cp += [(i, float(s), xy, k) for s, xy, k in zip(b['scores'][keep], b['centres'][keep, :2],
                                                             np.nonzero(keep)[0])]
            gk = (g['classes'] == c) & (g['num_pts'] >= 1) & in_range(g['centres'][:, :2], g['classes'])
            cg[i] = (g['centres'][gk, :2], np.nonzero(gk)[0], g)
        ap, matches = average_precision([p[:3] for p in cp], {i: v[0] for i, v in cg.items()}, 2.0)
        if ap is None:
            continue
        for k, i, j, d in matches:
            p, g = preds[infos[i]['token']], cg[i][2]
            b, tok, gj = p['boxes'], cp[k][3], cg[i][1][j]
            chain, n = [], i
            for step in range(1, STEPS[-1] + 1):
                nxt = infos[n].get('next', '')
                n = index.get(nxt, n) if nxt else n
                if step in STEPS:
                    chain.append(load_boxes(infos[n]['scene_name'], infos[n]['token']))
            seen = []
            for s, fb in enumerate(chain):
                hit = np.nonzero(fb['ids'] == g['ids'][gj])[0]
                if len(hit):
                    m = p['fut2cur'][s + 1]
                    true = fb['centres'][hit[0]] @ m[:3, :3].T + m[:3, 3]
                    seen.append((s, true[:2], fb['yaw'][hit[0]] + np.arctan2(m[1, 0], m[0, 0])))
            if not seen:
                continue
            s_last, true_last, _ = seen[-1]
            moving = np.linalg.norm(true_last - g['centres'][gj, :2]) / (s_last + 1) >= 0.5
            c0, v, vt = b['centres'][tok, :2], b['velocity'][tok], g['velocity'][gj]
            vt = np.nan_to_num(vt)
            for s, true, yaw in seen:
                t = s + 1.0
                rows.append((c, moving, s, np.linalg.norm(b['future_centres'][tok, s, :2] - true),
                             np.linalg.norm(c0 - true), np.linalg.norm(c0 + v * t - true),
                             np.linalg.norm(c0 + vt * t - true), d,
                             abs(wrap(b['future_yaw'][tok, s] - yaw)), abs(wrap(b['yaw'][tok] - yaw)),
                             np.linalg.norm(v - vt)))
    rows = np.array(rows, float)
    print(f'{len(scored)} samples, {len(rows)} (true positive, future frame) pairs; '
          f'{100 * rows[:, 1].mean():.1f}% of them of moving objects')
    print('mean BEV centre error (m) at 1 / 2 / 3 s | heading error (degrees, median): the head, the 0 s heading kept '
          '| speed error (m/s, mean)')
    for name, classes in list(GROUPS.items()) + [('all', tuple(NAMES))]:
        for moving in (0, 1):
            sel = np.isin(rows[:, 0], classes) & (rows[:, 1] == moving)
            if not sel.any():
                continue
            r = rows[sel]
            out = [f'{name:24s} {"moving" if moving else "standing":8s} n {int((r[:, 2] == 0).sum()):6d}']
            for col, label in ((3, 'head'), (4, 'static'), (5, 'cv'), (6, 'cv true'), (7, 'oracle')):
                out.append(f'{label} ' + ' / '.join(f'{r[r[:, 2] == s, col].mean():.2f}' for s in range(3)))
            out.append('heading ' + ' / '.join(f'{np.degrees(np.median(r[r[:, 2] == s, 8])):.1f}' for s in range(3))
                       + ' against ' + ' / '.join(f'{np.degrees(np.median(r[r[:, 2] == s, 9])):.1f}' for s in range(3)))
            out.append(f'speed {r[r[:, 2] == 0, 10].mean():.2f}')
            print(' | '.join(out))


if __name__ == '__main__':
    main(sys.argv[1:])

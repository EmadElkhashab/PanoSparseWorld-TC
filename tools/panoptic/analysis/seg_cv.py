"""Scene-split 2-fold cross-validation of a gradient-boosted rejector on the segment features (seg_features.py): AUC
overall and per class, the false positives removed at a given loss of true positives, and the out-of-fold
probabilities for seg_drop_eval.py.
usage (repo root): python seg_cv.py FEATS.npz OUT_PROBS.npz"""
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

NAMES = ['others', 'barrier', 'bicycle', 'bus', 'car', 'constr', 'moto', 'ped', 'cone', 'trailer', 'truck']
NOT_FEATURES = ('i', 'id', 'target', 'max_iou')


def main(feats, out):
    d = np.load(feats)
    x, cols, scenes = d['x'], list(d['cols']), d['scenes']
    c = {n: a for a, n in enumerate(cols)}
    use = [a for a, n in enumerate(cols) if n not in NOT_FEATURES]
    y, scene = x[:, c['target']], scenes[x[:, c['i']].astype(int)]
    uniq = np.unique(scene)
    fold = np.isin(scene, uniq[np.random.default_rng(0).permutation(len(uniq))[:len(uniq) // 2]]).astype(int)
    p = np.zeros(len(x))
    for f in (0, 1):
        tr, te = (fold != f) & (y >= 0), fold == f
        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=50,
                                             categorical_features=[use.index(c['cls'])], random_state=0)
        clf.fit(x[tr][:, use], y[tr])
        p[te] = clf.predict_proba(x[te][:, use])[:, 1]
    lab = y >= 0
    print(f'rows {len(x)}, scored {lab.sum()}, true positives {int((y == 1).sum())} ({100 * (y == 1).sum() / lab.sum():.1f}%)')
    print(f'AUC all {roc_auc_score(y[lab], p[lab]):.3f}; head score alone {roc_auc_score(y[lab], x[lab, c["score"]]):.3f}')
    for k in range(1, 11):
        m = lab & (x[:, c['cls']] == k)
        if (y[m] == 1).any() and (y[m] == 0).any():
            print(f'  {NAMES[k]:8s} {m.sum():7d} rows, TP {100 * (y[m] == 1).mean():5.1f}%: AUC {roc_auc_score(y[m], p[m]):.3f}'
                  f' (score {roc_auc_score(y[m], x[m, c["score"]]):.3f})')
    tp, fp = p[lab & (y == 1)], p[lab & (y == 0)]
    for t in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
        print(f'  drop p < {t}: true positives lost {100 * (tp < t).mean():5.1f}%, false positives removed {100 * (fp < t).mean():5.1f}%')
    np.savez_compressed(out, i=x[:, c['i']].astype(np.int64), k=x[:, c['k']].astype(np.int64),
                        id=x[:, c['id']].astype(np.int64), p=p)


if __name__ == '__main__':
    main(*sys.argv[1:])

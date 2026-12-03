"""Val split in two by drive (nuScenes log, as nuScenes splits train from val: no log is in both), for the val-like
training test (31 Oct, docs/panoptic_plan.md): a refiner trained on one half's trunk outputs, which the trunk never saw
in training, as at test time, then scored on the other half. Logs go largest first to the half with fewer samples. Also
a size-matched control from the train scenes: whole scenes in a random order until it has as many samples as a half on
average. Writes OUT/infos_val_fold0.pkl, infos_val_fold1.pkl and infos_train_ctrl.pkl in the infos format (each scene
whole, in the original order). With --by-location, each fold's samples by location instead (from the written folds),
for per-location scores: OUT/infos_val_fold<f>_<location>.pkl.
usage (repo root): python tools/panoptic/analysis/val_folds.py [--by-location] [OUT]"""
import collections
import json
import os
import pickle
import sys

import numpy as np

ROOT = 'data/nuscenes/'


def drives():
    """Scene name -> log token, and log token -> location."""
    log_of = {s['name']: s['log_token'] for s in json.load(open(ROOT + 'v1.0-trainval/scene.json'))}
    place = {g['token']: g['location'] for g in json.load(open(ROOT + 'v1.0-trainval/log.json'))}
    return log_of, place


def main(out='work_dirs/valfold'):
    os.makedirs(out, exist_ok=True)
    log_of, place = drives()
    val = pickle.load(open(ROOT + 'nuscenes_infos_val_sweep_occ.pkl', 'rb'))
    count = collections.Counter(log_of[i['scene_name']] for i in val['infos'])
    fold, size = {}, [0, 0]
    for log, k in sorted(count.items(), key=lambda e: (-e[1], e[0])):
        f = int(size[1] < size[0])
        fold[log], size[f] = f, size[f] + k
    for f in (0, 1):
        infos = [i for i in val['infos'] if fold[log_of[i['scene_name']]] == f]
        pickle.dump(dict(infos=infos, metadata=val['metadata']), open(f'{out}/infos_val_fold{f}.pkl', 'wb'))
        scenes = {i['scene_name'] for i in infos}
        print(f'val fold {f}: {len(infos)} samples, {len(scenes)} scenes, {sum(v == f for v in fold.values())} logs, '
              f'{dict(collections.Counter(place[log_of[s]] for s in scenes))}')
    train = pickle.load(open(ROOT + 'nuscenes_infos_train_sweep_occ.pkl', 'rb'))
    per = collections.Counter(i['scene_name'] for i in train['infos'])
    keep, total = set(), 0
    for s in np.random.default_rng(0).permutation(sorted(per)):
        if total >= sum(size) / 2:
            break
        keep.add(s)
        total += per[s]
    infos = [i for i in train['infos'] if i['scene_name'] in keep]
    pickle.dump(dict(infos=infos, metadata=train['metadata']), open(f'{out}/infos_train_ctrl.pkl', 'wb'))
    print(f'train control: {len(infos)} samples, {len(keep)} scenes, {len({log_of[s] for s in keep})} logs, '
          f'{dict(collections.Counter(place[log_of[s]] for s in keep))}')


def by_location(out='work_dirs/valfold'):
    log_of, place = drives()
    for f in (0, 1):
        fold = pickle.load(open(f'{out}/infos_val_fold{f}.pkl', 'rb'))
        for loc in sorted({place[log_of[i['scene_name']]] for i in fold['infos']}):
            infos = [i for i in fold['infos'] if place[log_of[i['scene_name']]] == loc]
            pickle.dump(dict(infos=infos, metadata=fold['metadata']), open(f'{out}/infos_val_fold{f}_{loc}.pkl', 'wb'))
            print(f'val fold {f}, {loc}: {len(infos)} samples, {len({i["scene_name"] for i in infos})} scenes')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--by-location']:
        by_location(*sys.argv[2:])
    else:
        main(*sys.argv[1:])

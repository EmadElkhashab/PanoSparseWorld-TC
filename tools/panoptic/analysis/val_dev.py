"""Val split into a small part for choosing decode options and the rest (10 Nov, the second round of end-to-end designs,
docs/panoptic_plan.md section 0b): every 5th val scene, in the infos' order, goes to the dev part, so every location
and both day and night are in each part. A design's thresholds and claim rule are chosen on the dev part only; its
verdict on PanoBench's whole set must then also hold on the rest, which no choice has seen. Writes
OUT/infos_val_dev.pkl and OUT/infos_val_rest.pkl in the infos format (each scene whole, in the original order).
usage (repo root): python tools/panoptic/analysis/val_dev.py [OUT]"""
import pickle
import sys

VAL = 'data/nuscenes/nuscenes_infos_val_sweep_occ.pkl'


def dev_scenes(scene_names, every=5):
    """The scenes of the dev part: every `every`-th distinct scene, counted in order of first appearance from the
    third (so the val set's first scenes, which the training watch scores, stay in the rest)."""
    order = list(dict.fromkeys(scene_names))
    return set(order[2::every])


def main(out='data/panobench/splits'):
    import os
    os.makedirs(out, exist_ok=True)
    val = pickle.load(open(VAL, 'rb'))
    dev = dev_scenes([i['scene_name'] for i in val['infos']])
    for name, keep in (('dev', True), ('rest', False)):
        infos = [i for i in val['infos'] if (i['scene_name'] in dev) == keep]
        pickle.dump(dict(infos=infos, metadata=val['metadata']), open(f'{out}/infos_val_{name}.pkl', 'wb'))
        print(f'val {name}: {len(infos)} samples, {len({i["scene_name"] for i in infos})} scenes')


if __name__ == '__main__':
    main(*sys.argv[1:])

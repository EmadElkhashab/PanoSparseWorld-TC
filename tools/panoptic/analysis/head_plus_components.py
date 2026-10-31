"""Head IDs kept; the thing voxels left without an ID become connected-component segments (per class,
26-neighbourhood, at least MIN voxels), linked from frame to frame as in B2.
MIN 0 adds no components. RELABEL=1 first gives the voxels on a true object its class (oracle); RELABEL_FROM=stuff
or thing only those predicted as stuff or as a thing class, RELABEL_FRAC=f only those of a fixed share f of the objects.
usage: python head_plus_components.py PRED_DIR MIN OUT_JSON [WORKERS]"""
import json
import os
import os.path as osp
import sys
import zlib

import numpy as np

sys.path.insert(0, "/home/alkhashe/SparseWorld-TC/tools/panoptic")
from baselines import components, link, load_infos_with_poses, voxel_centers  # noqa: E402
from eval_panoptic import evaluate, load_gt, preds_from_file  # noqa: E402
from panoptic_metrics import FREE_CLASS, STUFF_CLASSES, THING_CLASSES, format_results  # noqa: E402

pred_dir, min_voxels, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
workers = int(sys.argv[4]) if len(sys.argv) > 4 else 8
root = "/home/alkhashe/SparseWorld-TC/data/nuscenes"
infos = load_infos_with_poses(f"{root}/nuscenes_infos_val_sweep_occ.pkl")
future_frames = [0, 2, 4, 6]
centers = voxel_centers()
OFFSET = 100000
RELABEL = os.environ.get("RELABEL") == "1"
FRAC = float(os.environ.get("RELABEL_FRAC", "1"))
FROM = os.environ.get("RELABEL_FROM", "all")


def get_pred(i, ks):
    out, prev, next_id = [], None, 1
    for (sem, inst, scores), k in zip(preds_from_file(osp.join(pred_dir, infos[i]["token"] + ".npz"), ks), ks):
        if RELABEL:
            gt_sem, gt_inst, _ = load_gt(f"{root}/occ3d_panoptic_tc", infos[i + future_frames[k]])
            on = (sem != FREE_CLASS) & (gt_inst > 0)
            if FROM != "all":
                on &= np.isin(sem, STUFF_CLASSES if FROM == "stuff" else THING_CLASSES)
            if FRAC < 1:
                keep = [g for g in np.unique(gt_inst[on])
                        if zlib.crc32(f'{infos[i]["scene_name"]}-{g}'.encode()) % 1000 < FRAC * 1000]
                on &= np.isin(gt_inst, keep)
            sem = np.where(on, gt_sem, sem)
        if min_voxels == 0:
            out.append((sem, inst, scores))
            continue
        rest = np.where(np.isin(sem, THING_CLASSES) & (inst == 0), sem, FREE_CLASS)
        comp, sizes = components(rest, min_voxels)
        if prev is None:
            ids, lut, next_id = comp, np.arange(comp.max() + 1), int(comp.max()) + 1
        else:
            psem, pids, pk = prev
            ids, lut, next_id = link(psem, pids, rest, comp, infos[i + future_frames[pk]]["pose"],
                                     infos[i + future_frames[k]]["pose"], centers, next_id)
        merged = np.where(ids > 0, ids + OFFSET, inst)
        sc = dict(scores)
        sc.update({int(lut[c]) + OFFSET: 0.01 for c in sizes})
        out.append((sem, merged, sc))
        prev = (rest, ids, k)
    return out


res = evaluate(infos, f"{root}/occ3d_panoptic_tc", future_frames, get_pred, range(len(infos)), log_every=2000,
               workers=workers)
print(format_results(res))
with open(out, "w") as f:
    json.dump(res, f, indent=1)

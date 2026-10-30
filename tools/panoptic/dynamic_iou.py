"""RQ3: does instance supervision improve the forecast of moving objects?

Per run and horizon:
- dynamic-class IoU: the IoU of the 8 dynamic classes (car, truck, bus, trailer, construction
  vehicle, pedestrian, motorcycle, bicycle) as val.py logged it (camera mask), and their mean;
- recall on the GT voxels of moving and of static object instances (camera mask): the share
  predicted with the right class, and the share predicted occupied at all. An instance moves if
  its annotated horizontal speed at that keyframe exceeds --speed-thr (devkit box_velocity).

A run is a work dir with val.log and preds/ (val.py --save-preds). Run from the repo root:
    python tools/panoptic/dynamic_iou.py work_dirs/e0 work_dirs/s2 work_dirs/s3-feat --workers 16
"""
import argparse
import json
import os
import os.path as osp
import re
import sys
from multiprocessing import Pool
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_panoptic import GRID, _single_thread, frame_targets, load_gt, load_infos, preds_from_file  # noqa: E402
from panoptic_metrics import FREE_CLASS  # noqa: E402

DYNAMIC = ("car", "truck", "bus", "trailer", "construction_vehicle", "pedestrian", "motorcycle", "bicycle")
HORIZONS = ("0 s", "1 s", "2 s", "3 s")


def dynamic_class_iou(val_log: str) -> List[Dict[str, float]]:
    """Per horizon: the dynamic classes' IoU from val.py's log, and their mean."""
    out = []
    for block in open(val_log).read().split("===> per class IoU of")[1:]:
        ious = dict(re.findall(r"===> (\w+) - IoU = ([0-9.]+)", block))
        if "car" not in ious:
            continue  # the occupied / free block that follows each semantic one
        row = {c: float(ious[c]) for c in DYNAMIC}
        row["mean"] = float(np.mean([row[c] for c in DYNAMIC]))
        out.append(row)
    return out


def instance_speeds(infos: Sequence[Mapping], nusc_root: str, version: str = "v1.0-trainval") -> Dict[str, Dict[str, float]]:
    """Per sample token: the horizontal speed (m/s) of each annotated instance token."""
    from nuscenes import NuScenes

    nusc = NuScenes(version=version, dataroot=nusc_root, verbose=False)
    out = {}
    for info in infos:
        speeds = {}
        for ann_token in nusc.get("sample", info["token"])["anns"]:
            v = np.nan_to_num(nusc.box_velocity(ann_token))  # NaN without neighbours: static
            speeds[nusc.get("sample_annotation", ann_token)["instance_token"]] = float(np.hypot(v[0], v[1]))
        out[info["token"]] = speeds
    return out


def count_recall(infos: Sequence[Mapping], gt_root: str, pred_dir: str, future_frames: Sequence[int],
                 speeds: Mapping[str, Mapping[str, float]], id_to_token: Mapping[str, Mapping[int, str]],
                 speed_thr: float, indices: Sequence[int], shape: Sequence[int] = GRID) -> np.ndarray:
    """Counts [horizon, static / moving, GT voxels / right class / occupied] over the samples."""
    counts = np.zeros((len(future_frames), 2, 3), dtype=np.int64)
    for i in indices:
        targets = frame_targets(infos, i, future_frames)
        if not targets:
            continue
        preds = preds_from_file(osp.join(pred_dir, infos[i]["token"] + ".npz"), [k for k, _ in targets], shape)
        for (k, j), (sem_pred, _, _) in zip(targets, preds):
            sem, inst, mask = load_gt(gt_root, infos[j])
            sel = (inst > 0) & mask
            ids, inverse = np.unique(inst[sel], return_inverse=True)
            tokens, speed = id_to_token[infos[j]["scene_name"]], speeds[infos[j]["token"]]
            moving = np.array([speed.get(tokens.get(int(i_d), ""), 0.0) > speed_thr for i_d in ids], bool)[inverse]
            right = sem_pred[sel] == sem[sel]
            occupied = sem_pred[sel] != FREE_CLASS
            for m in (0, 1):
                w = moving == bool(m)
                counts[k, m] += (w.sum(), (w & right).sum(), (w & occupied).sum())
    return counts


_JOB = None


def _count_chunk(indices: List[int]) -> np.ndarray:
    return count_recall(*_JOB, indices)


def recall_table(counts: np.ndarray) -> List[Dict[str, float]]:
    """Per horizon: recall (%) of moving and static voxels, by class and by occupancy, and counts."""
    rows = []
    for c in counts:
        row = {}
        for m, name in ((1, "moving"), (0, "static")):
            total = max(int(c[m, 0]), 1)
            row.update({f"{name}_class": 100.0 * c[m, 1] / total, f"{name}_occupied": 100.0 * c[m, 2] / total,
                        f"{name}_voxels": int(c[m, 0])})
        rows.append(row)
    return rows


def main(argv: Optional[Sequence[str]] = None) -> None:
    global _JOB
    ap = argparse.ArgumentParser(description="Dynamic-class IoU and moving / static object recall (RQ3).")
    ap.add_argument("runs", nargs="+", help="work dirs with val.log and preds/")
    ap.add_argument("--infos", default="data/nuscenes/nuscenes_infos_val_sweep_occ.pkl")
    ap.add_argument("--gt-root", default="data/nuscenes/occ3d_panoptic_tc")
    ap.add_argument("--nusc-root", default="data/nuscenes")
    ap.add_argument("--future-frames", type=int, nargs="+", default=[0, 2, 4, 6])
    ap.add_argument("--speed-thr", type=float, default=0.5, help="m/s above which an instance moves")
    ap.add_argument("--speeds", default="work_dirs/rq3/speeds.json", help="cache of the instance speeds")
    ap.add_argument("--max-samples", type=int, default=None, help="only the first N samples")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None, help="write the results as JSON")
    args = ap.parse_args(argv)

    infos = load_infos(args.infos)[:args.max_samples]
    if osp.exists(args.speeds):
        speeds = json.load(open(args.speeds))
    else:
        speeds = instance_speeds(load_infos(args.infos), args.nusc_root)
        os.makedirs(osp.dirname(args.speeds) or ".", exist_ok=True)
        json.dump(speeds, open(args.speeds, "w"))
    id_to_token = {s: {v: k for k, v in json.load(open(osp.join(args.gt_root, s, "id_map.json"))).items()}
                   for s in sorted({info["scene_name"] for info in infos})}

    results = {}
    for run in args.runs:
        _JOB = (infos, args.gt_root, osp.join(run, "preds"), args.future_frames, speeds, id_to_token, args.speed_thr)
        chunks = [list(range(n, min(n + 64, len(infos)))) for n in range(0, len(infos), 64)]
        if args.workers > 1:
            with Pool(args.workers, initializer=_single_thread) as pool:
                counts = sum(pool.map(_count_chunk, chunks))
        else:
            counts = sum(_count_chunk(c) for c in chunks)
        log = osp.join(run, "val.log")
        results[run] = dict(dynamic_iou=dynamic_class_iou(log) if osp.exists(log) and not args.max_samples else None,
                            recall=recall_table(counts))

    print("| Run | Dynamic-class mIoU 0/1/2/3 s | Moving: right class 0/1/2/3 s | Static: right class 0/1/2/3 s "
          "| Moving: occupied 0/1/2/3 s | Static: occupied 0/1/2/3 s |")
    print("|---|---|---|---|---|---|")
    for run, r in results.items():
        fmt = lambda key: " / ".join(f"{row[key]:.1f}" for row in r["recall"])
        dyn = " / ".join(f"{row['mean']:.1f}" for row in r["dynamic_iou"]) if r["dynamic_iou"] else "-"
        print(f"| {osp.basename(run.rstrip('/'))} | {dyn} | {fmt('moving_class')} | {fmt('static_class')} "
              f"| {fmt('moving_occupied')} | {fmt('static_occupied')} |")
    if args.out:
        json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Panoptic forecasting evaluation on Occ3D-nuScenes, shared by val.py and this CLI.

Sample i is scored at forecast frame k (keyframe step future_frames[k], keyframes 0.5 s
apart) only when the next future_frames[k] infos all belong to its scene. That is the
rule eval_miou in loaders/nuscenes_occ_dataset.py uses, so PQ per horizon covers the same
samples as mIoU. The frames that pass form the sequence that VPQ scores. Voxels outside
mask_camera are ignored for ground truth and prediction alike.

Ground truth: <gt-root>/<scene>/<token>/labels.npz written by gen_panoptic_occ3d.py
(semantics, instances, mask_camera), or PanoBench-nuScenes' <gt-root>/<scene>/<token>.npz (3 Nov; e.g.
data/panobench/canonical_occ/panobench_nuscenes/vs_0.4), whose valid_mask takes mask_camera's place. With
--full-horizons only the samples with every forecast frame in their scene are scored, as PanoBench does.

Predictions (--pred-dir): one <token>.npz per sample with, for each frame k,
  occ_loc_<k>   (N, 3) voxel indices
  sem_pred_<k>  (N,)   class per voxel
  inst_pred_<k> (N,)   instance ID per voxel, 0 = none (optional; without it, things score 0)
and optionally score_ids / score_vals: one confidence per instance ID for the sequence (AP).

Usage:
  python tools/panoptic/eval_panoptic.py --gt-as-pred --out work_dirs/l0/gt_vs_gt.json
  python tools/panoptic/eval_panoptic.py --pred-dir work_dirs/b1/preds --out work_dirs/b1/metrics.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import os.path as osp
import pickle
import time
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from panoptic_metrics import FREE_CLASS, PanopticForecastEvaluator, format_results

KEYFRAME_DT = 0.5  # seconds between nuScenes keyframes
GRID = (200, 200, 16)
Pred = Tuple[np.ndarray, np.ndarray, Mapping[int, float]]  # dense semantics, instances, {ID: score}


def frame_targets(infos: Sequence[Mapping], i: int, future_frames: Sequence[int]) -> List[Tuple[int, int]]:
    """(k, info index) for the forecast frames of sample i that stay inside its scene.

    future_frames must be ascending, so the frames that pass are always a prefix.
    """
    scene = infos[i]["scene_name"]
    out = []
    for k, step in enumerate(future_frames):
        j = i + step
        if j >= len(infos) or any(infos[i + s]["scene_name"] != scene for s in range(1, step + 1)):
            break
        out.append((k, j))
    return out


def sample_range(num: str, total: int) -> Tuple[int, int]:
    """The samples [lo, n) a run covers: 'all', a count N (the first N) or a range 'a:b', cut at total."""
    if ":" in num:
        lo, hi = num.split(":")
        return int(lo), min(int(hi), total)
    return 0, total if num == "all" else min(int(num), total)


def scene_start(infos: Sequence[Mapping], i: int) -> int:
    """The first sample of sample i's scene. The trunk's online test mode reads a sample's earlier camera frames from
    its feature cache, so a run that starts at i must first run the samples from here on."""
    first = i
    while first > 0 and infos[first - 1]["scene_name"] == infos[i]["scene_name"]:
        first -= 1
    return first


def in_protocol(infos: Sequence[Mapping], i: int, future_frames: Sequence[int]) -> bool:
    """Whether sample i is in PanoBench's forecasting set: every forecast frame lies in its scene."""
    return len(frame_targets(infos, i, future_frames)) == len(future_frames)


def load_gt(gt_root: str, info: Mapping) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    panobench = osp.join(gt_root, info["scene_name"], info["token"] + ".npz")
    if osp.exists(panobench):
        return load_panobench(panobench)
    d = np.load(osp.join(gt_root, info["scene_name"], info["token"], "labels.npz"))
    return d["semantics"], d["instances"], d["mask_camera"].astype(bool)


def load_panobench(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A PanoBench label file in our convention: semantics with free = FREE_CLASS (PanoBench's free is 0; its classes
    1-16 are Occ3D's), instances (persistent per scene, 0 = none) and its valid_mask. PanoBench numbers instances per
    class, and a frame often holds two objects of different classes with the same number, so an object's ID is its
    whole code, 1000 * class + instance (below 11000: only things have instances). The loader's twin is
    loaders/pipelines/loading.py: load_panobench_labels."""
    d = np.load(path, allow_pickle=False)
    shape = tuple(int(v) for v in d["volume_size"])
    occ = d["occupancy"].astype(np.int64)
    sem, inst = occ[:, 3] // 1000, occ[:, 3] % 1000
    semantics = np.full(shape, FREE_CLASS, dtype=np.uint8)
    instances = np.zeros(shape, dtype=np.uint16)
    loc = tuple(occ[:, :3].T)
    semantics[loc] = np.where(sem == 0, FREE_CLASS, sem)
    instances[loc] = np.where(inst > 0, occ[:, 3], 0)
    valid = np.unpackbits(d["valid_mask"], count=int(np.prod(shape))).reshape(shape).astype(bool)
    return semantics, instances, valid


def pred_from_sparse(r: Mapping, shape: Sequence[int] = GRID) -> Pred:
    """Dense prediction from occ_loc and sem_pred, plus inst_pred and inst_scores when present."""
    loc = tuple(np.asarray(r["occ_loc"], dtype=np.int64).reshape(-1, 3).T)
    sem = np.full(shape, FREE_CLASS, dtype=np.int64)
    inst = np.zeros(shape, dtype=np.int64)
    sem[loc] = r["sem_pred"]
    if r.get("inst_pred") is not None:
        inst[loc] = r["inst_pred"]
    return sem, inst, dict(r.get("inst_scores") or {})


def preds_from_file(path: str, ks: Sequence[int], shape: Sequence[int] = GRID) -> List[Pred]:
    """Frames ks of one prediction file in the --pred-dir format."""
    d = np.load(path)
    scores = dict(zip(d["score_ids"].tolist(), d["score_vals"].tolist())) if "score_ids" in d.files else {}
    return [pred_from_sparse({"occ_loc": d[f"occ_loc_{k}"], "sem_pred": d[f"sem_pred_{k}"],
                              "inst_pred": d[f"inst_pred_{k}"] if f"inst_pred_{k}" in d.files else None,
                              "inst_scores": scores}, shape)
            for k in ks]


GetPred = Callable[[int, List[int]], List[Pred]]
_JOB: Optional[tuple] = None  # (infos, gt_root, future_frames, get_pred), inherited by forked workers


def _accumulate(ev: PanopticForecastEvaluator, infos: Sequence[Mapping], gt_root: str,
                future_frames: Sequence[int], get_pred: Optional[GetPred],
                indices: Sequence[int]) -> PanopticForecastEvaluator:
    for i in indices:
        targets = frame_targets(infos, i, future_frames)
        gts = [load_gt(gt_root, infos[j]) for _, j in targets]
        if get_pred is None:
            preds = [(sem, inst, {}) for sem, inst, _ in gts]
        else:
            preds = get_pred(i, [k for k, _ in targets])
        ev.add_sequence([p[0] for p in preds], [p[1] for p in preds],
                        [g[0] for g in gts], [g[1] for g in gts], valid=[g[2] for g in gts],
                        horizons=[future_frames[k] * KEYFRAME_DT for k, _ in targets],
                        pred_scores=[p[2] for p in preds])
    return ev


def _evaluate_chunk(indices: List[int]) -> PanopticForecastEvaluator:
    return _accumulate(PanopticForecastEvaluator(), *_JOB, indices)


_LIMITS = None


def _single_thread() -> None:
    """Pool initializer: one BLAS/OpenMP thread per worker. Without it, every worker's large
    matrix products start a thread per core, and 16 workers drove a 40-core node to load 295."""
    global _LIMITS
    from threadpoolctl import threadpool_limits

    _LIMITS = threadpool_limits(1)  # kept alive for the worker's lifetime


def evaluate(
    infos: Sequence[Mapping],
    gt_root: str,
    future_frames: Sequence[int],
    get_pred: Optional[GetPred] = None,
    indices: Optional[Sequence[int]] = None,
    log_every: int = 0,
    workers: int = 1,
) -> Dict[str, object]:
    """Panoptic metrics over the samples in `indices` (default: all).

    get_pred(i, ks) returns the prediction of sample i for frames ks; None scores the
    ground truth against itself. Samples are scored in chunks that are merged in order,
    in forked processes when workers > 1 (get_pred may be a closure); the numbers are
    the same either way.
    """
    global _JOB
    idx = list(range(len(infos)) if indices is None else indices)
    chunks = [idx[a:a + 50] for a in range(0, len(idx), 50)]
    ev, done, t0 = PanopticForecastEvaluator(), 0, time.time()
    pool = None
    try:
        if workers > 1:
            _JOB = (infos, gt_root, future_frames, get_pred)
            pool = mp.get_context("fork").Pool(workers, initializer=_single_thread)
            parts = pool.imap(_evaluate_chunk, chunks)
        else:
            parts = (_accumulate(PanopticForecastEvaluator(), infos, gt_root, future_frames, get_pred, c)
                     for c in chunks)
        for chunk, part in zip(chunks, parts):
            ev.merge(part)
            done += len(chunk)
            if log_every and done // log_every > (done - len(chunk)) // log_every:
                print(f"{done}/{len(idx)} samples, {time.time() - t0:.0f}s", flush=True)
    finally:
        if pool:
            pool.terminate()
            pool.join()
        _JOB = None
    return ev.compute()


def load_infos(path: str) -> List[Dict[str, str]]:
    """Scene name and token per sample, in the order NuScenesDataset.load_annotations uses."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    return [{"scene_name": e["scene_name"], "token": e["token"]}
            for e in sorted(data["infos"], key=lambda e: e["timestamp"])]


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--infos", default="data/nuscenes/nuscenes_infos_val_sweep_occ.pkl")
    ap.add_argument("--gt-root", default="data/nuscenes/occ3d_panoptic_tc")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pred-dir", help="one <token>.npz per sample, format above")
    src.add_argument("--gt-as-pred", action="store_true", help="score the labels against themselves")
    ap.add_argument("--future-frames", type=int, nargs="+", default=[0, 2, 4, 6])
    ap.add_argument("--max-samples", type=int, default=None, help="only the first N samples")
    ap.add_argument("--full-horizons", action="store_true",
                    help="only samples with every forecast frame in their scene (PanoBench's sample set)")
    ap.add_argument("--workers", type=int, default=1, help="processes; 16 score all of val in about 1.5 min (1 process: 13 min)")
    ap.add_argument("--out", default=None, help="write the results as JSON")
    args = ap.parse_args(argv)

    infos = load_infos(args.infos)
    indices = range(min(len(infos), args.max_samples or len(infos)))
    if args.full_horizons:
        indices = [i for i in indices if len(frame_targets(infos, i, args.future_frames)) == len(args.future_frames)]
    get_pred = None
    if args.pred_dir:
        def get_pred(i: int, ks: List[int]) -> List[Pred]:
            return preds_from_file(osp.join(args.pred_dir, infos[i]["token"] + ".npz"), ks)
    res = evaluate(infos, args.gt_root, args.future_frames, get_pred, indices, log_every=500,
                   workers=args.workers)
    print(format_results(res))
    if args.out:
        os.makedirs(osp.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

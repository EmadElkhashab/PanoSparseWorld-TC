#!/usr/bin/env python3
"""PanoBench's official ray metrics, RayIoU and RayPQ at 1 / 2 / 4 m, on a --pred-dir (3 Nov).

A port of PanoBench's evaluator (github.com/fengyi233/PanoBench, MIT: evaluator/ray.py, panoptic.py, occ_metric.py), whose
ray renderer is our lib/dvr (the same files). Per frame, a ray leaves each of the 6 cameras through every 4th pixel of
the network's input image (256 x 704 after the test-time resize and crop) and stops at the first occupied voxel of the
ground truth and of the prediction, both set to free outside the frame's valid mask. Rays whose ground truth hits
nothing are not scored.
- RayIoU, per class: a ray is a true positive when the classes agree and the depths differ by less than the threshold.
- RayPQ, per class: segments over the rays (instance IDs for things, one segment per stuff class) match at IoU > 0.5,
  where a ray joins an intersection only when both hit and their depths differ by less than the threshold. TP, FP, FN
  and the IoUs are summed over the frames, and PQ averages the 16 classes.
PanoBench scores the current frame (0 s) of every val sample. --future-frames 0 2 4 6 also scores the forecast frames,
each from its own keyframe's cameras (our extension; then only samples with every horizon in their scene, as
eval_panobench.py). Predictions use our classes: 'others' (0) and free (17) are PanoBench's free.
The first run compiles lib/dvr (torch.utils.cpp_extension) and needs the env's compilers on PATH, CUDA_HOME, CC and CXX.
Usage (on a GPU, from the repo root):
  python tools/panoptic/eval_raypq.py --pred-dir work_dirs/panobench/s2-mln-pb/preds --workers 6
"""
import argparse
import multiprocessing as mp
import os.path as osp
import pickle
import sys

import numpy as np
import torch
from pyquaternion import Quaternion
from torch.utils.cpp_extension import load

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_panobench import C, NAMES, PB_ROOT, to_panobench  # noqa: E402
from eval_panoptic import _single_thread, frame_targets, load_gt, preds_from_file  # noqa: E402

THRESHOLDS = (1.0, 2.0, 4.0)
CLASSES = tuple(range(1, C))  # PanoBench's scored classes; free is 0
THINGS = tuple(range(1, 11))
ORIGIN, VOXEL = np.array([-40.0, -40.0, -2.0]), 0.4  # PanoBench-nuScenes vs_0.4
STRIDE = 4
_JOB = None
_DVR = None


def load_dvr():
    return load('dvr', sources=['lib/dvr/dvr.cpp', 'lib/dvr/dvr.cu'], extra_cuda_cflags=['-allow-unsupported-compiler'],
                extra_ldflags=[f'-L{sys.prefix}/lib'])  # the conda env keeps libcudart in lib, not lib64


def test_ida(ida_aug_conf):
    """RandomTransformImage's test-time resize and crop as a 4 x 4 matrix on [u d, v d, d, 1]."""
    H, W = ida_aug_conf['H'], ida_aug_conf['W']
    fH, fW = ida_aug_conf['final_dim']
    s = max(fH / H, fW / W)
    newW, newH = int(W * s), int(H * s)
    crop_h = int((1 - np.mean(ida_aug_conf['bot_pct_lim'])) * newH) - fH
    crop_w = int(max(0, newW - fW) / 2)
    ida = np.eye(4)
    ida[0, 0] = ida[1, 1] = s
    ida[:2, 2] = -crop_w, -crop_h
    return ida


def occ2img(info, ida):
    """Per camera, the label frame (the ego at the keyframe) to the network's input pixels, ida @ lidar2img @ ego2lidar
    as NuScenesOccDataset.get_data_info builds it; PanoBench's global2img @ ego2global."""
    lidar2ego = np.eye(4)
    lidar2ego[:3, :3] = Quaternion(info['lidar2ego_rotation']).rotation_matrix
    lidar2ego[:3, 3] = info['lidar2ego_translation']
    mats = []
    for cam in info['cams'].values():
        cam2lidar = np.eye(4)
        cam2lidar[:3, :3], cam2lidar[:3, 3] = cam['sensor2lidar_rotation'], cam['sensor2lidar_translation']
        viewpad = np.eye(4)
        viewpad[:3, :3] = cam['cam_intrinsic']
        mats.append(ida @ viewpad @ np.linalg.inv(cam2lidar) @ np.linalg.inv(lidar2ego))
    return np.stack(mats)


def camera_rays(mats, hw):
    """PanoBench's build_camera_rays: per camera its centre, and per pixel a point 1 m along the ray (ego frame)."""
    ys, xs = np.arange(0, hw[0], STRIDE) + 0.5, np.arange(0, hw[1], STRIDE) + 0.5
    yy, xx = np.meshgrid(ys, xs, indexing='ij')
    pixels = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size), np.ones(xx.size)], axis=1)
    origins, points, tindex = [], [], []
    for c, m in enumerate(mats):
        inv = np.linalg.inv(m)
        o = inv @ np.array([0.0, 0.0, 0.0, 1.0])
        o = o[:3] / o[3]
        p = pixels @ inv.T
        d = p[:, :3] / p[:, 3:] - o
        points.append(o + d / np.linalg.norm(d, axis=1, keepdims=True))
        origins.append(o)
        tindex.append(np.full(len(pixels), c))
    return tuple(a.astype(np.float32) for a in (np.stack(origins), np.concatenate(points), np.concatenate(tindex)))


def panoptic(sem, inst, valid):
    """PanoBench's normalize_panoptic_grid and _masked_panoptic: its classes, one segment (ID 1) per stuff class, free
    and ID 0 outside the valid mask."""
    sem = to_panobench(sem)
    inst = np.where(np.isin(sem, THINGS), inst, sem != 0).astype(np.int64)
    return np.where(valid, sem, 0), np.where(valid, inst, 0)


def hits(sem, inst, rays):
    """PanoBench's render_camera_ray_hits: class, ID and depth (m) of each ray's first occupied voxel; 0, 0 and -1 for a
    ray that hits nothing."""
    offset = torch.tensor(ORIGIN, dtype=torch.float32)  # in float32 as theirs: a ray along a voxel face picks its side
    origins, points = (((torch.from_numpy(a) - offset) / VOXEL)[None].cuda().contiguous() for a in rays[:2])
    tindex = torch.from_numpy(rays[2])[None].cuda().contiguous()
    sigma = torch.from_numpy((sem != 0).astype(np.float32)).permute(2, 1, 0)[None, None].contiguous().cuda()
    dist, _, coord = _DVR.render_forward(sigma, origins, points, tindex, [1, *sem.shape[::-1]], 'test')
    depth = dist[0].cpu().numpy() * VOXEL
    coord = tuple(np.clip(coord[0].long().cpu().numpy(), 0, np.array(sem.shape) - 1).T)
    hit = (depth >= 0) & (sem[coord] != 0)
    return np.where(hit, sem[coord], 0), np.where(hit, inst[coord], 0), np.where(hit, depth, -1.0)


def class_stat(ps, pi, gs, gi, valid, c, inter_ok):
    """PanoBench's panoptic_class_stat over rays: (TP, FP, FN, summed IoU) of class c."""
    m = valid & ((gs == c) | (ps == c))
    if not m.any():
        return 0, 0, 0, 0.0
    g, p = np.where(gs[m] == c, gi[m], 0), np.where(ps[m] == c, pi[m], 0)
    g_ids, g_area = np.unique(g[g > 0], return_counts=True)
    p_ids, p_area = np.unique(p[p > 0], return_counts=True)
    pair = (g > 0) & (p > 0) & inter_ok[m]
    found = []
    if pair.any():
        g_area, p_area = dict(zip(g_ids.tolist(), g_area.tolist())), dict(zip(p_ids.tolist(), p_area.tolist()))
        pairs, counts = np.unique(np.stack([g[pair], p[pair]], axis=1), axis=0, return_counts=True)
        for (a, b), n in zip(pairs.tolist(), counts.tolist()):
            iou = n / (g_area[a] + p_area[b] - n)
            if iou > 0.5:
                found.append((iou, a, b))
    used_g, used_p, iou_sum = set(), set(), 0.0
    for iou, a, b in sorted(found, reverse=True):
        if a not in used_g and b not in used_p:
            used_g.add(a)
            used_p.add(b)
            iou_sum += iou
    return len(used_g), len(p_ids) - len(used_p), len(g_ids) - len(used_g), iou_sum


def frame_stats(pred, gt):
    """One frame's RayIoU confusion [C, C] and depth failures [thresholds, C] (PanoBench's ray_iou_stats), and its
    RayPQ statistics [thresholds, C, 4] = TP, FP, FN, IoU (ray_pq_stats)."""
    (ps, pi, pd), (gs, gi, gd) = pred, gt
    valid = gs != 0
    confusion = np.bincount(C * gs[valid] + ps[valid], minlength=C * C).reshape(C, C)
    error = np.abs(pd - gd)
    failed = np.stack([np.bincount(gs[valid & (ps == gs) & (error >= t)], minlength=C) for t in THRESHOLDS])
    pq = np.zeros((len(THRESHOLDS), C, 4))
    for n, t in enumerate(THRESHOLDS):
        ok = (pd >= 0) & (gd >= 0) & (error < t)
        for c in CLASSES:
            pq[n, c] = class_stat(ps, pi, gs, gi, valid, c, ok)
    return confusion, failed, pq


def summarize_rayiou(confusion, failed):
    """PanoBench's summarize_rayiou: mean RayIoU over the classes present, per threshold."""
    gt, pred = confusion.sum(1), confusion.sum(0)
    tp = np.diag(confusion)[None] - failed
    union = gt[None] + pred[None] - tp
    iou = np.where((union > 0) & (gt[None] > 0), tp / np.maximum(union, 1), np.nan)[:, 1:]
    return np.nanmean(iou, axis=1)


def summarize_pq(stats, classes=CLASSES):
    """PanoBench's summarize_panoptic: PQ over the classes with any TP, FP or FN, per threshold."""
    out = []
    for s in stats:
        tp, fp, fn, iou = s[list(classes)].T
        denom = tp + 0.5 * fp + 0.5 * fn
        out.append(np.mean(iou[denom > 0] / denom[denom > 0]) if (denom > 0).any() else np.nan)
    return np.array(out)


def sample_stats(indices):
    infos, gt_root, pred_dir, steps, ida, hw = _JOB
    confusion = np.zeros((len(steps), C, C), np.int64)
    failed = np.zeros((len(steps), len(THRESHOLDS), C), np.int64)
    pq = np.zeros((len(steps), len(THRESHOLDS), C, 4))
    for i in indices:
        targets = frame_targets(infos, i, steps)
        preds = preds_from_file(osp.join(pred_dir, infos[i]['token'] + '.npz'), [k for k, _ in targets])
        for (k, j), (sem_p, inst_p, _) in zip(targets, preds):
            sem_g, inst_g, valid = load_gt(gt_root, infos[j])
            rays = camera_rays(occ2img(infos[j], ida), hw)
            out = frame_stats(hits(*panoptic(sem_p, inst_p, valid), rays), hits(*panoptic(sem_g, inst_g, valid), rays))
            confusion[k] += out[0]
            failed[k] += out[1]
            pq[k] += out[2]
    return confusion, failed, pq


def _init_worker(job):
    """Pool initializer: one BLAS thread, the job, and lib/dvr loaded in the worker's own CUDA context."""
    global _JOB, _DVR
    _single_thread()
    _JOB, _DVR = job, load_dvr()


def load_full_infos(path):
    """The val infos with their camera calibrations, in eval_panoptic.load_infos' order."""
    with open(path, 'rb') as f:
        return sorted(pickle.load(f)['infos'], key=lambda e: e['timestamp'])


def main(argv=None):
    global _JOB, _DVR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred-dir', required=True)
    ap.add_argument('--infos', default='data/nuscenes/nuscenes_infos_val_sweep_occ.pkl')
    ap.add_argument('--gt-root', default=PB_ROOT)
    ap.add_argument('--future-frames', type=int, nargs='+', default=[0])
    ap.add_argument('--final-dim', type=int, nargs=2, default=[256, 704], help="the network's input image (H W)")
    ap.add_argument('--max-samples', type=int, default=None)
    ap.add_argument('--workers', type=int, default=6, help='processes, each with its own CUDA context; 0: this one')
    args = ap.parse_args(argv)
    infos = load_full_infos(args.infos)
    steps = args.future_frames
    n = min(len(infos), args.max_samples or len(infos))
    idx = [i for i in range(n) if len(frame_targets(infos, i, steps)) == len(steps)]
    ida = test_ida(dict(H=900, W=1600, final_dim=args.final_dim, bot_pct_lim=(0.0, 0.0)))
    # compiled here once, before the workers load it. The loader asks CUDA for the cards' architectures, which starts
    # CUDA in this process, so the workers are spawned: a forked child cannot use CUDA.
    _DVR = load_dvr()
    _JOB = (infos, args.gt_root, args.pred_dir, steps, ida, tuple(args.final_dim))
    chunks = [idx[a:a + 25] for a in range(0, len(idx), 25)]
    parts = []
    if args.workers:
        with mp.get_context('spawn').Pool(args.workers, initializer=_init_worker, initargs=(_JOB,)) as pool:
            parts = list(pool.imap_unordered(sample_stats, chunks))
    else:
        parts = [sample_stats(c) for c in chunks]
    confusion, failed, pq = (sum(p[m] for p in parts) for m in range(3))
    tags = [f'{s * 0.5:g}s' for s in steps]
    print(f'[rays] {len(idx)} samples of {n} | rays through every {STRIDE}th pixel of '
          f'{args.final_dim[0]} x {args.final_dim[1]}, 6 cameras')
    print('Horizon'.ljust(16) + ''.join(t.rjust(9) for t in tags))
    rows = [(f'RayIoU@{t:g}m', [100 * summarize_rayiou(confusion[k], failed[k])[n] for k in range(len(steps))])
            for n, t in enumerate(THRESHOLDS)]
    for name, classes in (('RayPQ', CLASSES), ('RayPQ_th', THINGS), ('RayPQ_st', CLASSES[len(THINGS):])):
        rows += [(f'{name}@{t:g}m', [100 * summarize_pq(pq[k], classes)[n] for k in range(len(steps))])
                 for n, t in enumerate(THRESHOLDS)]
    for name, vals in rows:
        print(name.ljust(16) + ''.join(f'{v:9.2f}' for v in vals))
    print(f'per class RayPQ@2m at {" / ".join(tags)}')
    for c in CLASSES:
        print(f'  {NAMES[c]:22s}' + ' / '.join(f'{100 * summarize_pq(pq[k], (c,))[1]:.1f}' for k in range(len(steps))))


if __name__ == '__main__':
    main()

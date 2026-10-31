"""Oracle for r6's depth head: the trained refiner fed the depths of the labels rendered into the current views (the
depth head's training targets, render_labels; surfaces nearer than its range in its first bin, farther ones as no
surface) in place of its own predictions, beside its own on the same first N consecutive val samples (each sample is
run once per mode, so both see the same inputs). If the oracle gains little, depth precision is not what limits r6;
the refiner was trained on its own coarse depths, so the oracle is a lower bound on what exact depths could give.
Prints quick_eval's RESULT line per mode. usage (repo root):
  CUDA_VISIBLE_DEVICES=1 python tools/panoptic/analysis/depth_oracle.py CONFIG CKPT [N] [MODES]
MODES: comma-separated, default real,oracle; names starting with oracle use the rendered depths."""
import importlib
import sys

import numpy as np
import torch

sys.path[:0] = ['.', 'tools/panoptic']
from mmcv import Config  # noqa: E402
from mmcv.parallel import collate, scatter  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402
from mmdet3d.datasets import build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402
from eval_panoptic import evaluate, load_gt, pred_from_sparse  # noqa: E402
from loaders.pipelines.render_labels import render_labels  # noqa: E402

FREE = 17
ROOT = 'data/nuscenes/occ3d_panoptic_tc'


def true_bins(ref, data, info):
    """The depth bins of the labels rendered into the current frame's 6 views: [6, h, w] long."""
    m = data['img_metas']
    while isinstance(m, (list, tuple)):
        m = m[0]
    occ2img = np.asarray(m['lidar2img'][:6], np.float64) @ np.asarray(m['ego2lidar'])
    sem, _, mask = load_gt(ROOT, info)
    idx = np.argwhere(mask & (sem != FREE))
    _, dep = render_labels(idx, sem[tuple(idx.T)].astype(np.uint8), occ2img, m['img_shape'][0][:2], with_depth=True)
    dep = torch.from_numpy(dep)
    t = ref._depth_target(dep)
    t = torch.where(dep >= ref.depth_range[1], torch.full_like(t, ref.depth_bins), t)
    return torch.where(t < 0, torch.zeros_like(t), t)


def compact(frames):
    """A test output's frames in small dtypes (about 4x less memory; pred_from_sparse widens them again)."""
    dt = dict(occ_loc=np.int16, sem_pred=np.uint8, sem_pred_trunk=np.uint8, inst_pred=np.int32)
    return [{k: np.asarray(v.cpu() if hasattr(v, 'cpu') else v).astype(dt[k]) if k in dt and v is not None else v
             for k, v in f.items()} for f in frames]


def result(outs, infos, steps, n, Metric_mIoU):
    """quick_eval's RESULT line (merged and trunk mIoU, IoU, PQ per horizon, VPQ)."""
    res = evaluate(infos, ROOT, steps, lambda i, ks: [pred_from_sparse(outs[i][k]) for k in ks], indices=range(n))
    miou, trunk_miou = [], []
    for k, step in enumerate(steps):
        sem_m, occ_m = Metric_mIoU(use_image_mask=True), Metric_mIoU(num_classes=2, use_image_mask=True)
        trunk_m = Metric_mIoU(use_image_mask=True)
        for i in range(n):
            j = i + step
            if j >= len(infos) or any(infos[i + s]['scene_name'] != infos[i]['scene_name'] for s in range(1, step + 1)):
                continue
            gt = np.load(f'{ROOT}/{infos[j]["scene_name"]}/{infos[j]["token"]}/labels.npz')
            masks = gt['semantics'], gt['mask_lidar'].astype(bool), gt['mask_camera'].astype(bool)
            pred = pred_from_sparse(outs[i][k])[0].astype(np.uint8)
            for m in (sem_m, occ_m):
                m.add_batch(pred, *masks)
            r = outs[i][k]
            trunk = pred_from_sparse(dict(occ_loc=r['occ_loc'], sem_pred=r.get('sem_pred_trunk', r['sem_pred'])))[0]
            trunk_m.add_batch(trunk.astype(np.uint8), *masks)
        miou.append((sem_m.count_miou(), occ_m.count_miou()))
        trunk_miou.append(trunk_m.count_miou())
    h = res['per_horizon']
    return ('merged mIoU ' + ' / '.join(f'{m:.1f}' for m, _ in miou) + ' | IoU ' + ' / '.join(f'{o:.1f}' for _, o in miou)
            + ' | PQ_th ' + ' / '.join(f'{100 * h[k]["PQ_th"]:.1f}' for k in h)
            + ' | PQ_st ' + ' / '.join(f'{100 * h[k]["PQ_st"]:.1f}' for k in h)
            + f' | VPQ {100 * res["VPQ"]:.1f}' + ' | trunk mIoU ' + ' / '.join(f'{m:.1f}' for m in trunk_miou))


def main(config, ckpt, n=300, modes='real,oracle'):
    importlib.import_module('models')
    importlib.import_module('loaders')
    from loaders.old_metrics import Metric_mIoU
    cfg = Config.fromfile(config)
    model = build_model(cfg.model)
    load_checkpoint(model, ckpt, map_location='cpu', strict=True)
    model.cuda().eval()
    ref, cur = model.voxel_refiner, {}
    orig = ref._image_maps

    def maps(feat, **kw):
        out = orig(feat, **kw)
        if kw.get('with_depth') and cur.get('bins') is not None:
            dlog = out[2].clone()
            dlog[:6] = -10.0
            dlog[:6].scatter_(1, cur['bins'].to(dlog.device)[:, None], 10.0)
            out = (*out[:2], dlog)
        return out
    ref._image_maps = maps
    ds = build_dataset(cfg.data.val)
    infos = [dict(scene_name=i['scene_name'], token=i['token']) for i in ds.data_infos]
    n, modes = int(n), modes.split(',')
    outs = {k: [] for k in modes}
    for i in range(n):
        data = scatter(collate([ds[i]], samples_per_gpu=1), [0])[0]
        bins = true_bins(ref, data, ds.data_infos[i])
        for k in modes:
            cur['bins'] = bins if k.startswith('oracle') else None
            with torch.no_grad():
                outs[k].append(compact(model(return_loss=False, rescale=True, **data)))
    for k in modes:
        print(f'RESULT {k} {ckpt}: ' + result(outs[k], infos, cfg.future_frames, n, Metric_mIoU), flush=True)
    return outs


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], *sys.argv[3:])

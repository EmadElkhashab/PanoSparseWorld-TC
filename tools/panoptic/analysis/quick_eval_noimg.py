"""Quick val check of a panoptic checkpoint on the first N consecutive val samples: mIoU / IoU per
horizon (camera mask, like eval_miou) and panoptic metrics. "merged mIoU" scores the panoptic output,
whose classes a confident query may set; "trunk mIoU", printed last, scores the trunk's own forecast
before that merge, which is what tools/panoptic/train_watch.sh guards. Run from the repo root:
python tools/panoptic/quick_eval.py <config> <checkpoint> <N>"""
import importlib
import sys

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint

sys.path.insert(0, '.')
sys.path.insert(0, 'tools/panoptic')
from mmdet3d.datasets import build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402
from eval_panoptic import evaluate, load_gt, pred_from_sparse  # noqa: E402

importlib.import_module('models')
importlib.import_module('loaders')
from loaders.old_metrics import Metric_mIoU  # noqa: E402

cfg = Config.fromfile(sys.argv[1])
n = int(sys.argv[3])
model = build_model(cfg.model)
load_checkpoint(model, sys.argv[2], map_location='cpu', strict=True)
model.cuda().eval()
# one-off (29 Oct): zero the refiner's image channels (all but the time channel) to see whether r3 uses them
_iv = model.voxel_refiner._image_volume
def _zeroed(outs):
    v = _iv(outs)
    return torch.cat([torch.zeros_like(v[:, :-1]), v[:, -1:]], 1)
model.voxel_refiner._image_volume = _zeroed
ds = build_dataset(cfg.data.val)
infos = [dict(scene_name=i['scene_name'], token=i['token']) for i in ds.data_infos]
steps = cfg.future_frames
outs = []
for i in range(n):
    data = scatter(collate([ds[i]], samples_per_gpu=1), [0])[0]
    with torch.no_grad():
        outs.append(model(return_loss=False, rescale=True, **data))

res = evaluate(infos, 'data/nuscenes/occ3d_panoptic_tc', steps,
               lambda i, ks: [pred_from_sparse(outs[i][k]) for k in ks], indices=range(n))
miou, trunk_miou = [], []
for k, step in enumerate(steps):
    sem_m, occ_m = Metric_mIoU(use_image_mask=True), Metric_mIoU(num_classes=2, use_image_mask=True)
    trunk_m = Metric_mIoU(use_image_mask=True)
    for i in range(n):
        j = i + step
        if j >= len(infos) or any(infos[i + s]['scene_name'] != infos[i]['scene_name'] for s in range(1, step + 1)):
            continue
        gt = np.load(f'data/nuscenes/occ3d_panoptic_tc/{infos[j]["scene_name"]}/{infos[j]["token"]}/labels.npz')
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
print('RESULT ' + sys.argv[2] + ': merged mIoU ' + ' / '.join(f'{m:.1f}' for m, _ in miou) + ' | IoU ' + ' / '.join(f'{o:.1f}' for _, o in miou)
      + ' | PQ_th ' + ' / '.join(f'{100 * h[k]["PQ_th"]:.1f}' for k in h) + ' | PQ_st ' + ' / '.join(f'{100 * h[k]["PQ_st"]:.1f}' for k in h)
      + f' | VPQ {100 * res["VPQ"]:.1f}' + ' | trunk mIoU ' + ' / '.join(f'{m:.1f}' for m in trunk_miou), flush=True)

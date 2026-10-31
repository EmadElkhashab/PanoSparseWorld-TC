"""How well does r6's depth head place the first surface on each image cell's ray? On every STEP-th sample (val, or a
train-scene list), the head's depth (expected over the in-range bins, and its most likely bin) against the depths of
the labels rendered into the current views (render_labels, as the training targets), over all cells with a surface and
over those showing an object (classes 1-10). usage (repo root):
  CUDA_VISIBLE_DEVICES=1 python tools/panoptic/analysis/depth_check.py CONFIG CKPT [STEP] [INFOS]"""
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
from eval_panoptic import load_gt  # noqa: E402
from loaders.pipelines.render_labels import render_labels  # noqa: E402

FREE = 17


def main(config, ckpt, step=20, infos=None):
    importlib.import_module('models')
    importlib.import_module('loaders')
    cfg = Config.fromfile(config)
    if infos:
        cfg.data.val.ann_file = infos

    def offline(ts):  # every sample loads all its frames (the online loader expects the previous sample's in memory)
        for t in ts:
            if t.get('type') == 'LoadMultiViewImageFromMultiSweeps':
                t['force_offline'] = True
            offline(t.get('transforms', []))
    offline(cfg.data.val.pipeline)
    model = build_model(cfg.model)
    load_checkpoint(model, ckpt, map_location='cpu', strict=True)
    model.cuda().eval()
    ref, cap = model.voxel_refiner, {}
    orig = ref._image_maps

    def maps(feat, **kw):
        out = orig(feat, **kw)
        if kw.get('with_depth'):
            cap['depth'] = out[2]
        return out
    ref._image_maps = maps
    lo, hi = ref.depth_range
    nb = ref.depth_bins
    centres = lo + (np.arange(nb) + 0.5) * (hi - lo) / nb
    ds = build_dataset(cfg.data.val)
    stats = {k: [] for k in ('all', 'objects')}
    for i in range(0, len(ds), int(step)):
        data = scatter(collate([ds[i]], samples_per_gpu=1), [0])[0]
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        prob = cap['depth'][:6].float().softmax(1).cpu().numpy()                 # [6, nb + 1, h, w]
        m = data['img_metas']
        while isinstance(m, (list, tuple)):
            m = m[0]
        occ2img = np.asarray(m['lidar2img'][:6], np.float64) @ np.asarray(m['ego2lidar'])
        sem, _, mask = load_gt('data/nuscenes/occ3d_panoptic_tc', ds.data_infos[i])
        idx = np.argwhere(mask & (sem != FREE))
        seg, dep = render_labels(idx, sem[tuple(idx.T)].astype(np.uint8), occ2img, m['img_shape'][0][:2],
                                 with_depth=True)
        p = prob[:, :nb]
        expect = (p * centres[None, :, None, None]).sum(1) / np.maximum(p.sum(1), 1e-6)
        best = centres[p.argmax(1)]
        on = (dep >= lo) & (dep < hi)
        for key, sel in (('all', on), ('objects', on & (seg >= 1) & (seg <= 10))):
            d, e, b = dep[sel], expect[sel], best[sel]
            stats[key].append(np.stack([np.abs(e - d) / d, np.maximum(e / d, d / e) < 1.25, np.abs(b - d) <= 0.5,
                                        np.abs(b - d) <= 1.0, e - d], 1))
    for key, rows in stats.items():
        a = np.concatenate(rows)
        print(f'{key:8s} {len(a):9d} cells: abs rel {a[:, 0].mean():.3f}, delta < 1.25 {100 * a[:, 1].mean():.1f}%, '
              f'best bin within 0.5 m {100 * a[:, 2].mean():.1f}% / 1 m {100 * a[:, 3].mean():.1f}%, '
              f'median error {np.median(a[:, 4]):+.2f} m (positive: too far)')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], *sys.argv[3:])

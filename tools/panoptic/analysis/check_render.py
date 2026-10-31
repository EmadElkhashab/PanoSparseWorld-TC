"""Rendered 2D labels on real training samples (r5 config): shape, labelled share, class mix, time, and overlays of
the six current views. usage (repo root): python check_render.py OUT_DIR [N]"""
import sys
import time

import numpy as np

sys.path.insert(0, '.')
import loaders  # noqa: F401,E402  (registers the datasets and pipelines)
from mmcv import Config  # noqa: E402
from mmdet3d.datasets import build_dataset  # noqa: E402
from PIL import Image  # noqa: E402

out_dir, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5
cfg = Config.fromfile('configs/panoptic/ablations/r5_refiner_image_head.py')
ds = build_dataset(cfg.data.train)
render = [t for t in ds.pipeline.transforms if type(t).__name__ == 'RenderOccLabels2D'][0]
rng = np.random.default_rng(0)
counts = np.zeros(256, np.int64)
times = []
for k, i in enumerate(rng.choice(len(ds), n, replace=False)):
    data = ds[int(i)]
    seg = data['gt_seg_2d']
    img = data['img'].data.numpy()                       # [48, 3, 256, 704], BGR, not normalised
    t0 = time.time()
    render({**{key: data[key] for key in ()}, 'voxel_semantics': [np.asarray(data['voxel_semantics'][0])],
            'mask_camera': [np.asarray(data['mask_camera'][0])], 'lidar2img': data['img_metas'].data['lidar2img'],
            'ego2lidar': data['img_metas'].data['ego2lidar'], 'img_shape': data['img_metas'].data['img_shape']})
    times.append(time.time() - t0)
    counts += np.bincount(seg.ravel(), minlength=256)
    print(f'sample {i}: seg {seg.shape} {seg.dtype}, labelled {100 * (seg != 255).mean():.1f}%', flush=True)
    if k < 2:
        palette = (rng.random((256, 3)) * 255).astype(np.uint8)
        palette[[4, 7, 11, 15, 16]] = [[255, 0, 0], [255, 255, 0], [128, 128, 128], [0, 0, 255], [0, 200, 0]]
        rows = []
        for v in range(6):
            rgb = img[v].transpose(1, 2, 0)[..., ::-1].astype(np.float32)
            lab = np.kron(seg[v], np.ones((4, 4), np.uint8))
            col = palette[lab].astype(np.float32)
            blend = np.where((lab != 255)[..., None], 0.45 * rgb + 0.55 * col, rgb)
            rows.append(np.concatenate([rgb, blend], 1))
        Image.fromarray(np.concatenate(rows, 0).clip(0, 255).astype(np.uint8)).save(f'{out_dir}/render_{i}.jpg')
names = ['others', 'barrier', 'bicycle', 'bus', 'car', 'constr', 'moto', 'ped', 'cone', 'trailer', 'truck', 'road',
         'flat', 'sidewalk', 'terrain', 'manmade', 'veg']
lab = counts[:17].sum()
print('class share of labelled cells: ' + ', '.join(f'{nm} {100 * c / lab:.2f}%' for nm, c in zip(names, counts)))
print(f'render time per sample: {np.mean(times):.3f} s (max {np.max(times):.3f})')

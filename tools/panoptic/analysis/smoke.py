"""Smoke test of a panoptic config on real samples: weights that load, trainable parameters, five training steps
(time, peak memory, losses, gradients) and one test step. Run from the repo root: python smoke.py <config>"""
import importlib
import sys
import time
from collections import Counter

import torch
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint

sys.path.insert(0, '.')
from mmdet3d.datasets import build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402

importlib.import_module('models')
importlib.import_module('loaders')
cfg = Config.fromfile(sys.argv[1])
cfg.data.train.load_interval = 1000
model = build_model(cfg.model)
model.init_weights()
ckpt = torch.load(cfg.load_from, map_location='cpu')['state_dict']
missing = [k for k in model.state_dict() if k not in ckpt]
print('missing from the init weights:', Counter('.'.join(k.split('.')[:2]) for k in missing))
load_checkpoint(model, cfg.load_from, map_location='cpu', strict=False, logger=None)
model.cuda().train()
trainable = Counter()
for n, p in model.named_parameters():
    if p.requires_grad:
        trainable['.'.join(n.split('.')[:2])] += p.numel()
print('trainable parameters (M):', {k: round(v / 1e6, 2) for k, v in trainable.items()}, flush=True)
ds = build_dataset(cfg.data.train)
for step in range(5):
    data = scatter(collate([ds[step]], samples_per_gpu=1), [0])[0]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    losses = model(return_loss=True, **data)
    total = sum(v for k, v in losses.items() if 'loss' in k)
    total.backward()
    torch.cuda.synchronize()
    grads = Counter()
    for n, p in model.named_parameters():
        if p.grad is not None:
            grads['.'.join(n.split('.')[:2])] += float(p.grad.abs().sum())
    model.zero_grad()
    print(f'step {step}: {time.time() - t0:.2f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, {len(losses)} losses, '
          f'total {float(total):.2f}; last layer ' + ' '.join(f'{k}={float(v):.3f}' for k, v in losses.items() if '.' not in k)
          + '; |grad| ' + ', '.join(f'{k} {v:.2g}' for k, v in grads.items()), flush=True)
model.eval()
val = build_dataset(cfg.data.val)
data = scatter(collate([val[0]], samples_per_gpu=1), [0])[0]
with torch.no_grad():
    out = model(return_loss=False, rescale=True, **data)
frames = out[0] if isinstance(out[0], (list, tuple)) else [out[0]]
for t, f in enumerate(frames):
    ids = f.get('inst_pred')
    print(f'test frame {t}: {len(f["occ_loc"])} voxels, IDs {len(set(ids.tolist())) - 1 if ids is not None else None}, '
          f'added {int((f["sem_pred_trunk"] == 17).sum()) if "sem_pred_trunk" in f else "?"}, scores {len(f.get("inst_scores", {}))}')

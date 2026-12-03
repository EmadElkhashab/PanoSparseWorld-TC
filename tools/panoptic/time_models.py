#!/usr/bin/env python3
"""Inference time and memory of SparseWorld-TC alone and of our models (18 Nov, the supervisor's note 4).

Every model here runs the same trunk (image backbone and neck, the anchor decoder, the trunk's own decoding of its
points into occupancy) and adds its own parts after it (instance head, voxel refiner, object tokens, canvas stage,
their decoding). So each model is timed end to end per sample, and inside the same run the trunk's three parts are
timed by wrapping them (CUDA synchronised before and after): SparseWorld-TC alone is their sum, and what a model adds
is its total minus that sum.

Samples run in scene order from the start of a scene (the trunk keeps a cache of the scene's earlier frames), batch 1,
after --warmup samples that are not counted. Each sample is loaded, collated and moved to the GPU just before its
clock starts, so loading is not counted (and the host holds one sample at a time: the 18 Nov 18:00 run, which held all
70 at once, was killed by the kernel when the host ran out of memory). After each model its wrappers are taken off and
it is freed, so the next model's peak memory holds nothing of it (the run prints what was left on the GPU before each
model). The GPU must be free of other jobs: with --gpu-index (the physical index) every sample is followed by a look
at the GPU's processes, and any other process seen is reported beside the model's times.

  python tools/panoptic/time_models.py NAME=CONFIG:CHECKPOINT [...] [--samples 60] [--warmup 10] [--infos PKL]
      [--gpu-index N] [--out JSON] [--every-call]
Since 22 Nov the token decoder runs once per sample at test time (ObjectTokenHead._decode keeps its output); 'token
decoder' times its runs. --every-call times the decoding as before (the decoder run for the canvas and again for
predict), to compare the two in one window.
"""
import argparse
import gc
import importlib
import json
import os
import subprocess
import sys
import time

import numpy as np

TRUNK_PARTS = ('images', 'anchor decoder', 'trunk decoding')


class Clock:
    """Wraps methods so that each call's time, synchronised before and after, adds to a named total. unwrap() puts the
    methods back: a wrapper refers to its object's bound method, so left in place it keeps the object alive after
    `del` (a reference cycle), and a model's GPU memory with it."""

    def __init__(self, sync=None, timer=time.perf_counter):
        if sync is None:
            import torch
            sync = torch.cuda.synchronize
        self.sync, self.timer = sync, timer
        self.total = {}
        self.wrapped = []

    def wrap(self, obj, method, name):
        fn = getattr(obj, method)
        own = vars(obj).get(method)            # an attribute of the object itself (else the class's method)

        def timed(*args, **kwargs):
            self.sync()
            t = self.timer()
            out = fn(*args, **kwargs)
            self.sync()
            self.total[name] = self.total.get(name, 0.0) + self.timer() - t
            return out

        setattr(obj, method, timed)
        self.wrapped.append((obj, method, own))

    def unwrap(self):
        for obj, method, own in reversed(self.wrapped):
            if own is None:
                delattr(obj, method)
            else:
                setattr(obj, method, own)
        self.wrapped.clear()


def summarise(totals, parts):
    """Per-sample end-to-end times (s) and per-sample part times ({name: s}; a part a sample did not run counts 0) ->
    means in ms, with 'total', 'total_std', 'trunk' (the sum of TRUNK_PARTS) and 'added' (total - trunk)."""
    keys = sorted(set().union(*parts) | set(TRUNK_PARTS))
    ms = {k: 1000 * float(np.mean([p.get(k, 0.0) for p in parts])) for k in keys}
    ms['total'] = 1000 * float(np.mean(totals))
    ms['total_std'] = 1000 * float(np.std(totals))
    ms['trunk'] = sum(ms[k] for k in TRUNK_PARTS)
    ms['added'] = ms['total'] - ms['trunk']
    return ms


def parse_pids(text):
    """nvidia-smi --query-compute-apps=pid --format=csv,noheader -> the set of PIDs."""
    return {int(t) for t in text.split() if t.isdigit()}


def gpu_pids(index):
    """The compute processes on physical GPU `index`, or None if nvidia-smi cannot be read."""
    try:
        out = subprocess.run(['nvidia-smi', '-i', str(index), '--query-compute-apps=pid', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=60, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_pids(out)


def decode_every_call(head):
    """The token decoding as before 22 Nov: the decoder (_decoder) runs on every call of _decode, for the canvas's boxes
    and again for predict, no output kept (outs['obj_decoded'], the training's, still honoured). For timing the change
    in the same window; undone by vars(head).pop('_decode')."""
    def every_call(outs):
        return outs['obj_decoded'] if 'obj_decoded' in outs else head._decoder(outs)
    head._decode = every_call


def params(module):
    return sum(p.numel() for p in module.parameters()) if module is not None else 0


def time_model(cfg, checkpoint, ds, count, warmup, gpu_index=None, every_call=False):
    import torch
    from mmcv.parallel import collate, scatter
    from mmcv.runner import load_checkpoint
    from mmdet3d.models import build_model

    left = torch.cuda.memory_allocated() / 2 ** 30               # left on the GPU by earlier models: about 0
    model = build_model(cfg.model)
    load_checkpoint(model, checkpoint, map_location='cpu', strict=True)
    model.cuda().eval()
    old = model.instances() if hasattr(model, 'instances') else None
    if every_call and hasattr(old, '_decoder'):
        decode_every_call(old)
    clock = Clock()
    clock.wrap(model, 'extract_feat', 'images')
    clock.wrap(model.pts_bbox_head, 'forward', 'anchor decoder')
    clock.wrap(model.pts_bbox_head, 'get_occ', 'trunk decoding')
    # the added parts, where the model has them (they may nest: the head's predict can call its token decoder)
    if getattr(model, 'voxel_refiner', None) is not None:
        clock.wrap(model.voxel_refiner, 'features', 'refiner')
    if getattr(model, 'canvas_stage', None) is not None:
        clock.wrap(model.canvas_stage, 'refined', 'canvas stage')
    head = model.instances() if hasattr(model, 'instances') else None
    if head is not None:
        if hasattr(head, '_decoder'):  # the decoder's runs (22 Nov: once per sample, _decode keeps its output)
            clock.wrap(head, '_decoder', 'token decoder')
        elif hasattr(head, '_decode'):
            clock.wrap(head, '_decode', 'token decoder')
        clock.wrap(head, 'predict', 'instance head predict')
    trunk = params(model.img_backbone) + params(model.img_neck) + params(model.pts_bbox_head)
    added = params(model) - trunk
    totals, parts, others, unread = [], [], set(), 0
    torch.cuda.reset_peak_memory_stats()
    for n in range(count):
        data = scatter(collate([ds[n]], samples_per_gpu=1), [0])[0]
        clock.total.clear()
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        torch.cuda.synchronize()
        if n >= warmup:
            totals.append(time.perf_counter() - t)
            parts.append(dict(clock.total))
        del data
        if gpu_index is not None:
            seen = gpu_pids(gpu_index)
            if seen is None:
                unread += 1
            else:
                others |= seen - {os.getpid()}
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    clock.unwrap()
    if old is not None:
        vars(old).pop('_decode', None)
    del model, head, clock, old
    gc.collect()
    torch.cuda.empty_cache()
    return dict(ms=summarise(totals, parts), peak_gb=peak, left_before_gb=left, params_trunk=trunk,
                params_added=added, samples=len(totals), other_gpu_pids=sorted(others), gpu_unread=unread)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('models', nargs='+', help='NAME=CONFIG:CHECKPOINT')
    ap.add_argument('--samples', type=int, default=60)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--infos', default='data/panobench/splits/infos_val_dev.pkl')
    ap.add_argument('--gpu-index', type=int, default=None,
                    help='the physical GPU (as nvidia-smi numbers it), to look for other processes on it')
    ap.add_argument('--out', default=None, help='also write the results as JSON')
    ap.add_argument('--every-call', action='store_true',
                    help='the token decoder as before 22 Nov: run on every call, for the canvas and again for predict')
    args = ap.parse_args(argv)
    import torch
    from mmcv import Config
    sys.path.insert(0, '.')
    sys.path.insert(0, 'tools/panoptic')
    from mmdet3d.datasets import build_dataset
    importlib.import_module('models')
    importlib.import_module('loaders')
    runs = [(m.split('=', 1)[0], *m.split('=', 1)[1].rsplit(':', 1)) for m in args.models]
    cfg0 = Config.fromfile(runs[0][1])
    cfg0.data.val.ann_file = args.infos
    ds = build_dataset(cfg0.data.val)
    first_scene = ds.data_infos[0]['scene_name']        # sample 0 of a split starts its first scene
    count = args.warmup + args.samples
    results = {}
    print(f'{args.samples} samples after {args.warmup} warm-up, from the start of scene {first_scene}; '
          f'GPU {torch.cuda.get_device_name(0)} (physical index {args.gpu_index})', flush=True)
    for name, config, checkpoint in runs:
        cfg = Config.fromfile(config)
        cfg.data.val.ann_file = args.infos
        assert json.dumps(cfg.data.val.pipeline, sort_keys=True, default=str) == \
            json.dumps(cfg0.data.val.pipeline, sort_keys=True, default=str), f'{name}: another input pipeline'
        r = time_model(cfg, checkpoint, ds, count, args.warmup, args.gpu_index, args.every_call)
        results[name] = r
        ms = r['ms']
        print(f'{name}: total {ms["total"]:.0f} ms (sd {ms["total_std"]:.0f}) | trunk {ms["trunk"]:.0f} ms '
              f'(images {ms["images"]:.0f}, anchor decoder {ms["anchor decoder"]:.0f}, trunk decoding '
              f'{ms["trunk decoding"]:.0f}) | added {ms["added"]:.0f} ms | peak {r["peak_gb"]:.2f} GB (left before '
              f'{r["left_before_gb"]:.2f}) | parameters trunk {r["params_trunk"] / 1e6:.1f} M, added '
              f'{r["params_added"] / 1e6:.2f} M', flush=True)
        extra = [k for k in ms if k not in TRUNK_PARTS + ('total', 'total_std', 'trunk', 'added')]
        if extra:
            print('    added parts (ms, may nest): ' + ', '.join(f'{k} {ms[k]:.0f}' for k in extra), flush=True)
        if args.gpu_index is not None:
            alone = not r['other_gpu_pids'] and not r['gpu_unread']
            print(f'    GPU to itself: {"yes" if alone else "NO"} (other processes seen {r["other_gpu_pids"]}, '
                  f'unreadable looks {r["gpu_unread"]})', flush=True)
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=1)


if __name__ == '__main__':
    main()

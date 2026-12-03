#!/usr/bin/env python3
"""22 Nov: at test time the token decoder now runs once per sample (ObjectTokenHead._decode keeps its output in outs),
where it ran twice before (the canvas's boxes, then predict) and once more for each decoding infer_sweep.py compares.
This check runs a model over the first samples of a split in three passes, each from a freshly loaded checkpoint (the
trunk keeps the scene's earlier frames): A and C with the decoder run on every call as before, B with its output kept.
The outputs are compared leaf by leaf (voxels, classes, IDs, the saved boxes, the scores): A against C shows what the
model itself varies between two runs on the GPU, A against B what keeping the decoding changes; for each leaf the
largest difference over the samples (floats) or the share of entries that differ (integers). In pass B the decoder
also runs twice more on each sample's inputs: the kept output against those runs shows whether the decoder gives the
same tensors on the same inputs.
  python tools/panoptic/analysis/decode_once_check.py CONFIG CHECKPOINT [--samples 40] [--infos PKL] [--settings JSON]
--settings: a JSON dict merged into the head's test_cfg first (e.g. '{"ring": false}' for design 8's ring off).
"""
import argparse
import gc
import importlib
import json
import sys

import numpy as np


def leaves(x, path=''):
    """(path, value) of every array, tensor or number in nested dicts, lists and tuples."""
    if isinstance(x, dict):
        for k in sorted(x, key=str):
            yield from leaves(x[k], f'{path}.{k}' if path else str(k))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from leaves(v, f'{path}[{i}]')
    else:
        yield path, x


def compare(a, b):
    """{leaf path: (kind, size)} for the leaves of a and b that differ: ('float', largest absolute difference),
    ('int', share of entries that differ), or ('shape', None) when shapes, dtypes or the leaves themselves differ."""
    import torch
    la, lb = dict(leaves(a)), dict(leaves(b))
    out = {}
    for k in sorted(set(la) | set(lb)):
        if k not in la or k not in lb:
            out[k] = ('shape', None)
            continue
        x, y = la[k], lb[k]
        x = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
        y = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
        if x.dtype != y.dtype or x.shape != y.shape:
            out[k] = ('shape', None)
        elif np.array_equal(x, y):
            continue
        elif np.issubdtype(x.dtype, np.floating):
            out[k] = ('float', float(np.max(np.abs(x.astype(np.float64) - y))))
        else:
            out[k] = ('int', float(np.mean(x != y)))
    return out


def summary(diffs, n):
    """One line per leaf that differs in any sample: the samples where it differs, the largest difference."""
    rows = {}
    for d in diffs:
        for k, (kind, size) in d.items():
            key = (k.split('.', 1)[-1] if k[:1] == '[' else k, kind)
            c, m = rows.get(key, (0, 0.0))
            rows[key] = (c + 1, max(m, size or 0.0))
    if not rows:
        return f'all {n} samples the same'
    return f'{sum(not d for d in diffs)} of {n} samples the same' + ''.join(
        f'\n    {k}: differs in {c} samples, largest {"difference" if kind == "float" else "share"} {m:.3g} ({kind})'
        for (k, kind), (c, m) in sorted(rows.items()))


def run_pass(cfg, checkpoint, ds, count, keep, settings, again=False):
    """Per sample the model's results and the decoder's runs; with again, also whether a second decoder run on the
    sample's inputs gives the kept tensors."""
    import torch
    from mmcv.parallel import collate, scatter
    from mmcv.runner import load_checkpoint
    from mmdet3d.models import build_model
    model = build_model(cfg.model)
    load_checkpoint(model, checkpoint, map_location='cpu', strict=True)
    model.cuda().eval()
    head = model.instances()
    head.test_cfg.update(settings)
    runs, seen = [0], []
    decoder, decode, predict = head._decoder, head._decode, head.predict

    def counted(outs):
        runs[0] += 1
        return decoder(outs)

    def every_call(outs):  # the decoding before 22 Nov: no output kept between calls
        return outs['obj_decoded'] if 'obj_decoded' in outs else head._decoder(outs)

    def stash(outs, *a, **kw):
        seen.append(outs)
        return predict(outs, *a, **kw)

    head._decoder, head.predict = counted, stash
    if not keep:
        head._decode = every_call
    out, decodes, repeat = [], [], []
    for n in range(count):
        data = scatter(collate([ds[n]], samples_per_gpu=1), [0])[0]
        runs[0], seen[:] = 0, []
        with torch.no_grad():
            res = model(return_loss=False, rescale=True, **data)
        decodes.append(runs[0])
        out.append(res)
        if again:
            outs = seen[-1]
            kept = list(outs.get('obj_decoded_test', {}).values())
            assert len(kept) == 1, f'sample {n}: {len(kept)} decodings kept'
            with torch.no_grad():
                first, second = decoder(outs), decoder(outs)
            repeat.append((compare(kept[0], first), compare(first, second)))
        del data
    for k in ('_decoder', 'predict', '_decode'):
        vars(head).pop(k, None)
    del model, head, decoder, decode, predict, seen
    gc.collect()
    torch.cuda.empty_cache()
    return out, decodes, repeat


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('checkpoint')
    ap.add_argument('--samples', type=int, default=40)
    ap.add_argument('--infos', default='data/panobench/splits/infos_val_dev.pkl')
    ap.add_argument('--settings', default='{}')
    args = ap.parse_args(argv)
    from mmcv import Config
    sys.path.insert(0, '.')
    from mmdet3d.datasets import build_dataset
    importlib.import_module('models')
    importlib.import_module('loaders')
    cfg = Config.fromfile(args.config)
    cfg.data.val.ann_file = args.infos
    ds = build_dataset(cfg.data.val)
    settings = json.loads(args.settings)
    print(f'{args.config}: {args.samples} samples from the start of scene {ds.data_infos[0]["scene_name"]}, '
          f'settings {settings}', flush=True)
    a, da, _ = run_pass(cfg, args.checkpoint, ds, args.samples, False, settings)
    b, db, rb = run_pass(cfg, args.checkpoint, ds, args.samples, True, settings, again=True)
    c, dc, _ = run_pass(cfg, args.checkpoint, ds, args.samples, False, settings)
    ac = [compare(x, y) for x, y in zip(a, c)]
    ab = [compare(x, y) for x, y in zip(a, b)]
    n = len(ab)
    print(f'decoder runs per sample: as before {sorted(set(da))} (and {sorted(set(dc))}), kept {sorted(set(db))}')
    print('A against C (the model, run twice as before): ' + summary(ac, n))
    print('A against B (keeping the decoding): ' + summary(ab, n))
    print('pass B, the kept decoding against a new decoder run on the same inputs: ' + summary([r[0] for r in rb], n))
    print('pass B, two new decoder runs on the same inputs: ' + summary([r[1] for r in rb], n))
    ok = set(db) == {1} and all(not d for d in ab)
    print('the same outputs: ' + ('yes' if ok else 'no'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())

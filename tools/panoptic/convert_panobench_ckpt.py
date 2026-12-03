"""PanoBench's SparseWorld-TC weights (sparseworldtc_nuscenes_vs_0.4.pth, trained on PanoBench-nuScenes' labels and grid)
as our trunk (3 Nov).

Their reimplementation names the occupancy head occ_head (ours pts_bbox_head), and each decoder layer's LayerNorm after
the temporal attention norm_tempo (ours ln); every other tensor matches ours in name and shape. Their image
normalisation (_img_mean, _img_std) must equal configs/sw-tc.py's img_norm_cfg and is dropped. With --into, the trunk
replaces the trunk (img_backbone, img_neck, pts_bbox_head) of one of our panoptic checkpoints, whose other parts stay,
except that their range buffers take PanoBench's grid.
Usage:
  python tools/panoptic/convert_panobench_ckpt.py data/panobench/dl_ckpt/sparseworldtc_nuscenes_vs_0.4.pth \
      work_dirs/panobench/sw-tc-pb.pth [--into work_dirs/s2-mln/epoch_12.pth]
"""
import os
import os.path as osp
import re
import sys

import numpy as np
import torch

TRUNK = ('img_backbone', 'img_neck', 'pts_bbox_head')
RANGE_BUFFERS = {'pc_range': slice(0, 6), 'lo': slice(0, 3), 'hi': slice(3, 6)}  # buffer name -> part of the range


def main(argv):
    into = None
    if '--into' in argv:
        j = argv.index('--into')
        into, argv = argv[j + 1], argv[:j] + argv[j + 2:]
    src, dst = argv[:2]
    sd = torch.load(src, map_location='cpu', weights_only=True)['state_dict']
    mean, std = sd.pop('_img_mean').flatten().tolist(), sd.pop('_img_std').flatten().tolist()
    assert np.allclose(mean, [123.675, 116.28, 103.53]) and np.allclose(std, [58.395, 57.12, 57.375]), (mean, std)
    trunk = {re.sub(r'\.norm_tempo\.', '.ln.', re.sub(r'^occ_head\.', 'pts_bbox_head.', k)): v for k, v in sd.items()}
    assert {k.split('.')[0] for k in trunk} == set(TRUNK), {k.split('.')[0] for k in trunk}
    state = trunk
    if into:
        state = torch.load(into, map_location='cpu')['state_dict']   # our own checkpoint
        old = {k for k in state if k.split('.')[0] in TRUNK}
        assert old == set(trunk), (sorted(old - set(trunk))[:5], sorted(set(trunk) - old)[:5])
        state = dict({k: v for k, v in state.items() if k not in old}, **trunk)
        # The heads' range buffers (TubeQueryHead.pc_range, ObjectTokenHead.lo / hi) are saved in the checkpoint and
        # loaded over the config's, so they take the trunk's grid here. On ours, the tube head placed PanoBench's labels
        # 1 m too high in its targets.
        pb_range = trunk['pts_bbox_head.pc_range']
        for k in [k for k in state if k.split('.')[0] not in TRUNK and k.split('.')[-1] in RANGE_BUFFERS]:
            new = pb_range[RANGE_BUFFERS[k.split('.')[-1]]].to(state[k].dtype)
            if not torch.equal(state[k], new):
                print(f'{k}: {state[k].tolist()} -> {new.tolist()}')
                state[k] = new
    os.makedirs(osp.dirname(dst) or '.', exist_ok=True)
    torch.save(dict(state_dict=state, meta=dict(source=src, into=into)), dst)
    print(f'{len(trunk)} trunk tensors from {src}' + (f' into {into}' if into else '') + f' -> {dst} ({len(state)})')


if __name__ == '__main__':
    main(sys.argv[1:])

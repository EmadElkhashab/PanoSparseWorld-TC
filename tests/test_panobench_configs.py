"""Every PanoBench config (configs/panobench/) runs on PanoBench's grid, z from -2.0 to 4.4 m (3 Nov). mmcv resolves a
base config's point_cloud_range when it parses it, so a child config must set each module's pc_range again; a module
left on Occ3D's range (z from -1.0 to 5.4 m) would place its voxels 1 m too high without any error.
Run from the repo root: pytest -q tests/test_panobench_configs.py"""
import glob
import importlib
import os

import numpy as np
import pytest
import torch
from mmcv import Config
from mmdet3d.models import build_model

importlib.import_module('models')
importlib.import_module('loaders')

PB_RANGE = (-40.0, -40.0, -2.0, 40.0, 40.0, 4.4)


@pytest.mark.parametrize('path', sorted(glob.glob('configs/panobench/*.py')))
def test_config_uses_panobench_grid_and_labels(path):
    cfg = Config.fromfile(path)
    model = build_model(cfg.model)
    ranges = {name: tuple(float(v) for v in m.pc_range) for name, m in model.named_modules() if hasattr(m, 'pc_range')}
    wrong = {name: r for name, r in ranges.items() if not np.allclose(r, PB_RANGE)}  # buffers hold float32
    assert ranges and not wrong, wrong
    for split in ('train', 'val', 'test'):
        steps = cfg.data[split].pipeline
        assert [s for s in steps if s['type'] == 'LoadOccFromFile' and s.get('label_format') == 'panobench'], split
        for s in steps:
            if 'point_cloud_range' in s:
                assert tuple(s['point_cloud_range']) == PB_RANGE, (split, s['type'])


@pytest.mark.parametrize('path', sorted(glob.glob('configs/panobench/*.py')))
def test_start_checkpoint_keeps_panobench_grid(path):
    """A checkpoint's range buffers (TubeQueryHead.pc_range, ObjectTokenHead.lo / hi, the trunk's) load over the
    config's: a head trained on Occ3D brings back its range unless tools/panoptic/convert_panobench_ckpt.py reset it."""
    cfg = Config.fromfile(path)
    if not cfg.get('load_from') or not os.path.exists(cfg.load_from):
        pytest.skip(f'{cfg.get("load_from")} does not exist yet')
    model = build_model(cfg.model)
    names = ('pc_range', 'lo', 'hi', 'scene_size', 'voxel_size', 'voxel_num')
    ours = {k: v for k, v in model.state_dict().items() if k.split('.')[-1] in names}
    theirs = torch.load(cfg.load_from, map_location='cpu', weights_only=True)['state_dict']
    wrong = {k: theirs[k].tolist() for k, v in ours.items()
             if k in theirs and not torch.allclose(theirs[k].float(), v.float())}
    assert ours and not wrong, wrong


@pytest.mark.parametrize('path', sorted(glob.glob('configs/panobench/*.py')))
def test_a_moving_heads_frame_time_is_the_configs(path):
    """Moving tokens (design 7) turn a velocity into a step with frame_dt: it must be the time between the config's
    forecast frames (keyframes are 0.5 s apart), which must be evenly spaced. A canvas with motion channels needs a
    head whose tokens move."""
    cfg = Config.fromfile(path)
    head = cfg.model.get('instance_head') or {}
    stage = cfg.model.get('canvas_stage') or {}
    if not head.get('motion'):
        assert not stage.get('motion'), 'motion channels without moving tokens'
        pytest.skip('no moving tokens')
    gaps = np.diff(cfg.future_frames)
    assert len(set(gaps.tolist())) == 1 and head.get('frame_dt', 1.0) == 0.5 * gaps[0]
    assert head.get('num_future', 3) == len(cfg.future_frames) - 1

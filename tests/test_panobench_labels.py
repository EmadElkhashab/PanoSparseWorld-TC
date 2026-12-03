"""The two readers of PanoBench's label files, the loader's (loaders/pipelines/loading.py: load_panobench_labels, what
the models train on) and the evaluation's (tools/panoptic/eval_panoptic.py: load_panobench, what they are scored on),
must decode a file alike. Run from the repo root: pytest -q tests/test_panobench_labels.py"""
import sys

import numpy as np

from loaders.pipelines.loading import load_panobench_labels

sys.path.insert(0, 'tools/panoptic')
from eval_panoptic import load_panobench  # noqa: E402


def test_training_and_evaluation_read_a_label_file_alike(tmp_path):
    rng = np.random.default_rng(0)
    shape = (6, 5, 4)
    cells = rng.permutation(np.prod(shape))[:40]
    xyz = np.stack(np.unravel_index(cells, shape), 1)
    sem = rng.integers(0, 17, len(cells))                        # 0: PanoBench's free, 1-10 things, 11-16 stuff
    inst = np.where((sem >= 1) & (sem <= 10), rng.integers(0, 30, len(cells)), 0)
    occ = np.concatenate([xyz, (1000 * sem + inst)[:, None]], 1).astype(np.uint16)
    valid = rng.random(shape) < 0.7
    np.savez_compressed(tmp_path / 'f.npz', occupancy=occ, valid_mask=np.packbits(valid.reshape(-1)),
                        volume_size=np.array(shape, np.int32), voxel_size=np.float32(0.4),
                        voxel_origin=np.array([-40, -40, -2], np.float32))
    train, scored = load_panobench_labels(str(tmp_path / 'f.npz')), load_panobench(str(tmp_path / 'f.npz'))
    for a, b in zip(train, scored):
        assert a.shape == shape and np.array_equal(a, b)
    semantics, instances, mask = train
    at = tuple(xyz.T)
    assert np.array_equal(semantics[at], np.where(sem == 0, 17, sem))        # free is 17 in our convention
    assert np.array_equal(instances[at], np.where(inst > 0, 1000 * sem + inst, 0))   # an object's ID is its whole code
    assert (semantics == 17).sum() == semantics.size - (sem > 0).sum() and np.array_equal(mask, valid)

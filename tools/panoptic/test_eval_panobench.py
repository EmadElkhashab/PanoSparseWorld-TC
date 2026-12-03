"""Tests for eval_panobench.py (PanoBench's forecasting metric) and eval_panoptic.py's PanoBench label decoder. Run from
the repo root: pytest -q tools/panoptic/test_eval_panobench.py"""
import sys

import numpy as np

sys.path.insert(0, 'tools/panoptic')
from eval_panobench import confusion, summarize  # noqa: E402
from eval_panoptic import load_panobench  # noqa: E402

FREE = 17


def test_ious_match_hand_computed_values():
    gt = np.full((4, 1, 1), FREE)
    gt[:2] = 4                                               # two car voxels
    pred = np.array([4, 7, 7, FREE]).reshape(4, 1, 1)        # one car hit, one car as pedestrian, a false pedestrian
    iou, geo, miou = summarize(confusion(pred, gt, np.ones_like(gt, bool)))
    assert iou[4] == 0.5                                      # car: 1 / (2 + 1 - 1)
    assert np.isnan(iou[7]) and np.isnan(iou[1])              # classes absent from the ground truth are not scored,
    assert miou == 0.5 and abs(geo - 2 / 3) < 1e-12           # even when predicted; occupied: 2 of 3 in the union


def test_others_and_free_count_as_free_and_the_mask_is_respected():
    gt = np.array([4, 4, FREE]).reshape(3, 1, 1)
    pred = np.array([0, 4, 4]).reshape(3, 1, 1)               # 'others' on a car, a car on free
    valid = np.array([True, True, False]).reshape(3, 1, 1)
    hist = confusion(pred, gt, valid)
    assert hist[4, 0] == 1 and hist[4, 4] == 1 and hist.sum() == 2


def test_label_file_decodes_to_our_convention(tmp_path):
    shape = (4, 3, 2)
    valid = np.zeros(shape, bool)
    valid[:2] = True
    # car 3, road, pedestrian 12, and pedestrian 3: PanoBench numbers instances per class, so the car and the second
    # pedestrian share 3 but are two objects
    occ = np.array([[0, 0, 0, 4003], [1, 2, 1, 11000], [3, 1, 0, 7012], [2, 0, 1, 7003]], dtype=np.uint16)
    np.savez_compressed(tmp_path / 'f.npz', occupancy=occ, valid_mask=np.packbits(valid.reshape(-1)),
                        volume_size=np.array(shape, np.int32), voxel_size=np.float32(0.4),
                        voxel_origin=np.array([-40, -40, -2], np.float32))
    sem, inst, mask = load_panobench(str(tmp_path / 'f.npz'))
    assert sem[0, 0, 0] == 4 and inst[0, 0, 0] == 4003 and sem[1, 2, 1] == 11 and inst[1, 2, 1] == 0
    assert sem[3, 1, 0] == 7 and inst[3, 1, 0] == 7012 and inst[2, 0, 1] == 7003 and (sem == FREE).sum() == sem.size - 4
    assert (mask == valid).all()

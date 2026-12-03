"""Tests for eval_boxes.py's nuScenes-style AP. Run from the repo root: pytest -q tools/panoptic/test_eval_boxes.py"""
import sys

import numpy as np

sys.path.insert(0, 'tools/panoptic')
from eval_boxes import average_precision, in_range  # noqa: E402


def test_perfect_detections_score_one_and_none_score_zero():
    gts = {0: np.array([[0.0, 0], [5, 5]]), 1: np.array([[10.0, 0]])}
    perfect = [(0, 0.9, np.array([0.1, 0])), (0, 0.8, np.array([5, 5.2])), (1, 0.7, np.array([10, 0.3]))]
    assert abs(average_precision(perfect, gts, 0.5)[0] - 1.0) < 1e-9
    far = [(0, 0.9, np.array([3.0, 3])), (1, 0.8, np.array([20.0, 0]))]
    assert average_precision(far, gts, 0.5)[0] == 0.0


def test_half_the_objects_found_first_gives_nuscenes_share():
    # recall 0.5 at precision 1, then nothing: the precision is 1 at the 40 recall levels 0.11-0.50 of the 90 above
    # 0.1, so AP = 40 * 0.9 / 90 / 0.9
    gts = {0: np.array([[0.0, 0], [5, 5]])}
    ap, matches = average_precision([(0, 0.9, np.array([0.0, 0.2]))], gts, 1.0)
    assert abs(ap - 40 / 90) < 1e-9 and matches == [(0, 0, 0, 0.2)]


def test_each_true_box_takes_one_prediction_and_ranges_cut_at_the_grid():
    gts = {0: np.array([[0.0, 0]])}
    ap, matches = average_precision([(0, 0.9, np.array([0.0, 0])), (0, 0.8, np.array([0.1, 0]))], gts, 2.0)
    assert len(matches) == 1 and matches[0][0] == 0 and 0 < ap < 1      # the duplicate is a false positive
    assert in_range(np.array([[29.0, 0], [31.0, 0], [0, 41.0], [35.0, 35.0]]), np.array([1, 1, 4, 4])).tolist() == \
        [True, False, False, True]


def test_score_gives_mate_and_the_forecast_error_in_the_current_ego_frame():
    """One car found 0.6 m off: AP 0 / 1 / 1 / 1 at 0.5 / 1 / 2 / 4 m and mATE 0.6 m. A second true car without a LiDAR
    or radar point is not counted (with it the recall would stop at one half). The forecast centres are compared with
    the same object's true centres, moved from each future ego frame into the current one: 1 m off at the first future
    frame (the ego drove 2 m), absent from the second, and under a quarter turn at the third."""
    from eval_boxes import score
    turn = np.eye(4)
    turn[:2, :2], turn[0, 3] = [[0.0, -1.0], [1.0, 0.0]], 6.0
    ahead = np.eye(4)
    ahead[0, 3] = 2.0
    boxes = dict(centres=np.array([[10.6, 0.0, 0.5]]), classes=np.array([4]), scores=np.array([0.9]),
                 future_centres=np.array([[[12.0, 0, 0.5], [14.0, 0, 0.5], [16.0, 0, 0.5]]]))
    preds = [dict(boxes=boxes, fut2cur=[np.eye(4), ahead, np.eye(4), turn])]
    gts = [dict(centres=np.array([[10.0, 0, 0.5], [20.0, 5, 0.5]]), classes=np.array([4, 4]), ids=np.array([5, 6]),
                num_pts=np.array([3, 0]))]
    futs = [[dict(ids=np.array([5]), centres=np.array([[9.0, 0, 0.5]])), dict(ids=np.array([6]), centres=np.zeros((1, 3))),
             dict(ids=np.array([6, 5]), centres=np.array([[0.0, 0, 0], [10.0, 3, 0.5]]))]]
    lines, aps, ate, fut_err = score(preds, gts, futs, [0, 2, 4, 6])
    assert len(lines) == 1 and '0.0 / 100.0 / 100.0 / 100.0' in lines[0] and np.allclose(aps, [0.75])
    assert np.allclose(ate, [0.6])
    assert np.allclose(fut_err[0], [1.0]) and fut_err[1] == []
    assert np.allclose(fut_err[2], [np.hypot(16.0 - 3.0, 0.0 - 10.0)])     # (10, 3) turned to (-3, 10), then +6 in x


def test_raw_boxes_score_the_decoders_boxes_of_a_head_with_following_layers():
    """A head with following layers saves the corrected boxes and, as raw_*, the decoder's. One car: the corrected box
    is 0.2 m off and its forecast 0.5 m off at the first future frame; the decoder's were 0.6 m and 1.5 m off.
    raw_boxes swaps them in, leaves the scores and classes, and is None for a head without the layers."""
    from eval_boxes import raw_boxes, score
    boxes = dict(centres=np.array([[10.2, 0.0, 0.5]]), raw_centres=np.array([[10.6, 0.0, 0.5]]), classes=np.array([4]),
                 scores=np.array([0.9]), yaw=np.zeros(1), raw_yaw=np.ones(1),
                 future_centres=np.array([[[12.5, 0, 0.5]]]), raw_future_centres=np.array([[[13.5, 0, 0.5]]]),
                 future_yaw=np.zeros((1, 1)), raw_future_yaw=np.ones((1, 1)))
    preds = [dict(boxes=boxes, fut2cur=[np.eye(4), np.eye(4)])]
    gts = [dict(centres=np.array([[10.0, 0, 0.5]]), classes=np.array([4]), ids=np.array([5]), num_pts=np.array([3]))]
    futs = [[dict(ids=np.array([5]), centres=np.array([[12.0, 0, 0.5]]))]]
    _, aps, ate, fut_err = score(preds, gts, futs, [0, 2])
    assert np.allclose(ate, [0.2]) and np.allclose(fut_err[0], [0.5]) and np.allclose(aps, [1.0])
    raw = raw_boxes(preds)
    _, aps, ate, fut_err = score(raw, gts, futs, [0, 2])
    assert np.allclose(ate, [0.6]) and np.allclose(fut_err[0], [1.5]) and np.allclose(aps, [0.75])
    assert raw[0]['boxes']['yaw'][0] == 1 and raw[0]['boxes']['scores'][0] == 0.9 and boxes['centres'][0, 0] == 10.2
    del boxes['raw_centres']
    assert raw_boxes(preds) is None

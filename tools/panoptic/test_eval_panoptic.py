"""Tests for eval_panoptic.py on tiny synthetic label files. Run: pytest -q test_eval_panoptic.py"""
import numpy as np
import pytest

from eval_panoptic import evaluate, frame_targets, pred_from_sparse, preds_from_file
from panoptic_metrics import FREE_CLASS

CAR, ROAD = 4, 11
SHAPE = (8, 8, 2)
STEPS = [0, 2, 4, 6]


def infos_for(*scene_lengths):
    infos = []
    for s, n in enumerate(scene_lengths):
        infos += [{"scene_name": f"scene-{s}", "token": f"s{s}-t{t}"} for t in range(n)]
    return infos


def write_scene(root, infos):
    """A road and one car (ID 1) that moves one voxel per keyframe."""
    for t, info in enumerate(infos):
        sem = np.full(SHAPE, FREE_CLASS, np.uint8)
        inst = np.zeros(SHAPE, np.uint16)
        sem[:, :, 0] = ROAD
        x = t % 6
        sem[x:x + 2, 2:4, 1], inst[x:x + 2, 2:4, 1] = CAR, 1
        d = root / info["scene_name"] / info["token"]
        d.mkdir(parents=True)
        np.savez_compressed(d / "labels.npz", semantics=sem, instances=inst,
                            mask_camera=np.ones(SHAPE, np.uint8), mask_lidar=np.ones(SHAPE, np.uint8))


def test_frame_targets_stop_at_the_scene_end():
    infos = infos_for(9, 5)
    assert frame_targets(infos, 0, STEPS) == [(0, 0), (1, 2), (2, 4), (3, 6)]
    assert frame_targets(infos, 4, STEPS) == [(0, 4), (1, 6), (2, 8)]   # 4 + 6 is in scene-1
    assert frame_targets(infos, 8, STEPS) == [(0, 8)]
    assert frame_targets(infos, 12, STEPS) == [(0, 12)]                # 14 is past the end


def test_frame_targets_need_every_frame_in_between_like_eval_miou():
    infos = infos_for(9)
    infos[1] = {"scene_name": "other", "token": "x"}   # scenes interleaved by timestamp
    assert frame_targets(infos, 0, STEPS) == [(0, 0)]


def test_gt_as_prediction_scores_one(tmp_path):
    infos = infos_for(9)
    write_scene(tmp_path, infos)
    res = evaluate(infos, str(tmp_path), STEPS)
    assert sorted(res["per_horizon"]) == [0.0, 1.0, 2.0, 3.0]
    for m in res["per_horizon"].values():
        assert m["PQ"] == pytest.approx(1.0)
    assert res["VPQ"] == pytest.approx(1.0) and res["id_switches"] == 0


def test_semantics_without_instances_scores_stuff_only(tmp_path):
    infos = infos_for(9)
    write_scene(tmp_path, infos)

    def get_pred(i, ks):
        out = []
        for k in ks:
            sem = np.load(tmp_path / infos[i + STEPS[k]]["scene_name"] / infos[i + STEPS[k]]["token"]
                          / "labels.npz")["semantics"]
            out.append((sem.astype(np.int64), np.zeros(SHAPE, np.int64), {}))
        return out

    m0 = evaluate(infos, str(tmp_path), STEPS, get_pred)["per_horizon"][0.0]
    assert m0["PQ_st"] == pytest.approx(1.0)
    assert m0["PQ_th"] == pytest.approx(0.0)


def test_parallel_scoring_matches_one_evaluator(tmp_path):
    from eval_panoptic import _accumulate
    from panoptic_metrics import PanopticForecastEvaluator

    infos = infos_for(40, 40, 40)
    for s in range(3):
        write_scene(tmp_path, infos[40 * s:40 * (s + 1)])

    def get_pred(i, ks):
        out = []
        for k in ks:
            info = infos[i + STEPS[k]]
            d = np.load(tmp_path / info["scene_name"] / info["token"] / "labels.npz")
            sem, inst = d["semantics"].astype(np.int64), d["instances"].astype(np.int64)
            if (i + k) % 3 == 0:   # a spurious car; all scores tie at 1.0
                sem[6:8, 6:8, 1], inst[6:8, 6:8, 1] = CAR, 5
            if (i + k) % 4 == 0:   # the real car under another ID: an ID switch
                inst[inst == 1] = 2
            out.append((sem, inst, {}))
        return out

    one = _accumulate(PanopticForecastEvaluator(), infos, str(tmp_path), STEPS, get_pred,
                      range(len(infos))).compute()
    par = evaluate(infos, str(tmp_path), STEPS, get_pred, workers=3)
    assert one["id_switches"] > 0 and one["per_horizon"][1.0]["AP"] < 1.0
    for h, m in one["per_horizon"].items():
        for key in ("PQ", "SQ", "RQ", "AP"):
            assert par["per_horizon"][h][key] == pytest.approx(m[key])
    assert par["VPQ"] == pytest.approx(one["VPQ"]) and par["id_switches"] == one["id_switches"]


def test_sparse_predictions_become_dense_grids(tmp_path):
    loc = np.array([[0, 0, 0], [1, 2, 1]])
    sem, inst, scores = pred_from_sparse({"occ_loc": loc, "sem_pred": np.array([ROAD, CAR]),
                                          "inst_pred": np.array([0, 7]), "inst_scores": {7: 0.9}}, SHAPE)
    assert sem[0, 0, 0] == ROAD and sem[1, 2, 1] == CAR and sem[5, 5, 1] == FREE_CLASS
    assert inst[1, 2, 1] == 7 and inst.sum() == 7 and scores == {7: 0.9}

    np.savez(tmp_path / "tok.npz", occ_loc_0=loc, sem_pred_0=np.array([ROAD, CAR]),
             score_ids=np.array([7]), score_vals=np.array([0.9]))
    (sem_f, inst_f, scores_f), = preds_from_file(str(tmp_path / "tok.npz"), [0], SHAPE)
    assert np.array_equal(sem_f, sem) and inst_f.sum() == 0 and scores_f == {7: 0.9}


def test_sample_range_reads_all_a_count_or_a_range_and_cuts_at_the_end():
    from eval_panoptic import sample_range
    assert sample_range("all", 50) == (0, 50) and sample_range("20", 50) == (0, 20) and sample_range("80", 50) == (0, 50)
    assert sample_range("10:30", 50) == (10, 30) and sample_range("40:90", 50) == (40, 50)


def test_scene_start_is_the_first_sample_of_the_scene_a_range_starts_in():
    """A range that starts mid-scene first runs that scene's earlier samples (the trunk's feature cache)."""
    from eval_panoptic import scene_start
    infos = infos_for(9, 5, 7)
    assert [scene_start(infos, i) for i in (0, 4, 8, 9, 13, 14, 20)] == [0, 0, 0, 9, 9, 14, 14]


def test_two_halves_score_the_protocol_set_once_and_warm_up_only_inside_one_scene():
    """What infer_sweep.py does with a:b ranges: together the halves score every protocol sample exactly once, and each
    half's unscored warm-up stays inside the scene its range starts in."""
    from eval_panoptic import in_protocol, sample_range, scene_start
    infos = infos_for(9, 5, 12, 7)
    protocol = [i for i in range(len(infos)) if in_protocol(infos, i, STEPS)]
    assert protocol == [0, 1, 2, 14, 15, 16, 17, 18, 19, 26]      # scenes of 9, 5 (none), 12 and 7 keyframes
    scored = []
    for num in ("0:16", "16:33"):
        lo, n = sample_range(num, len(infos))
        first = scene_start(infos, lo)
        assert {infos[i]["scene_name"] for i in range(first, lo + 1)} == {infos[lo]["scene_name"]}
        scored += [i for i in range(first, n) if i >= lo and in_protocol(infos, i, STEPS)]
    assert scored == protocol

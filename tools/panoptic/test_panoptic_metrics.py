"""Tests for panoptic_metrics.py. Run: pytest -q test_panoptic_metrics.py
 
The synthetic scene: a road plane, two cars (IDs 1, 2) and a pedestrian (ID 3);
car 1 moves one voxel per frame so the sequence is a real forecast.
"""
import numpy as np
import pytest
 
from panoptic_metrics import (
    FREE_CLASS,
    PanopticForecastEvaluator,
    _ap_101,
    extract_segments,
    format_results,
)
 
CAR, PED, TRUCK, ROAD, SIDEWALK = 4, 7, 10, 11, 13
SHAPE = (24, 24, 4)
 
 
def scene(T=3, move=True):
    sems, insts = [], []
    for t in range(T):
        sem = np.full(SHAPE, FREE_CLASS, dtype=np.int64)
        inst = np.zeros(SHAPE, dtype=np.int64)
        sem[:, :, 0] = ROAD
        dy = t if move else 0
        sem[2:6, 2 + dy:6 + dy, 1:3] = CAR
        inst[2:6, 2 + dy:6 + dy, 1:3] = 1
        sem[12:16, 12:16, 1:3] = CAR
        inst[12:16, 12:16, 1:3] = 2
        sem[20:22, 2:4, 1:3] = PED
        inst[20:22, 2:4, 1:3] = 3
        sems.append(sem)
        insts.append(inst)
    return sems, insts
 
 
def copies(arrs):
    return [a.copy() for a in arrs]
 
 
def shift_instance(sem, inst, iid, axis=0, by=1):
    sem, inst = sem.copy(), inst.copy()
    m = inst == iid
    cls = sem[m][0]
    idx = list(np.nonzero(m))
    sem[m] = FREE_CLASS
    inst[m] = 0
    idx[axis] = idx[axis] + by
    sem[tuple(idx)] = cls
    inst[tuple(idx)] = iid
    return sem, inst
 
 
def run(ps, pi, gs, gi, **kw):
    ev = PanopticForecastEvaluator()
    ev.add_sequence(ps, pi, gs, gi, **kw)
    return ev.compute()
 
 
def test_gt_against_itself_scores_one_everywhere():
    gs, gi = scene()
    r = run(copies(gs), copies(gi), gs, gi)
    assert len(r["per_horizon"]) == 3
    for m in r["per_horizon"].values():
        assert m["PQ"] == pytest.approx(1.0)
        assert m["SQ"] == pytest.approx(1.0)
        assert m["RQ"] == pytest.approx(1.0)
        assert m["AP"] == pytest.approx(1.0)
    assert r["VPQ"] == pytest.approx(1.0)
    assert r["id_switches"] == 0
 
 
def test_one_voxel_shift_lowers_sq_not_rq():
    gs, gi = scene()
    shifted = [shift_instance(s, i, 1) for s, i in zip(gs, gi)]
    ps, pi = [s for s, _ in shifted], [i for _, i in shifted]
    r = run(ps, pi, gs, gi)
    for m in r["per_horizon"].values():
        assert m["RQ"] == pytest.approx(1.0)
        assert m["SQ"] < 1.0
        # Car 1 keeps IoU 3/5 = 0.6 > 0.5; car 2 is exact -> car PQ = 1.6 / 2.
        assert m["PQ_per_class"]["car"] == pytest.approx(0.8)
 
 
def test_id_swap_lowers_vpq_but_not_pq():
    gs, gi = scene()
    pi = copies(gi)
    a, b = pi[2] == 1, pi[2] == 2
    pi[2][a], pi[2][b] = 2, 1
    r = run(copies(gs), pi, gs, gi)
    for m in r["per_horizon"].values():
        assert m["PQ"] == pytest.approx(1.0)
    assert r["id_switches"] == 2
    # Cars: 4 consistent matches, then 2 switches counted as FP + FN each.
    assert r["VPQ_per_class"]["car"] == pytest.approx(4 / 6)
    assert r["VPQ_per_class"]["pedestrian"] == pytest.approx(1.0)
    assert r["VPQ"] == pytest.approx((4 / 6 + 1.0) / 2)
 
 
def test_missed_and_spurious_instances_lower_rq():
    gs, gi = scene(T=1)
    ps, pi = gs[0].copy(), gi[0].copy()
    m = pi == 3
    ps[m], pi[m] = FREE_CLASS, 0                       # miss the pedestrian
    ps[8:10, 18:20, 1:3], pi[8:10, 18:20, 1:3] = CAR, 9  # spurious car
    m0 = run([ps], [pi], gs, gi)["per_horizon"][0]
    assert m0["RQ"] < 1.0
    assert m0["PQ_per_class"]["pedestrian"] == 0.0
    assert m0["PQ_per_class"]["car"] == pytest.approx(2 / 2.5)
 
 
def test_voxels_outside_valid_mask_are_ignored():
    gs, gi = scene(T=1)
    ps, pi = gs[0].copy(), gi[0].copy()
    ps[8:10, 18:20, 1:3], pi[8:10, 18:20, 1:3] = CAR, 9
    valid = np.ones(SHAPE, dtype=bool)
    valid[8:10, 18:20, :] = False
    r = run([ps], [pi], gs, gi, valid=[valid])
    assert r["per_horizon"][0]["PQ"] == pytest.approx(1.0)
 
 
def test_prediction_on_void_is_not_a_false_positive():
    gs, gi = scene(T=1)
    g_s, g_i = gs[0].copy(), gi[0].copy()
    g_s[8:10, 18:20, 1:3] = CAR      # thing voxels without an ID: void
    ps, pi = g_s.copy(), g_i.copy()
    pi[8:10, 18:20, 1:3] = 9
    r = run([ps], [pi], [g_s], [g_i])
    assert r["per_horizon"][0]["PQ"] == pytest.approx(1.0)
 
 
def test_ap_penalizes_only_confident_false_positives():
    gs, gi = scene(T=1)
    ps, pi = gs[0].copy(), gi[0].copy()
    ps[8:10, 18:20, 1:3], pi[8:10, 18:20, 1:3] = CAR, 9
    low = run([ps], [pi], gs, gi, pred_scores={1: 0.9, 2: 0.9, 3: 0.9, 9: 0.1})
    high = run([ps], [pi], gs, gi, pred_scores={1: 0.5, 2: 0.5, 3: 0.5, 9: 0.99})
    assert low["per_horizon"][0]["AP"] == pytest.approx(1.0)
    assert high["per_horizon"][0]["AP"] == pytest.approx(0.75)
 
 
def test_stuff_split_in_half_is_not_a_match():
    gs, gi = scene(T=1)
    ps, pi = gs[0].copy(), gi[0].copy()
    ps[:12, :, 0] = SIDEWALK          # IoU of the road segment is exactly 0.5
    m0 = run([ps], [pi], gs, gi)["per_horizon"][0]
    assert m0["PQ_per_class"]["driveable_surface"] == 0.0
    assert m0["PQ_st"] == 0.0
    assert m0["PQ_th"] == pytest.approx(1.0)
 
 
def test_wrong_class_is_fn_plus_fp_but_class_agnostic_ap_still_hits():
    gs, gi = scene(T=1)
    ps, pi = gs[0].copy(), gi[0].copy()
    ps[pi == 2] = TRUCK
    m0 = run([ps], [pi], gs, gi)["per_horizon"][0]
    assert m0["PQ_per_class"]["truck"] == 0.0
    assert m0["PQ_per_class"]["car"] == pytest.approx(1 / 1.5)
    assert m0["AP"] == pytest.approx(1.0)  # class-agnostic, like LighTROcc
 
 
def test_predicted_instance_takes_majority_class():
    sem = np.full((4, 4, 1), FREE_CLASS)
    inst = np.zeros((4, 4, 1), dtype=np.int64)
    sem[0:3, 0, 0], sem[3, 0, 0] = CAR, TRUCK
    inst[0:4, 0, 0] = 5
    segs = extract_segments(sem, inst, is_gt=False)
    thing = np.nonzero(segs.is_thing)[0]
    assert len(thing) == 1 and segs.cls[thing[0]] == CAR and segs.area[thing[0]] == 4
 
 
def test_horizon_labels_and_formatting():
    gs, gi = scene()
    r = run(copies(gs), copies(gi), gs, gi, horizons=[0.0, 0.5, 1.0])
    assert list(r["per_horizon"].keys()) == [0.0, 0.5, 1.0]
    assert "VPQ 100.0" in format_results(r)
 
 
def test_ap_helper_edge_cases():
    assert np.isnan(_ap_101(np.array([]), np.array([]), 0))
    assert _ap_101(np.array([]), np.array([]), 3) == 0.0
    assert _ap_101(np.array([0.9, 0.8]), np.array([1, 1]), 2) == pytest.approx(1.0) 
 
def test_occstq_is_one_against_itself():
    gs, gi = scene()
    r = run(copies(gs), copies(gi), gs, gi)
    for m in [r] + list(r["per_horizon"].values()):
        assert m["OccSTQ"] == m["OccAQ"] == m["OccSQ"] == pytest.approx(1.0)
    assert "OccSTQ 100.0" in format_results(r)
 
 
def test_occaq_credits_partial_overlap_that_vpq_does_not():
    gs, gi = scene()
    ps, pi = copies(gs), copies(gi)
    for s, i in zip(ps, pi):
        s[12:16, 12:16, 2], i[12:16, 12:16, 2] = FREE_CLASS, 0  # car 2 halved: IoU 0.5, not > 0.5
    r = run(ps, pi, gs, gi)
    assert r["VPQ_per_class"]["car"] == pytest.approx(0.5)
    # Car 2: TPA * IoU / |g| = 48 * 0.5 / 96 = 0.25; car 1 and the pedestrian 1 each.
    assert r["OccAQ"] == pytest.approx(2.25 / 3)
    assert r["per_horizon"][0]["OccAQ"] == pytest.approx(2.25 / 3)
 
 
def test_occaq_penalizes_an_id_switch_only_over_the_sequence():
    gs, gi = scene()
    pi = copies(gi)
    a, b = pi[2] == 1, pi[2] == 2
    pi[2][a], pi[2][b] = 2, 1
    r = run(copies(gs), pi, gs, gi)
    # Each car's track: 64 voxels with IoU 64 / 128 under its ID, 32 with IoU 32 / 160 under the other.
    assert r["OccAQ"] == pytest.approx((2 * (64 * 0.5 + 32 * 0.2) / 96 + 1) / 3)
    assert r["per_horizon"][2]["OccAQ"] == pytest.approx(1.0)
 
 
def test_occaq_ignores_void_and_class_errors_occsq_does_not():
    gs, gi = scene(T=1)
    g_s, g_i = gs[0].copy(), gi[0].copy()
    g_s[8:10, 18:20, 1:3] = CAR      # thing voxels without an ID: void
    ps, pi = g_s.copy(), g_i.copy()
    pi[8:10, 18:20, 1:3] = 9
    ps[gi[0] == 1] = TRUCK
    r = run([ps], [pi], [g_s], [g_i])
    assert r["OccAQ"] == pytest.approx(1.0)
    assert r["OccSQ"] < 1.0


def test_occsq_is_the_mean_iou_of_the_classes_and_equals_panobenchs_miou():
    """A hand-computed OccSQ: car 1 / 2, pedestrian 1 / 2, road 1 / 3, free left out. PanoBench's forecast mIoU
    (eval_panobench.py) gives the same on these arrays; the two differ only for a class predicted but absent from the
    ground truth, which OccSQ scores 0 and PanoBench leaves out."""
    from eval_panobench import confusion, summarize
    shape = (6, 1, 1)
    gs = np.array([CAR, CAR, PED, ROAD, ROAD, FREE_CLASS]).reshape(shape)
    gi = np.array([1, 1, 2, 0, 0, 0]).reshape(shape)
    ps = np.array([CAR, PED, PED, ROAD, FREE_CLASS, ROAD]).reshape(shape)
    pi = np.array([1, 2, 2, 0, 0, 0]).reshape(shape)
    r = run([ps], [pi], [gs], [gi])
    assert r["OccSQ"] == pytest.approx(4 / 9)
    assert summarize(confusion(ps, gs, np.ones(shape, bool)))[2] == pytest.approx(4 / 9)
    ps2 = ps.copy()
    ps2[4, 0, 0] = TRUCK                                  # a class the ground truth does not hold
    assert run([ps2], [pi], [gs], [gi])["OccSQ"] == pytest.approx((4 / 9 * 3 + 0) / 4)
    assert summarize(confusion(ps2, gs, np.ones(shape, bool)))[2] == pytest.approx(4 / 9)

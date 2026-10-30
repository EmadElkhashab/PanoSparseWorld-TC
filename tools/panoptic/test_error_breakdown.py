"""Tests of error_breakdown.frame_counts: one tiny frame per group. Run: pytest -q tools/panoptic/test_error_breakdown.py"""
import numpy as np

from error_breakdown import frame_counts

FREE, CAR, TRUCK, N = 17, 4, 10, 20


def frame(gt_vox, pred):
    """True car (ID 1) on voxels gt_vox of a 20-voxel line; pred = {voxel: (class, ID)}."""
    sem_g, inst_g = np.full(N, FREE), np.zeros(N, np.int64)
    sem_g[gt_vox], inst_g[gt_vox] = CAR, 1
    sem_p, inst_p = np.full(N, FREE), np.zeros(N, np.int64)
    for v, (c, i) in pred.items():
        sem_p[v], inst_p[v] = c, i
    shape = (N, 1, 1)
    return frame_counts(sem_p.reshape(shape), inst_p.reshape(shape), sem_g.reshape(shape), inst_g.reshape(shape),
                        np.ones(shape, bool))


def groups(counts):
    return {kind: n for (_, kind), n in counts.items()}


A = [0, 1, 2, 3]


def test_found_and_forecast():
    assert groups(frame(A, {v: (CAR, 7) for v in A})) == {'found': 1}
    assert groups(frame(A, {v: (CAR, 7) for v in A[:2]})) == {'forecast': 1, 'on': 1}  # half the object: no head finds it


def test_the_head_misses():
    assert groups(frame(A, {v: (CAR, 0) for v in A})) == {'unclaimed': 1}
    assert groups(frame(A, {0: (CAR, 7), 1: (CAR, 7), 2: (CAR, 8), 3: (CAR, 8)})) == {'split': 1, 'on': 2}
    assert groups(frame(A, {**{v: (CAR, 7) for v in A}, **{v: (CAR, 7) for v in range(10, 16)}})) \
        == {'bloated': 1, 'off': 1}                              # the ID spreads into free space
    assert groups(frame(A, {0: (CAR, 7), 1: (CAR, 7), 2: (CAR, 7), 3: (CAR, 0), 10: (CAR, 7), 11: (CAR, 7)})) \
        == {'partial': 1, 'on': 1}


def test_merged_with_a_neighbour():
    sem_g, inst_g = np.full(N, FREE), np.zeros(N, np.int64)
    sem_g[:4], inst_g[:4] = CAR, 1
    sem_g[4:12], inst_g[4:12] = CAR, 2                           # a bigger car next to it
    sem_p, inst_p = np.full(N, FREE), np.zeros(N, np.int64)
    sem_p[:12], inst_p[:4], inst_p[4:12] = CAR, 7, 7             # one ID over both
    shape = (N, 1, 1)
    counts = frame_counts(sem_p.reshape(shape), inst_p.reshape(shape), sem_g.reshape(shape), inst_g.reshape(shape),
                          np.ones(shape, bool))
    assert groups(counts) == {'merged': 1, 'found': 1}           # the big car still matches (IoU 8/12)


def test_class_and_off_object():
    big = list(range(6))  # the forecast says car on 4 voxels of it, so the perfect head finds it
    pred = {**{v: (CAR, 7) for v in big[:4]}, **{v: (TRUCK, 7) for v in big[4:] + [10, 11, 12]}}
    assert groups(frame(big, pred)) == {'class': 1, 'on': 1}
    assert groups(frame(A, {**{v: (CAR, 7) for v in A}, 15: (CAR, 9)})) == {'found': 1, 'off': 1}

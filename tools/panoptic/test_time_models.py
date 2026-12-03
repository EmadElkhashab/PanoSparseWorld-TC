"""Tests of the timing tool's bookkeeping (tools/panoptic/time_models.py), on toys with a hand-run clock; the GPU parts
(the model, CUDA synchronisation) are not exercised here. Expected values are computed by hand."""
import gc
import os
import sys
import weakref

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from time_models import Clock, decode_every_call, parse_pids, summarise  # noqa: E402


class FakeTime:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Toy:
    """outer() spends 2 s itself and calls inner(), which spends 3 s; the time is advanced by hand."""

    def __init__(self, clock_time):
        self.t = clock_time
        self.calls = []

    def outer(self, x):
        self.t.now += 2.0
        self.calls.append('outer')
        return self.inner(x) + 1

    def inner(self, x):
        self.t.now += 3.0
        self.calls.append('inner')
        return 10 * x


def test_clock_adds_nested_calls_and_counts_synchronisation():
    ft = FakeTime()
    syncs = []
    toy = Toy(ft)
    c = Clock(sync=lambda: syncs.append(ft.now), timer=ft)
    c.wrap(toy, 'outer', 'A')
    c.wrap(toy, 'inner', 'B')
    assert toy.outer(4) == 41                        # the wrapped methods return what the methods return
    assert c.total == {'A': 5.0, 'B': 3.0}           # outer holds inner's 3 s and its own 2 s
    assert syncs == [0.0, 2.0, 5.0, 5.0]             # before and after each call, at the hand-run times
    toy.inner(1)
    assert c.total == {'A': 5.0, 'B': 6.0}           # a second call adds to its own total only


class GpuToy:
    """launch() spends 2 s itself and queues 4 s of GPU work; sync() waits for the queued work."""

    def __init__(self, clock_time):
        self.t = clock_time
        self.pending = 0.0

    def sync(self):
        self.t.now += self.pending
        self.pending = 0.0

    def launch(self):
        self.t.now += 2.0
        self.pending += 4.0
        return 'ok'


def test_clock_waits_for_earlier_work_before_and_for_its_own_after():
    ft = FakeTime()
    g = GpuToy(ft)
    g.pending = 1.0                                  # earlier work still on the GPU: not this call's
    c = Clock(sync=g.sync, timer=ft)
    c.wrap(g, 'launch', 'L')
    assert g.launch() == 'ok'
    assert c.total == {'L': 6.0}                     # its own 2 s and the 4 s it queued, not the earlier 1 s


def test_unwrap_restores_the_methods_and_frees_the_object():
    ft = FakeTime()
    toy = Toy(ft)
    c = Clock(sync=lambda: None, timer=ft)
    c.wrap(toy, 'outer', 'A')
    c.wrap(toy, 'inner', 'B')
    gc.disable()
    try:
        c.unwrap()
        assert 'outer' not in vars(toy) and 'inner' not in vars(toy)
        toy.outer(1)
        assert c.total == {}                         # nothing timed once unwrapped
        ref = weakref.ref(toy)
        del toy
        assert ref() is None                         # no cycle is left: freed without the garbage collector
    finally:
        gc.enable()


def test_without_unwrap_the_object_outlives_del():
    # the reason for unwrap(): a wrapper keeps its object's bound method, the object keeps the wrapper
    ft = FakeTime()
    toy = Toy(ft)
    c = Clock(sync=lambda: None, timer=ft)
    c.wrap(toy, 'outer', 'A')
    gc.disable()
    try:
        ref = weakref.ref(toy)
        del toy
        assert ref() is not None
    finally:
        gc.enable()
        gc.collect()


def test_unwrap_puts_back_an_attribute_the_object_had_itself():
    ft = FakeTime()
    toy = Toy(ft)
    own = lambda x: -x                               # noqa: E731
    toy.inner = own
    c = Clock(sync=lambda: None, timer=ft)
    c.wrap(toy, 'inner', 'B')
    c.unwrap()
    assert toy.inner is own


def test_summarise_by_hand():
    totals = [0.2, 0.4]
    parts = [{'images': 0.01, 'anchor decoder': 0.10, 'trunk decoding': 0.03, 'refiner': 0.05},
             {'images': 0.03, 'anchor decoder': 0.10, 'trunk decoding': 0.05}]
    ms = summarise(totals, parts)
    assert ms['total'] == pytest.approx(300.0)
    assert ms['total_std'] == pytest.approx(100.0)          # population sd of 200 and 400 ms
    assert ms['images'] == pytest.approx(20.0)
    assert ms['anchor decoder'] == pytest.approx(100.0)
    assert ms['trunk decoding'] == pytest.approx(40.0)
    assert ms['trunk'] == pytest.approx(160.0)
    assert ms['refiner'] == pytest.approx(25.0)             # the sample without it counts 0 ms
    assert ms['added'] == pytest.approx(140.0)


def test_summarise_without_a_trunk_part_counts_it_zero():
    ms = summarise([0.05], [{'images': 0.02}])
    assert ms['anchor decoder'] == 0.0 and ms['trunk decoding'] == 0.0
    assert ms['trunk'] == pytest.approx(20.0) and ms['added'] == pytest.approx(30.0)


def test_parse_pids():
    assert parse_pids('2494538\n2494539\n') == {2494538, 2494539}
    assert parse_pids('') == set()
    assert parse_pids('No running processes found\n') == set()


class ToyHead:
    """_decode keeps the decoder's output in outs (as ObjectTokenHead's does at test time since 22 Nov); _decoder counts
    its runs and returns the run's number."""

    def __init__(self):
        self.runs = 0

    def _decoder(self, outs):
        self.runs += 1
        return ('decoded', self.runs)

    def _decode(self, outs):
        if 'obj_decoded' in outs:
            return outs['obj_decoded']
        if 'kept' not in outs:
            outs['kept'] = self._decoder(outs)
        return outs['kept']


def test_decode_every_call_runs_the_decoder_on_every_call_and_honours_the_trainings_output():
    head = ToyHead()
    outs = {}
    assert head._decode(outs) == ('decoded', 1) and head._decode(outs) == ('decoded', 1) and head.runs == 1
    decode_every_call(head)
    outs = {}
    assert head._decode(outs) == ('decoded', 2) and head._decode(outs) == ('decoded', 3) and head.runs == 3
    assert head._decode({'obj_decoded': 'given'}) == 'given' and head.runs == 3
    vars(head).pop('_decode')
    outs = {}
    head._decode(outs)
    head._decode(outs)
    assert head.runs == 4                                   # undone: the kept decoding again

"""
The blocks a slotted ring's delivered slot keeps (Ring.keep), as RingSizer.follow settles them: the median of a
shrink window's filled slots (the need histogram past 0, Ledger.judge), set at the window's end -- a rare
slot's peak raises nobody's keep, a quiet window lowers it to 0. Host-only: a stand-in ring, no device.
"""

import types

import numpy as np

from naer2.sim.sizing import NEED_BINS, RingSizer


def _ring(**kw):
    ring = types.SimpleNamespace(**{**dict(queues=False, n_blocks=1000, log_cap=1 << 20, n_slots=8, block=4,
                                           keep=0), **kw})
    ring.set_keep = lambda k: setattr(ring, "keep", k)
    return ring


def _hist(values):
    return np.bincount(np.asarray(values, dtype=np.int64), minlength=NEED_BINS)


def _window(sizer, ring, values, run0=0):
    for r in range(sizer.shrink_window):
        sizer.follow(ring, 100, 10, run0 + r, 1, _hist(values[r % len(values)]))


def test_keep_settles_on_the_median_not_the_peak():
    sizer, ring = RingSizer(), _ring()
    # per run 16 groups: most fill 2 blocks, a few 1, one now and then 4 (a rare slot's peak), the rest none
    runs = [[2] * 9 + [1] * 3 + [0] * 4, [2] * 8 + [1] * 3 + [4] + [0] * 4]
    _window(sizer, ring, runs[:1] * 10)  # (keep untouched until the window's end)
    assert ring.keep == 2
    _window(sizer, ring, runs, run0=sizer.shrink_window)
    assert ring.keep == 2


def test_a_sparse_ring_keeps_one_and_a_quiet_one_none():
    sizer, ring = RingSizer(), _ring()
    _window(sizer, ring, [[1] + [0] * 15])
    assert ring.keep == 1
    _window(sizer, ring, [[0] * 16], run0=sizer.shrink_window)
    assert ring.keep == 0


def test_a_queue_ring_has_no_keep():
    sizer, ring = RingSizer(), _ring(queues=True)
    for r in range(sizer.shrink_window):
        sizer.follow(ring, 100, 10, r, 1, None)
    assert ring.keep == 0

"""
A population's ring resolution (Population._slot_width_from): set (the population's, else Network.resolution),
else derived -- the finest clock of the population, else of its sources, else of the network (an explicit
timestep, or a derived one: a source's smallest outgoing delay), else from the delays (their smallest gap).
Only a slotted consumer's delays depend on it: connecting one warns where it is derived from anything but an
explicit timestep, and raises where its ring would need more slots than a ring can have (_check_resolution).
Host-only: no kernel is built.
"""

import math
import warnings

import pytest
import torch

from naer2.ring import MAX_SLOTS
from test.nodes import clock_source, commanded, counter
from test.networks.PD14.connection import PD14_connection


def _link(src, dst, delay):
    conn = src >> PD14_connection(0.5) >> dst
    try:
        conn.weight = torch.rand(conn.shape)
    except ValueError:  # (a receive without edge.weight: none to set)
        pass
    conn.delay = delay(conn) if callable(delay) else delay
    return conn


def _per_link(*values):
    """Per-link delays drawn from values (a slotted consumer's)."""
    return lambda c: torch.tensor(values)[torch.randint(0, len(values), c.shape)]


def test_a_clocked_population_s_own_timestep():
    A, B = clock_source() * 10, clock_source() * 10
    A.timestep, B.timestep = 0.2, 0.05
    _link(A, B, _per_link(1.0, 1.3))
    assert B._slot_width_from() == (0.05, "timestep")


def test_an_event_driven_consumer_takes_its_sources_finest_clock():
    A1, A2, B = clock_source() * 10, clock_source() * 10, commanded() * 10
    A1.timestep, A2.timestep = 0.3, 0.2
    _link(A1, B, _per_link(1.0, 1.4))
    _link(A2, B, 0.5)
    assert B._slot_width_from() == (0.2, "timestep")


def test_else_the_network_s_finest_clock():
    A, B, C = commanded() * 10, commanded() * 10, clock_source() * 10
    C.timestep = 0.25
    _link(A, B, _per_link(1.0, 1.5))
    _link(C, A, 0.5)  # (C's clock reaches B only through A, which has none)
    assert B._slot_width_from() == (0.25, "timestep")


def test_a_derived_clock_counts_and_a_slotted_consumer_warns():
    """A source with update() dynamics and no timestep runs every smallest outgoing delay (Population.
    _own_timestep): that clock sets its consumer's resolution -- coarse, so connecting warns."""
    S, B = counter() * 10, commanded() * 10
    _link(S, B, _per_link(1.5, 2.0))
    assert S._own_timestep() == pytest.approx(1.5) and B._slot_width_from() == (pytest.approx(1.5), "derived clock")
    with pytest.warns(RuntimeWarning, match="derived clock"):
        B._check_resolution(5)


def test_no_clock_anywhere_the_delays_smallest_gap():
    """Delays on a grid: every distinct one its own bucket (0 among them) -- a warning (no clock: derived)."""
    A, B = commanded() * 10, commanded() * 10
    _link(A, B, _per_link(0.5, 1.0, 1.5))
    assert B._slot_width_from() == (pytest.approx(0.5), "delays")
    with pytest.warns(RuntimeWarning, match="no clock anywhere"):
        B._check_resolution(7)


def test_continuous_delays_without_a_clock_need_a_resolution():
    A, B = commanded() * 20, commanded() * 20
    torch.manual_seed(0)
    _link(A, B, lambda c: 1.0 + torch.rand(c.shape))
    w, source = B._slot_width_from()
    assert source == "delays" and w < 1e-3
    with pytest.raises(ValueError, match="ring slots, more than"):
        B._check_resolution(math.ceil(2.0 / w) + 3)


@pytest.mark.parametrize("where", ["population", "network"])
def test_a_set_resolution_wins_and_never_warns(where):
    S, B = counter() * 10, commanded() * 10
    _link(S, B, _per_link(1.5, 2.0))
    if where == "population":
        B.resolution = 0.1
    else:
        B.network.resolution = 0.1
    assert B._slot_width_from() == (0.1, "set")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        B._check_resolution(25)
    assert MAX_SLOTS >= 25


def test_a_connection_has_no_resolution_of_its_own():
    A, B = commanded() * 10, commanded() * 10
    conn = _link(A, B, 0.5)
    with pytest.raises(ValueError, match="consumer's ring resolution"):
        conn.resolution = 0.1


def test_one_delay_a_connection_is_a_queue():
    """A consumer whose connections each have one delay: a queue population, exact arrivals -- the width it
    gets matters to nobody's accuracy (connecting checks slotted consumers only)."""
    S, B = counter() * 10, commanded() * 10
    _link(S, B, 1.5)
    assert B._queues() and B._slot_width_from()[1] == "derived clock"

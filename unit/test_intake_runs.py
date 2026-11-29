"""
Scheduler.take's intake runs (naer2/sim/scheduler.py): an event-driven consumer that would fall behind a
source's history gets a run in the round where the source makes the run that would clear the oldest one it
hasn't taken in. A chain P -> A -> B whose consumers are only ever due through intake runs (no arrival before
the end of the test): A behind the clocked P, B behind A -- A's intake runs runs B must keep up with too, in
whatever order the states come (the network's populations are a set: their order varies between processes).
Host-only: PopSchedule states, no network.
"""

import itertools
import math

import pytest

from naer2.sim.scheduler import PopSchedule, Scheduler


def _chain(order, depth):
    P = PopSchedule(pop="P", clock=0.1, last_update=0.0, horizon=0.1, depth=depth)
    A = PopSchedule(pop="A", event_driven=True, last_update=0.0, bound=math.inf, depth=depth)
    B = PopSchedule(pop="B", event_driven=True, last_update=0.0, bound=math.inf, depth=depth)
    by = {"P": P, "A": A, "B": B}
    states = [by[n] for n in order]
    index = {n: i for i, n in enumerate(order)}
    A.ins = [("P->A", index["P"], 50.0)]
    B.ins = [("A->B", index["A"], 50.0)]
    return states, by


@pytest.mark.parametrize("order", ["".join(o) for o in itertools.permutations("PAB")])
@pytest.mark.parametrize("depth", [3, 5, 8])
def test_a_consumer_keeps_up_with_its_source_s_intake_runs(order, depth):
    states, by = _chain(order, depth)
    for k in range(1, 200):
        t = round(0.1 * k, 6)
        by["P"].horizon = t  # (P's clock: a run every round)
        runs = Scheduler.take(states, t, planning=True)
        ran = {pop for pop, *_ in runs}
        assert "P" in ran
        for consumer, source in (("A", "P"), ("B", "A")):
            c, s = by[consumer], by[source]
            unread = s.run_id - c.pulled.get(f"{source}->{consumer}", 0)
            # (after the round: the source's runs before it read by any consumer that ran, its runs of it
            # still readable -- K - 2 further runs -- for the rest)
            assert unread <= depth - 1, (order, t, consumer, unread)
    assert by["B"].run_id > 1 and by["A"].run_id > 1

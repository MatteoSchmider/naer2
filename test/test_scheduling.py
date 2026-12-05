"""
Network.run_stepped()'s horizon scheduling (naer2/sim/scheduler.py: the horizons'
fixed point, next_run_time, the runs a round takes), on one network
covering every kind of population:

  A   timestep 0.2, update()          advances strictly by its timestep
  B   timestep 0.3, update()          advances strictly by its timestep
  C   event-driven, B -> C delay 0.5  runs when an arrival is due, then
                                      processes up to B's horizon + 0.5
  D   event-driven, B -> D per-link   same, but a spike's 0.9 link arrives
      delays {0.5, 0.9}               past the window its 0.5 link ran in:
                                      the run that finds it records it
  U   update(), no timestep,          integrates to A's horizon + 0.1, the
      A -> U delay 0.1                window its input allows
  Z   event-driven, C -> Z delay 0    zero delay: lags its source by one
                                      round at the same time (two runs at 0)
  E1, E2  event-driven cycle,         bounded only through each other
      delay 0.3 both ways

Every population runs once at t = 0. Intake is the real host side
(Scheduler.intake: read each source once per run, schedule event-driven
consumers from the source's emission summary). The kernels (Executor.step) and the
device's feedback are stand-ins: a run records its window, its emission summary is
one spike stamped at the window's start, and its ring's next pending
arrival (Population._pending_arrival) the earliest later per-link arrival
of what it took in.
"""

import math

import pytest
import torch

from naer2.population import Population
from naer2.sim.executor import Executor
from naer2.sim.scheduler import Scheduler
from test.nodes import counter, delay_probe
from test.patterns import all_to_all

EXPECTED = {
    0.0: ["A->0.2", "B->0.3", "C->0.5", "D->0.5", "E1->0.3", "E2->0.3", "U->0.1", "Z->0.0", "Z->0.5"],
    0.1: ["U->0.3"],
    0.2: ["A->0.4"],
    0.3: ["B->0.6", "E1->0.6", "E2->0.6", "U->0.5"],
    0.4: ["A->0.6"],
    0.5: ["C->1.1", "D->1.1", "U->0.7", "Z->1.1"],
    0.6: ["A->0.8", "B->0.9", "E1->0.9", "E2->0.9"],
    0.7: ["U->0.9"],
    0.8: ["A->1.0"],
    0.9: ["B->1.2", "E1->1.2", "E2->1.2", "U->1.1"],
    1.0: ["A->1.2"],
    1.1: ["C->1.7", "D->1.7", "U->1.3", "Z->1.7"],
    1.2: ["A->1.4", "B->1.5", "E1->1.5", "E2->1.5"],
    1.3: ["U->1.5"],
}


def _delays(conn) -> list[float]:
    d = getattr(conn.fabric, "delay", None)
    return sorted(set(d.tolist())) if isinstance(d, torch.Tensor) else [d or 0.0]


@pytest.fixture
def stand_ins(monkeypatch):
    runs: list[tuple[float, Population, float]] = []
    last: dict = {}  # population -> its last run's window
    taken: dict = {}  # conn -> emission times still to deliver

    def step(self, round_runs, round_id):  # the kernels (Executor.step)
        for pop, t_start, t_end, _ in round_runs:
            runs.append((t_start, pop, t_end))
            last[pop] = (t_start, t_end)

    def summary(self):  # the run's emission summary: one spike at its start
        return (1, last[self][0]) if self in last else (0, math.inf)

    def pending(self):  # the ring's next pending arrival: a later per-link arrival of what the run took in
        end = last[self][1]
        found = []
        for conn in self.incoming:
            for e in taken.get(conn, []):
                later = [e + d for d in _delays(conn) if e + d > end + 1e-9]
                if later:
                    found.append(min(later))
            taken[conn] = [e for e in taken.get(conn, []) if e + max(_delays(conn)) > end + 1e-9]
        return (min(found), min(found)) if found else None

    original_intake = Scheduler.intake

    def intake(self, states, planning=False):  # real intake, plus noting what was taken for the stand-ins
        before = [dict(s.read_run) for s in states]
        original_intake(self, states, planning=planning)
        if planning:
            return
        for s, b in zip(states, before):
            for conn in s.pop.incoming:
                if s.read_run.get(conn) != b.get(conn):
                    taken.setdefault(conn, []).append(last[conn._source][0])

    monkeypatch.setattr(Executor, "step", step)
    monkeypatch.setattr(Population, "_emission_summary", summary)
    monkeypatch.setattr(Population, "_pending_arrival", pending)
    monkeypatch.setattr(Scheduler, "intake", intake)
    return runs


def test_every_kind_of_population_runs_exactly_when_and_as_far_as_it_may(stand_ins):
    pops = {}
    for name, node, timestep in [
        ("A", counter, 0.2), ("B", counter, 0.3), ("C", delay_probe, None),
        ("D", delay_probe, None), ("U", counter, None), ("Z", delay_probe, None),
        ("E1", delay_probe, None), ("E2", delay_probe, None),
    ]:
        pops[name] = node() * 2
        pops[name].timestep = timestep
    p = pops
    (p["B"] >> all_to_all >> p["C"]).fabric.delay = 0.5
    (p["B"] >> all_to_all >> p["D"]).fabric.delay = torch.tensor([0.5, 0.9, 0.5, 0.9])
    (p["A"] >> all_to_all >> p["U"]).fabric.delay = 0.1
    p["C"] >> all_to_all >> p["Z"]
    (p["E1"] >> all_to_all >> p["E2"]).fabric.delay = 0.3
    (p["E2"] >> all_to_all >> p["E1"]).fabric.delay = 0.3
    network = p["A"].network + p["B"].network + p["E1"].network

    network.run_stepped(1.3)

    names = {pop: name for name, pop in pops.items()}
    got: dict[float, list[str]] = {}
    for start, pop, end in stand_ins:
        got.setdefault(round(start, 6), []).append(f"{names[pop]}->{round(end, 6)}")
    assert {t: sorted(r) for t, r in got.items()} == EXPECTED


def _every_kind(pops=None):
    pops = {}
    for name, node, timestep in [
        ("A", counter, 0.2), ("B", counter, 0.3), ("C", delay_probe, None),
        ("D", delay_probe, None), ("U", counter, None), ("Z", delay_probe, None),
        ("E1", delay_probe, None), ("E2", delay_probe, None),
    ]:
        pops[name] = node() * 2
        pops[name].timestep = timestep
    p = pops
    (p["B"] >> all_to_all >> p["C"]).fabric.delay = 0.5
    (p["B"] >> all_to_all >> p["D"]).fabric.delay = torch.tensor([0.5, 0.9, 0.5, 0.9])
    (p["A"] >> all_to_all >> p["U"]).fabric.delay = 0.1
    p["C"] >> all_to_all >> p["Z"]
    (p["E1"] >> all_to_all >> p["E2"]).fabric.delay = 0.3
    (p["E2"] >> all_to_all >> p["E1"]).fabric.delay = 0.3
    net = p["A"].network + p["B"].network + p["E1"].network
    net.resolution = 0.1  # (the schedules below at 0.1 ms slots; derived widths: test_derived_widths_plan_as_they_step)
    return pops, net


def test_a_plan_is_step_s_runs_ahead_of_time(stand_ins):
    """Network.plan (a dry run, no kernels) on every kind of population, then step() on the same network:
    the clocked and update() populations run exactly as planned; every run of an event-driven one starts at
    one of its planned (gated) launches -- and planning changed nothing step() then does."""
    pops, network = _every_kind()
    names = {pop: name for name, pop in pops.items()}
    launches = network.plan(max_launches=1000, until=1.3 + 1e-9)
    planned = {}
    for launch in launches:
        for pop, start, end, gated in launch:
            assert gated == pop._event_driven
            planned.setdefault(names[pop], []).append((round(start, 6), round(end, 6)))
    network.run_stepped(1.3)
    ran = {}
    for start, pop, end in stand_ins:
        ran.setdefault(names[pop], []).append((round(start, 6), round(end, 6)))
    for name in ("A", "B", "U"):
        assert ran[name] == planned[name], name
    for name in ("C", "D", "Z", "E1", "E2"):
        starts = {s for s, _ in planned[name]}
        assert {s for s, _ in ran[name]} <= starts, name
    # (planning left the scheduling untouched: step() ran exactly what the earlier test expects)
    got = {}
    for start, pop, end in stand_ins:
        got.setdefault(round(start, 6), []).append(f"{names[pop]}->{round(end, 6)}")
    assert {t: sorted(r) for t, r in got.items()} == EXPECTED


def test_derived_widths_plan_as_they_step(stand_ins):
    """The same network with its slot widths derived (Network.resolution None: each population's from the
    clocks -- 0.2 / 0.3 ms here, a queue's and a slotted ring's): a consumer due while a coarse-slotted source's
    slot-end run held its input bound back runs as soon as the bound allows (PopSchedule.next_run_time), not
    in the past -- and step() makes only runs plan() planned."""
    pops, network = _every_kind()
    network.resolution = None
    assert pops["D"]._slot_width_from() == (0.3, "timestep") and pops["Z"]._slot_width_from() == (0.2, "timestep")
    names = {pop: name for name, pop in pops.items()}
    planned = {}
    for launch in network.plan(max_launches=1000, until=1.3 + 1e-9):
        for pop, start, end, gated in launch:
            planned.setdefault(names[pop], set()).add(round(start, 6))
    network.run_stepped(1.3)
    for start, pop, end in stand_ins:
        assert round(start, 6) in planned[names[pop]], (names[pop], start)


def test_a_source_run_without_spikes_schedules_nothing(monkeypatch):
    """Intake reads the source's emission summary: B runs every 0.3 but
    never emits, so event-driven C has no run due after t = 0 -- only an
    intake run (gated 2, Scheduler.take) where B's history would clear a run
    C hasn't taken in: B's 7th (K = 8, its runs readable for 6 more)."""
    runs, intake = [], []
    monkeypatch.setattr(Executor, "step", lambda self, rr, round_id: (
        runs.extend((round(a, 6), p) for p, a, _, g in rr if g != 2),
        intake.extend((round(a, 6), p) for p, a, _, g in rr if g == 2)))
    monkeypatch.setattr(Population, "_emission_summary", lambda self: (0, math.inf))  # the run emitted nothing

    B = counter() * 2
    B.timestep = 0.3
    C = delay_probe() * 2
    (B >> all_to_all >> C).fabric.delay = 0.5
    B.network.run_stepped(2.0)

    assert [t for t, pop in runs if pop is C] == [0.0]
    assert len([t for t, pop in runs if pop is B]) == 7  # 0.0, 0.3, ..., 1.8
    assert intake == [(1.8, C)] and B.network.history_depth is None and C._derived_depth == 8


def test_update_population_without_timestep_or_inputs_is_rejected():
    lonely = counter() * 2
    with pytest.raises(ValueError, match="set population.timestep"):
        lonely.network.run_stepped(1.0)

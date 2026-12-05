"""
Network.plan()'s horizon scheduling (naer2/sim/scheduler.py: the horizons'
fixed point, next_run_time, the runs a round takes), on one network
covering every kind of population:

  A   timestep 0.2, update()          advances strictly by its timestep
  B   timestep 0.3, update()          advances strictly by its timestep
  C   event-driven, B -> C delay 0.5  runs when an arrival could be due, then
                                      processes up to B's horizon + 0.5
  D   event-driven, B -> D per-link   the same: the 0.9 links' arrivals land
      delays {0.5, 0.9}               inside the window the 0.5 links open
  U   update(), no timestep,          integrates to A's horizon + 0.1, the
      A -> U delay 0.1                window its input allows
  Z   event-driven, C -> Z delay 0    zero delay: lags its source by one
                                      round at the same time (two runs at 0)
  E1, E2  event-driven cycle,         bounded only through each other
      delay 0.3 both ways

Every population runs once at t = 0. An event-driven population's runs are
gated (its kernel skips one with nothing due: fused.py _gate_skip): planned
ahead, every arrival a source run could make is assumed (Scheduler.intake).
"""

import pytest
import torch

from test.nodes import counter, delay_probe
from test.patterns import all_to_all

EXPECTED = {
    0.0: ["A->0.2", "B->0.3", "C->0.5?", "D->0.5?", "E1->0.3?", "E2->0.3?", "U->0.1", "Z->0.0?", "Z->0.5?"],
    0.1: ["U->0.3"],
    0.2: ["A->0.4"],
    0.3: ["B->0.6", "E1->0.6?", "E2->0.6?", "U->0.5"],
    0.4: ["A->0.6"],
    0.5: ["C->1.1?", "D->1.1?", "U->0.7", "Z->1.1?"],
    0.6: ["A->0.8", "B->0.9", "E1->0.9?", "E2->0.9?"],
    0.7: ["U->0.9"],
    0.8: ["A->1.0"],
    0.9: ["B->1.2", "E1->1.2?", "E2->1.2?", "U->1.1"],
    1.0: ["A->1.2"],
    1.1: ["C->1.7?", "D->1.7?", "U->1.3", "Z->1.7?"],
    1.2: ["A->1.4", "B->1.5", "E1->1.5?", "E2->1.5?"],
    1.3: ["U->1.5"],
}  # (? gated)


def _every_kind():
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


def _table(pops, network) -> dict:
    """The plan up to 1.3 as {start: sorted ["name->end", "?" where gated]}."""
    names = {pop: name for name, pop in pops.items()}
    got: dict[float, list[str]] = {}
    for launch in network.plan(max_launches=1000, until=1.3 + 1e-9):
        for pop, start, end, gated in launch:
            assert bool(gated) == pop._event_driven
            got.setdefault(round(start, 6), []).append(f"{names[pop]}->{round(end, 6)}" + ("?" if gated else ""))
    return {t: sorted(r) for t, r in got.items()}


def test_every_kind_of_population_runs_exactly_when_and_as_far_as_it_may():
    """The plan, twice: a dry run leaves the scheduling state as it was (plan(commit=False))."""
    pops, network = _every_kind()
    assert _table(pops, network) == EXPECTED
    assert network.t == 0.0 and network.round_id == 0
    assert _table(pops, network) == EXPECTED


def test_derived_widths_plan_the_same_runs():
    """The same network with its slot widths derived (Network.resolution None: each population's from the
    clocks -- 0.2 / 0.3 ms here, a queue's and a slotted ring's): a consumer due while a coarse-slotted source's
    slot-end run held its input bound back runs as soon as the bound allows (PopSchedule.next_run_time), not
    in the past -- every population's runs start when they do at 0.1 ms slots, the clocked and update() ones'
    windows the same, an event-driven one's ending at its (coarser) input bound."""
    pops, network = _every_kind()
    network.resolution = None
    assert pops["D"]._slot_width_from() == (0.3, "timestep") and pops["Z"]._slot_width_from() == (0.2, "timestep")
    got = _table(pops, network)
    assert got.keys() == EXPECTED.keys()
    for t in got:
        assert [r.split("->")[0] for r in got[t]] == [r.split("->")[0] for r in EXPECTED[t]], t
        assert [r for r in got[t] if "?" not in r] == [r for r in EXPECTED[t] if "?" not in r], t


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a real GPU (CUDA/ROCm) to launch the kernels")
def test_a_source_run_without_spikes_makes_no_consumer_run():
    """B runs every 0.3 but never emits (a counter without input: its potential only falls), so event-driven
    C's gated launches -- every time one of B's runs could make an arrival due -- all skip: no run made, its
    first (t = 0, nothing due) neither; B's seven, 0.0 to 1.8. C's history depth: an event-driven consumer's."""
    B = counter() * 2
    B.timestep = 0.3
    C = delay_probe() * 2
    conn = B >> all_to_all >> C
    conn.fabric.delay = 0.5
    conn.weight = torch.ones(conn.shape)
    network = B.network
    network.step(2.0)
    assert network.runs_made(B) == 7 and network.runs_made(C) == 0
    assert network.history_depth is None and C._derived_depth == 8


def test_update_population_without_timestep_or_inputs_is_rejected():
    lonely = counter() * 2
    with pytest.raises(ValueError, match="set population.timestep"):
        lonely.network.plan(10)

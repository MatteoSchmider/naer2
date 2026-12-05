"""
Periodic windows (naer2/periodic.py, Network.periodic_windows): a clock-only network's captured windows, once
three planned ones in a row repeat, extrapolated instead of planned -- the same entries as planning gives (the
integer columns exactly, the times as float32), so the same results; a window of another length in between
makes it plan again; an event-driven network never uses them.
"""

import numpy as np
import pytest
import torch

import naer2.graph as graph
from test.networks.mini_ei import build
from test.test_fusion import _delivered, _same_state

_REPLAY = graph.WindowGraph.replay  # (the real one: each run records through its own wrapper)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a real GPU (CUDA/ROCm) to launch the kernels"
)


def _mini(periodic: bool):
    torch.manual_seed(0)
    network, pops = build(counted=True)
    for pop in pops.values():
        pop.potential = torch.normal(-52.0, 4.0, pop.potential.shape)
        for conn in pop.incoming:
            conn.delay = 0.5
    network.periodic_windows = periodic
    return network, pops


def _windows(network, pops, n, between=None, monkeypatch=None):
    """n windows of 10 rounds through step, every one's entries recorded (by population: E's, I's)."""
    rows = []

    def recording(self, schedule, rounds=None):
        rows.append({name: schedule.rows[id(p.runtime)].copy() for name, p in pops.items()})
        return _REPLAY(self, schedule, rounds)

    monkeypatch.setattr(graph.WindowGraph, "replay", recording)
    network.step_window = 10
    for w in range(n):
        network.step(rounds=10)
        if between is not None and w == between:  # (a window of 3 rounds: another shape)
            network.step_window = 3
            network.step(rounds=3)
            network.step_window = 10
    for pop in pops.values():
        pop.check()
    state = {(n_, a): t.detach().cpu().clone() for n_, p in pops.items() for a, t in p.runtime.state.items()}
    return rows, state


def _same_rows(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for key in a:
        assert np.array_equal(a[key][:, [0, 1, 2, 3, 6, 7]], b[key][:, [0, 1, 2, 3, 6, 7]]), "integer columns"
        assert np.array_equal(a[key][:, 4:6], b[key][:, 4:6]), "times (float32)"


@pytest.mark.parametrize("between", [None, 4], ids=["windows only", "a shorter window in between"])
def test_periodic_windows_are_the_planned_ones(between, monkeypatch):
    planned_net, planned_pops = _mini(periodic=False)
    rows_p, state_p = _windows(planned_net, planned_pops, 9, between, monkeypatch)
    net, pops = _mini(periodic=True)
    rows, state = _windows(net, pops, 9, between, monkeypatch)
    assert net.executor.periodic._k > 0, "some windows were extrapolated"
    for a, b in zip(rows_p, rows):
        _same_rows(a, b)
    assert _delivered(state)
    _same_state(state_p, state)


def test_an_event_driven_network_plans_every_window():
    from test.test_network_step import _net
    network, A, B, conn, fires = _net(0.5)
    network.periodic_windows = True
    network.step_window = 2
    for _ in range(4):
        network.step(rounds=2)
    assert network.executor.periodic._shift is None and network.executor.periodic._k == 0

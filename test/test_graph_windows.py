"""
Captured windows (Network.run_graph, naer2/graph.py) whose runs stop: a ring too small for a run inside a
replayed window -- the window's runs are pending as one per runtime and judged together (naer2/sim/ledger.py: WindowPart),
its journal entry one for the whole window (naer2/sim/recovery.py: Window): the stop found when the window is judged, every
run not known complete rerun through its population's own kernel, in launch order, the ring grown -- and the
result the one with rings large enough from the start (the links received exactly, the node state up to float
rounding: test_fusion._same_state).
"""

import pytest
import torch

import naer2.sim.recovery as RC
from naer2.sim.runtime import PopulationRuntime
from test.networks.mini_ei import build
from test.test_fusion import _same_state

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a real GPU (CUDA/ROCm) to launch the kernels"
)


def _run(small: bool, fuse: bool):
    torch.manual_seed(0)
    network, pops = build()
    for pop in pops.values():
        pop.count_received = True
        pop.potential = torch.normal(-52.0, 4.0, pop.potential.shape)
        for conn in pop.incoming:
            conn.delay = 0.5
    if small:  # E's arena at its minimum: 4-record blocks, nothing for spikes in flight
        pops["E"].ring_block, pops["E"].ring_in_flight = 4, 0.0
    network.step(0.1)
    network.fuse_rounds = fuse
    for _ in range(4):
        network.run_graph(max_launches=10)
    for pop in pops.values():
        pop.check()
    state = {(n, a): t.detach().cpu().clone() for n, p in pops.items() for a, t in p.runtime.state.items()}
    received = {n: p.runtime.n_received.detach().cpu().clone() for n, p in pops.items()}
    return state, received, pops["E"].runtime, network.executor.captures


@pytest.mark.parametrize("fuse", [False, True], ids=["unfused", "fused"])
def test_a_stop_inside_a_captured_window_is_rerun(fuse, monkeypatch):
    """(Before every replay the window two turns back is judged, Ledger.judge_windows: its capture
    turn's buffers are the next window's -- rerun from a later window's entries, a stopped run made a
    consumer fall behind its source's history.) The resizes capture nothing again: the kernels reach a ring
    through its header (Ring.header), which never moves."""
    state, received, _, captures = _run(small=False, fuse=fuse)
    # the reruns as the window ran its rounds: fused, no population's own kernel (Window.launch_round)
    own, recovering, recover = [], [False], RC.Recovery._recover
    launch = PopulationRuntime.launch
    monkeypatch.setattr(PopulationRuntime, "launch",
                        lambda self, p, s: (own.append(p.run_id) if recovering[0] else None, launch(self, p, s))[1])

    def _recover(self):
        recovering[0] = True
        try:
            recover(self)
        finally:
            recovering[0] = False

    monkeypatch.setattr(RC.Recovery, "_recover", _recover)
    state_s, received_s, rt, captures_s = _run(small=True, fuse=fuse)
    assert rt.recovery.recoveries and bool(own) != fuse, own
    assert rt.sizer.stops and rt.sizer.growths, "E's ring stopped a run and grew"
    assert captures_s == captures
    assert sum(int(r.sum()) for r in received.values()) > 0
    for n in received:
        assert torch.equal(received[n], received_s[n]), f"{n}: received counts differ"
    _same_state(state, state_s)


def test_a_fresh_network_goes_straight_into_captured_windows():
    """run_graph on a network nothing has run yet: its runtimes built (Network._ensure_runtimes), then planned,
    captured and replayed from t = 0 -- the links received and the state those of stepping it as long."""
    def run(graph: bool):
        torch.manual_seed(0)
        network, pops = build()
        for pop in pops.values():
            pop.count_received = True
            pop.potential = torch.normal(-52.0, 4.0, pop.potential.shape)
            for conn in pop.incoming:
                conn.delay = 0.5
        if graph:
            network.run_graph(until=3.0)  # (rounds before 3.0: six of 0.5 ms)
        else:
            network.step(2.5)  # (step's rounds up to its end, the one at 2.5 too: the same six)
        for pop in pops.values():
            pop.check()
            pop.runtime.settle()
        return ({(n, a): t.detach().cpu().clone() for n, p in pops.items() for a, t in p.runtime.state.items()},
                {n: p.runtime.n_received.detach().cpu().clone() for n, p in pops.items()})

    (state_g, received_g), (state_s, received_s) = run(True), run(False)
    assert all(torch.equal(received_g[n], received_s[n]) for n in received_s)
    _same_state(state_g, state_s)

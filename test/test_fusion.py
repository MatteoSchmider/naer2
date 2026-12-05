"""
Fused rounds (naer2/fusion.py, Network.fuse_rounds): a round in which every population runs as one kernel
launch, each population's share its own generated body -- the same runs as unfused, so the same results
(the links received exactly, the node state up to float rounding: _same_state): the mini E/I network
(test/networks/mini_ei: two populations of PD14 neurons counting what they receive, all four connections,
both clocked) through planned and captured windows, fused and not, every node attr compared.
"""

import pytest
import torch

from test.networks.mini_ei import build

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a real GPU (CUDA/ROCm) to launch the kernels"
)


def _run(mode: str, fuse: bool):
    torch.manual_seed(0)
    network, pops = build(counted=True)
    for pop in pops.values():
        pop.potential = torch.normal(-52.0, 4.0, pop.potential.shape)  # (some fire from the start)
        for conn in pop.incoming:
            conn.delay = 0.5
    network.run_stepped(0.1)  # the first round: every runtime built
    network.fuse_rounds = fuse
    run = network.run_planned if mode == "planned" else network.run_graph
    for _ in range(3):
        run(max_launches=10)
    for pop in pops.values():
        pop.check()
    launches = network.executor.fused.launches if network.executor.fused is not None else 0
    state = {(n, a): t.detach().cpu().clone() for n, p in pops.items() for a, t in p.runtime.state.items()}
    return state, launches


@pytest.mark.parametrize("mode", ["planned", "graph"])
def test_fused_rounds_run_what_unfused_ones_do(mode):
    state, none = _run(mode, fuse=False)
    state_f, launches = _run(mode, fuse=True)
    # every round one fused launch: the planned windows' 30; a graph's at its captures (two, then replays)
    assert none == 0 and launches == (30 if mode == "planned" else 20)
    assert _delivered(state), "links were delivered"
    _same_state(state, state_f)


def _delivered(state: dict) -> bool:
    """Links were delivered (a mini_ei built counted: its n_received)."""
    return sum(float(t.sum()) for (_, a), t in state.items() if a == "n_received") > 0


def _same_state(a: dict, b: dict) -> None:
    """Every node attr the same up to float rounding: one kernel of all the populations is compiled as one
    function, and its multiply-adds may contract differently (FP fusion: FMAs) than in each population's
    own -- bitwise equal on the 780M, ~1e-7 apart on the 4090 (the runs themselves are reproducible)."""
    for key in a:
        if key[1] == "n_received":  # (the links received: exactly)
            assert torch.equal(a[key], b[key]), f"{key}: received counts differ"
            continue
        assert torch.allclose(a[key], b[key], rtol=1e-5, atol=1e-6), (
            f"{key}: differs by {float((a[key] - b[key]).abs().max()):.3g}")


def test_rounds_not_every_population_runs_launch_per_population():
    """A population with a coarser timestep: the rounds it sits out launch the other alone (its own kernel),
    the rounds both run fused -- and the results are the unfused run's."""
    def run(fuse):
        torch.manual_seed(0)
        network, pops = build(counted=True)
        pops["I"].timestep = 0.2  # (E's unset: the network's resolution, for the history depth too)
        for pop in pops.values():
            pop.potential = torch.normal(-52.0, 4.0, pop.potential.shape)
            for conn in pop.incoming:
                conn.delay = 0.5
        network.run_stepped(0.2)
        network.fuse_rounds = fuse
        rounds = network.plan(max_launches=10)
        mixed = sum(1 for r in rounds if len(r) == 1)
        network.run_planned(max_launches=10)
        for pop in pops.values():
            pop.check()
        launches = network.executor.fused.launches if network.executor.fused is not None else 0
        return ({(n, a): t.detach().cpu().clone() for n, p in pops.items() for a, t in p.runtime.state.items()},
                launches, mixed, len(rounds))
    state, _, _, _ = run(False)
    state_f, launches, mixed, n_rounds = run(True)
    assert 0 < mixed < n_rounds and launches == n_rounds - mixed
    _same_state(state, state_f)

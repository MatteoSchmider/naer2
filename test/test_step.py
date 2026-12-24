"""
Network.step (Executor.advance, naer2/graph.py): every round starting in [T, T + dt), T where the simulation
resumes -- windows planned whole on a fixed grid, captured once per shape, run in pieces as far as each step
reaches. Its results are one step's up to the same time (whole windows), bit for bit, however the steps cut
the windows:

  counted   a window whose every round runs the same populations (mini_ei): blocks of 2^j rounds wherever the
            window stands (the kernels' entry index from the window's round counter, fused.py _entry_index)
  aligned   a window whose rounds differ (I at a coarser timestep): blocks at multiples of their size

-- and through a stop inside a piece (a ring too small: the piece's runs rerun, the ring grown), and through the
host reading the state between pieces (the window's extent sealed, its statuses judged, the window going on).
"""

import pytest
import torch

import naer2.graph as GR
import naer2.sim.ledger as LG
from test.networks.PD14.connection import PD14_connection
from test.networks.mini_ei import build
from test.test_fusion import _delivered

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a real GPU (CUDA/ROCm) to launch the kernels"
)

W = 8  # (rounds a window: mini_ei's rounds are its delay's, 0.5 ms -- 40 rounds in 20 ms, five windows)
STEPS = [0.5, 1.5, 3.0, 0.7, 2.3, 4.0, 0.2, 1.0, 7.0, 0.4, 4.0]


def _network(coarse: bool, small: bool):
    torch.manual_seed(0)
    network, pops = build(counted=True)
    if coarse:  # (I every other round of E's: the rounds differ, the window's blocks aligned)
        pops["I"].timestep = 1.0
    for pop in pops.values():
        pop.potential = torch.normal(-52.0, 4.0, pop.potential.shape)
        for conn in pop.incoming:
            conn.delay = 0.5
    network.step_window = W
    if small:  # E's arena at its minimum: 4-record blocks, nothing for spikes in flight -- its runs stop
        pops["E"].ring_block, pops["E"].ring_in_flight = 4, 0.0
    return network, pops


def _state(pops) -> dict:
    for pop in pops.values():
        pop.check()
        pop.runtime.settle()
    return {(n, a): t.detach().cpu().clone() for n, p in pops.items() for a, t in p.runtime.state.items()}


def _whole(coarse: bool, until: float):
    """The reference: one step to until -- whole windows of W rounds (each its own graph), the last cut at
    until."""
    network, pops = _network(coarse, small=False)
    rounds = network.step(until)
    return _state(pops), rounds


def _pieces(coarse: bool, small: bool = False, read_between: bool = False):
    network, pops = _network(coarse, small)
    rounds = 0
    for i, dt in enumerate(STEPS):
        rounds += network.step(dt)
        if read_between and i % 3 == 1:  # (the host reads the state: the pending runs judged, mid-window)
            _state(pops)
    graph = next(iter(network.executor.graphs.values()))
    return network, pops, rounds, graph


def _equal(a: dict, b: dict) -> None:
    for key in a:
        assert torch.equal(a[key], b[key]), f"{key}: differs by {float((a[key] - b[key]).abs().max()):.3g}"


@pytest.mark.parametrize("coarse", [False, True], ids=["counted", "aligned"])
def test_pieces_are_the_whole_windows(coarse):
    network, pops, rounds, graph = _pieces(coarse)
    assert graph.counted != coarse
    until = network.executor.resume_time()
    state, rounds_w = _whole(coarse, until)
    assert rounds == rounds_w and rounds > 3 * W
    assert _delivered(state)
    _equal(state, _state(pops))


def test_a_stop_inside_a_piece_is_rerun():
    network, pops, rounds, _ = _pieces(coarse=False, small=True)
    rt = pops["E"].runtime
    assert rt.recovery.recoveries and rt.sizer.stops and rt.sizer.growths, "E's ring stopped a run and grew"
    state, rounds_w = _whole(False, network.executor.resume_time())
    assert rounds == rounds_w
    _equal(state, _state(pops))


def test_a_population_s_attrs_read_after_a_stopped_piece_are_the_simulated_ones():
    """A run stops inside the first piece (E's ring at its minimum): the window's later rounds skip until the host
    reruns them. pop.<attr> right after the step -- no settle by the caller -- settles first (Population.
    __getattr__): the values the whole windows' run has at the same round, not the stalled ones."""
    network, pops = _network(coarse=False, small=True)
    network.step(2.0)  # (a piece: E stops in it, the window goes on to its end later)
    got = {(n, a): getattr(p, a).detach().cpu().clone() for n, p in pops.items() for a in p.runtime.state}
    rt = pops["E"].runtime
    assert rt.sizer.stops and rt.recovery.recoveries, "E stopped a run in the piece -- and the read recovered it"
    state, _ = _whole(False, network.executor.resume_time())
    _equal(state, got)
    assert pops["E"].potential is rt.state["potential"]  # (the runtime's tensor itself)


def test_a_stop_is_recovered_at_the_next_step():
    """A run stops inside a piece: the next step notices it (the stop word as the blocks copied it to the host:
    Recovery.stopped -- no read of the state needed) and recovers before going on, not at the window's end."""
    network, pops = _network(coarse=False, small=True)
    network.step(2.0)
    torch.cuda.synchronize()  # (the piece done: its copy of the stop word landed)
    rt = pops["E"].runtime
    r0 = rt.recovery.recoveries  # (the device's recovery: counted over every network on it)
    assert rt.recovery.stopped() and not rt.sizer.stops
    network.step(0.5)  # (still inside the first window: W rounds of 0.5 ms)
    assert rt.recovery.recoveries > r0 and rt.sizer.stops and network.executor.partial is not None
    assert not rt.recovery.stopped()
    state, _ = _whole(False, network.executor.resume_time())
    _equal(state, _state(pops))


def test_reading_the_state_between_pieces(monkeypatch):
    """The pending runs judged mid-window: the window's extent sealed (its statuses copied then), the next piece
    a new extent of the same window -- the reruns' journal in launch order."""
    seals = []
    seal = LG.Extent.seal
    monkeypatch.setattr(LG.Extent, "seal", lambda self: (seals.append(self.m), seal(self))[1])
    network, pops, rounds, _ = _pieces(coarse=False, read_between=True)
    assert any(m % W for m in seals), "an extent sealed inside its window"
    state, rounds_w = _whole(False, network.executor.resume_time())
    assert rounds == rounds_w
    _equal(state, _state(pops))


def test_a_step_to_a_windows_end_plans_no_further():
    """A step ending where its window ends: the next window not planned (nothing committed the step doesn't
    run) -- and the next step starts it."""
    network, pops = _network(coarse=False, small=False)
    assert network.step(W * 0.5) == W
    assert network.executor.partial is None and network.executor.resume_time() == pytest.approx(W * 0.5)
    assert network.step(0.5) == 1 and network.executor.partial is not None


@pytest.mark.parametrize("n", [1, 7, 8, 100, 128])
def test_blocks_cover_a_piece_exactly(n):
    for m0 in range(n):
        for m1 in range(m0 + 1, n + 1):
            for blocks, aligned in ((GR.cover(m0, m1, n), True), (GR.digits(m0, m1, n), False)):
                p = m0
                for a, s in blocks:
                    assert a == p and (a, s) == (0, n) or (s & (s - 1)) == 0 and (not aligned or a % s == 0)
                    p += s
                assert p == m1
                assert len(blocks) <= (2 if aligned else 1) * max(n.bit_length(), 1)


def test_time_is_where_the_simulation_stands():
    """network.time after step(dt) from T: the first round at or past T + dt (the window's plan committed
    further: network.t, the scheduling time, at its end)."""
    network, _ = _network(coarse=False, small=False)
    network.step(1.2)  # (rounds 0, 0.5, 1.0)
    assert network.time == pytest.approx(1.5) and network.t == pytest.approx((W - 1) * 0.5)
    network.step(1.0)  # (1.5, 2.0)
    assert network.time == pytest.approx(2.5)


def test_finish_window_and_steps_by_rounds():
    """finish_window after a step that ended inside a window: the window's remaining rounds (its plan is
    committed); step(rounds=n): the next n rounds -- the rounds are the whole windows'."""
    network, pops = _network(coarse=False, small=False)
    assert network.step(1.2) == 3
    assert network.finish_window() == W - 3 and network.finish_window() == 0
    assert network.step(rounds=W + 2) == W + 2 and network.step(rounds=W - 2) == W - 2
    assert network.executor.partial is None and network.time == pytest.approx(3 * W * 0.5)
    state, rounds = _whole(False, 3 * W * 0.5)
    assert rounds == 3 * W
    _equal(state, _state(pops))


def test_assigning_state_mid_window_takes_effect_at_the_next_round():
    """pop.attr = value between steps, inside a window: copied into the runtime's tensor (stream-ordered after
    the rounds launched), so the window goes on with it -- no capture again -- and the result is the whole
    windows' with the same assignment between the same rounds."""
    def run(pieces: bool):
        network, pops = _network(coarse=False, small=False)
        if pieces:
            network.step(1.4)  # (3 rounds: inside the first window)
        else:  # (a window of 3 rounds: the assignment between windows, the runtime's tensor replaced)
            network.step_window = 3
            network.step(rounds=3)
            network.step_window = W
        pops["E"].potential = torch.full(pops["E"].potential.shape, -50.0)  # (near threshold: E fires)
        if pieces:
            for dt in (2.0, 3.3, 4.0):
                network.step(dt)
            captures = network.executor.captures
            until = network.time
        else:
            until = 0.5 * (3 + 4 + 7 + 8)
            network.step(until - network.time)
            captures = None
        return _state(pops), captures, until

    state_p, captures, until = run(True)
    state_w, _, until_w = run(False)
    assert captures == 1 and until == pytest.approx(until_w)
    _equal(state_w, state_p)


def test_adding_a_population_mid_window_raises():
    """A population merged in while a window is run in part: the window's plan is committed without it, so
    neither the next step nor finish_window can go on (finish the window before changing the network). (A
    connection added between populations that have runtimes isn't picked up at all yet: TODO.md.)"""
    from test.networks.PD14.counted import PD14_counted
    network, pops = _network(coarse=False, small=False)
    network.step(1.2)
    network += (PD14_counted(K_cortical=125) * 10).network
    with pytest.raises(RuntimeError, match="network changed"):
        network.step(1.0)
    with pytest.raises(RuntimeError, match="network changed"):
        network.finish_window()


def test_position_is_the_devices_mid_window():
    """Network.position: a population's last run launched -- mid-window from the window's schedule (the host's
    run ids and scheduling windows at the window's end then), before a window's first piece the one before it,
    after a whole window the committed one; runs_made reads the device's event state at it."""
    network, pops = _network(coarse=False, small=False)
    E = pops["E"]
    assert network.position(E).run_id == 0
    network.step(1.2)  # (rounds 0, 0.5, 1.0: E's runs 1-3)
    pos = network.position(E)
    assert (pos.run_id, pos.t_start, pos.t_end) == (3, pytest.approx(1.0), pytest.approx(1.5))
    assert E.runtime.run_id == W and network.runs_made(E) == 3
    network.step(0.5 * (W - 3))  # (to the window's end: committed again)
    assert network.executor.partial is None and network.position(E).run_id == W == E.runtime.run_id
    assert network.position(E).t_end == pytest.approx(0.5 * W) and network.runs_made(E) == W
    network.step(0.5)  # (the next window's first round)
    assert network.position(E).run_id == W + 1 and network.runs_made(E) == W + 1


def test_a_running_consumer_s_connections_are_fixed():
    """A consumer's incoming connections are built into its runtime (kernel, ring, links on the device) as it
    is: a connection into it, or a delay or weight of one, changed once it runs raises -- the network as it
    was -- instead of being ignored."""
    network, pops = _network(coarse=False, small=False)
    E, I = pops["E"], pops["I"]
    conn = next(iter(E.incoming))
    network.step(1.0)
    n_in = len(E.incoming)
    with pytest.raises(RuntimeError, match="already runs"):
        I >> PD14_connection(0.1) >> E
    assert len(E.incoming) == n_in
    with pytest.raises(RuntimeError, match="already runs"):
        conn.delay = 0.3
    with pytest.raises(RuntimeError, match="already runs"):
        conn.weight = torch.ones(conn.shape)
    network.step(1.0)  # (and it runs on)

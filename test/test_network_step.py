"""
Network.step() driving the fused kernels end to end: the horizon scheduling deciding who runs when (planned:
Network.plan), every run of a round launched with the round's id (a run reads its sources' earlier rounds
only), an event-driven consumer's runs gated -- launched at every time an arrival could be due, its kernel
skipping those with nothing due (fused.py _gate_skip) -- the history depth derived from the timesteps.

A clocked commanded source (test/nodes/commanded.py) fires once, at t = 0
(bare n2.spike(): at its window's start), into an event-driven commanded
consumer (update() assigns nothing: it runs when an arrival is due); the
consumer's receive adds up its links' weights in `current`.
"""

import pytest
import torch

from naer2.sim.scheduler import Scheduler

from test.networks.PD14.connection import PD14_connection
from test.nodes import commanded

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a real GPU (CUDA/ROCm) to launch the kernels"
)


def _net(delay, n_src=40, n_dst=60, seed=0):
    torch.manual_seed(seed)
    A, B = commanded() * n_src, commanded() * n_dst
    A.timestep = 1.0
    conn = A >> PD14_connection(0.3) >> B
    conn.weight = torch.rand(conn.shape)
    conn.delay = delay(conn) if callable(delay) else delay
    fires = torch.rand(n_src, generator=torch.Generator().manual_seed(seed + 1)) < 0.4
    A.fire_now = fires.float()  # consumed by A's first run, at t = 0
    return A.network, A, B, conn, fires


def _expected(conn, fires, n):
    offs, tgt = conn.fabric.topology.source_offsets, conn.fabric.topology.target_indices.long()
    weight = conn.fabric.weight.cpu().double()
    count, total = torch.zeros(n, dtype=torch.int64), torch.zeros(n, dtype=torch.float64)
    for s in fires.nonzero().flatten().tolist():
        count.index_add_(0, tgt[offs[s]:offs[s + 1]], torch.ones(int(offs[s + 1] - offs[s]), dtype=torch.int64))
        total.index_add_(0, tgt[offs[s]:offs[s + 1]], weight[offs[s]:offs[s + 1]])
    return count, total


def _delivered(B, conn, fires):
    count, total = _expected(conn, fires, 60)
    assert count.sum() > 0
    assert torch.equal(B.runtime.state["n_received"].cpu().long(), count)
    assert torch.allclose(B.current.cpu().double(), total, atol=1e-4)


def test_an_event_driven_consumer_runs_when_its_input_arrives():
    network, A, B, conn, fires = _net(0.5)
    network.step(0.4)
    assert int(B.runtime.state["n_received"].sum()) == 0  # the arrival (0.5) isn't due yet
    network.step(1.6)
    _delivered(B, conn, fires)
    A.check()
    B.check()


def test_later_per_link_arrivals_are_delivered_when_due():
    """Delays 0.5 and 2.5: the consumer's run at the earliest arrival (0.5) delivers the 0.5 links -- its window
    ends at its input bound, 1.5 -- and the 2.5 arrivals wait in its ring for the gated run at their slot's
    end (the source's later runs emit nothing)."""
    network, A, B, conn, fires = _net(lambda c: torch.where(torch.rand(c.shape) < 0.5, 0.5, 2.5))
    network.step(2.0)
    count, _ = _expected(conn, fires, 60)
    assert 0 < int(B.runtime.state["n_received"].sum()) < int(count.sum())  # the 0.5 links only, so far
    network.step(2.0)
    _delivered(B, conn, fires)


@pytest.mark.parametrize("delay", ["0.5", "0.5 and 2.5"])
def test_windows_gate_an_event_driven_consumer(delay):
    """The consumer's launches are gated -- one at every time an arrival could be due -- and its kernel runs
    only those with something due (fused.py: _gate_skip): A fires once, at t = 0, so B's runs made are one a
    delay (every link of a delay arrives at the same time; its run at t = 0, nothing due yet, skipped) --
    every link arrives, exactly, among many gated launches that skipped."""
    d = 0.5 if delay == "0.5" else (lambda c: torch.where(torch.rand(c.shape) < 0.5, 0.5, 2.5))
    network, A, B, conn, fires = _net(d)
    gated = sum(1 for launch in network.plan(until=4.0) for pop, *_, g in launch if pop is B and g)
    network.step(4.0)
    A.check()
    B.check()
    _delivered(B, conn, fires)
    made = network.runs_made(B)
    assert made == (1 if delay == "0.5" else 2) and gated > made


def _two_delay_net(seed=0):
    """Two sources into one consumer, each connection one homogeneous delay (0.5, 2.5): two delay classes."""
    torch.manual_seed(seed)
    A1, A2, B = commanded() * 40, commanded() * 30, commanded() * 60
    A1.timestep = A2.timestep = 1.0
    conns, fires = [], []
    for i, (A, d) in enumerate(((A1, 0.5), (A2, 2.5))):
        conn = A >> PD14_connection(0.3) >> B
        conn.weight = torch.rand(conn.shape)
        conn.delay = d
        f = torch.rand(len(A.shape), generator=torch.Generator().manual_seed(seed + 1 + i)) < 0.4
        A.fire_now = f.float()
        conns.append(conn)
        fires.append(f)
    return A1.network, B, conns, fires


def test_several_homogeneous_delays_through_the_network():
    """Several homogeneous delays end to end: the consumer's connections a queue each (SPIKES.md), its gated
    runs delivering each queue's arrivals when due (the 2.5 arrivals: only its queues hold them), every link
    delivered."""
    network, B, conns, fires = _two_delay_net()
    network.step(2.0)
    assert B.runtime.queues and B.runtime.ring.n_slots == 2  # (a queue per connection: SPIKES.md)
    first, _ = _expected(conns[0], fires[0], 60)
    assert int(B.runtime.state["n_received"].sum()) == int(first.sum())  # the 0.5 links only, so far
    network.step(2.0)
    B.check()
    count = sum(_expected(c, f, 60)[0] for c, f in zip(conns, fires))
    total = sum(_expected(c, f, 60)[1] for c, f in zip(conns, fires))
    assert torch.equal(B.runtime.state["n_received"].cpu().long(), count)
    assert torch.allclose(B.current.cpu().double(), total, atol=1e-4)


def _periodic_net(delays=(0.5,), period=0.7, seed=0):
    """An update()-only source with precise spike times and no timestep (test/nodes/periodic_source.py: each
    neuron at its phase, then every period) into event-driven consumers, one per delay."""
    from test.nodes import periodic_source

    torch.manual_seed(seed)
    A = periodic_source(period=period) * 50
    phases = 0.05 + 0.6 * torch.rand(50)
    A.next_spike = phases.clone()
    conns, Bs = [], []
    for d in delays:
        B = commanded() * 60
        conn = A >> PD14_connection(0.3) >> B
        conn.weight = torch.rand(conn.shape)
        conn.delay = d
        conns.append(conn)
        Bs.append(B)
    return A.network, A, Bs, conns, phases


def _periodic_expected(conn, phases, period, delay, until):
    """Per target, the links of every spike (phase + k period) arriving before `until`, and their weights."""
    offs, tgt = conn.fabric.topology.source_offsets, conn.fabric.topology.target_indices.long()
    weight = conn.fabric.weight.cpu().double()
    count, total = torch.zeros(60, dtype=torch.int64), torch.zeros(60, dtype=torch.float64)
    for s in range(len(phases)):
        n = 0
        while float(phases[s]) + period * n + delay < until - 1e-6:
            count.index_add_(0, tgt[offs[s]:offs[s + 1]], torch.ones(int(offs[s + 1] - offs[s]), dtype=torch.int64))
            total.index_add_(0, tgt[offs[s]:offs[s + 1]], weight[offs[s]:offs[s + 1]])
            n += 1
    return count, total


def test_a_source_runs_every_smallest_outgoing_delay():
    """BRUNEL.md, a source's derived timestep: an update() population without inputs or a timestep (a source)
    runs every smallest delay of its outgoing connections (0.3 here, of 0.3 and 0.5): its runs [t, t + 0.3),
    every spike at its exact time -- each consumer receives exactly the spikes arriving before its last window's end."""
    network, A, Bs, conns, phases = _periodic_net(delays=(0.5, 0.3))
    network.step(5.0)
    assert A.timestep is None and A._own_timestep() == 0.3
    assert network.runs_made(A) == round(network.position(A).t_end / 0.3)
    for B, conn, d in zip(Bs, conns, (0.5, 0.3)):
        B.check()
        count, total = _periodic_expected(conn, phases, 0.7, d, network.position(B).t_end)
        assert count.sum() > 1000
        assert torch.equal(B.runtime.state["n_received"].cpu().long(), count), (d, network.position(B))
        assert torch.allclose(B.current.cpu().double(), total, atol=1e-3)


def test_a_source_without_outgoing_delay_needs_a_timestep():
    from test.nodes import periodic_source

    A = periodic_source() * 10
    with pytest.raises(ValueError, match="set population.timestep"):
        A.network.step(1.0)


def test_an_event_driven_consumer_idle_longer_than_its_ring():
    """An event-driven consumer idle past its ring's length (its inputs arrive around 0.6, then 3.6; the ring:
    13 slots of 0.1): its next run starts from its own start, not its last run's end -- the slots between are
    empty, the later arrivals aren't far future (fused.py _run_from).
    (Idle much longer, it gets intake runs to keep up with its sources' histories: Scheduler.take.)"""
    network, A, (B,), (conn,), phases = _periodic_net(delays=(0.5,), period=3.0)
    network.step(5.0)
    B.check()
    assert B.runtime.ring.n_slots * B.runtime.ring.slot_width < 2.0
    count, total = _periodic_expected(conn, phases, 3.0, 0.5, network.position(B).t_end)
    assert int(count.sum()) == 2 * len(conn.fabric.topology)  # (both spikes of every source)
    assert torch.equal(B.runtime.state["n_received"].cpu().long(), count)
    assert torch.allclose(B.current.cpu().double(), total, atol=1e-3)


def test_tensors_move_to_the_network_device_lazily():
    network, A, B, _, _ = _net(0.5)
    assert A.fire_now.device.type == "cpu"
    network.step(1.0)
    assert A.fire_now.device.type == network.device.type
    assert B.current.device.type == network.device.type


def test_the_history_depth_follows_the_timesteps():
    """A source running every 0.1 read by a consumer every 0.5: up to five of
    its runs pile up between two reads -- depth 2 + 5 for every population."""
    torch.manual_seed(0)
    A, B = commanded() * 20, commanded() * 20
    A.timestep, B.timestep = 0.1, 0.5
    conn = A >> PD14_connection(0.3) >> B
    conn.weight = torch.rand(conn.shape)
    conn.delay = 0.5
    A.network.step(1.0)
    assert A.runtime.history.K == B.runtime.history.K == 7
    A.check()
    B.check()


def test_every_run_of_a_round_carries_its_id(monkeypatch):
    """Every run's entry carries its round's id (word 1): the windows' launches numbered 1, 2, ... on, across
    windows -- every run of a launch the same id."""
    import naer2.graph as graph

    network, A, B, _, _ = _net(0.5)
    network.step_window = 4
    ids, replay = [], graph.WindowGraph.replay

    def spy(self, schedule, rounds=None):  # (each window's entries, once: as it starts)
        if rounds is None or rounds[0] == 0:
            ids.extend({int(schedule.rows[id(pop._runtime)][i, 1]) for pop, i, _ in runs}
                       for runs in schedule.launches)
        return replay(self, schedule, rounds)

    monkeypatch.setattr(graph.WindowGraph, "replay", spy)
    network.step(6.0)
    network.finish_window()
    assert len(ids) > 4 and all(len(launch) == 1 for launch in ids)  # (one id a launch)
    assert [next(iter(launch)) for launch in ids] == list(range(1, len(ids) + 1)) == list(range(1, network.round_id + 1))


def _slow_consumer(monkeypatch, per_link: bool, depth: int):
    """A source spiking on every neuron every 0.1 ms until 2 ms into an event-driven consumer it reaches after
    3 ms (per_link: 3.0-3.2 ms a link, the slotted ring; else one delay, a queue) -- ~30 of its runs before
    the consumer's first read, at history depth `depth` (Network.history_depth), run to 6 ms: everything
    arrived. Returns (the consumer's links received per neuron, its intake runs, the source's history
    depth, the connection's links)."""
    from test.nodes import clock_source_until

    torch.manual_seed(0)
    A, B = clock_source_until(t_stop=2.0) * 20, commanded() * 30
    A.timestep = 0.1
    conn = A >> PD14_connection(0.3) >> B
    conn.weight = torch.rand(conn.shape)
    conn.delay = 3.0 + (0.1 * torch.randint(0, 3, conn.shape, generator=torch.Generator().manual_seed(1)).float()
                        if per_link else 0.0)
    network = A.network
    network.history_depth = depth
    intake = []
    take = Scheduler.take

    def spy(states, t):  # (an intake run: the consumer's, before any arrival -- 3 ms -- is due)
        runs = take(states, t)
        intake.extend(r for r in runs if r[0] is B and 0 < r[1] < 2.95)
        return runs

    monkeypatch.setattr(Scheduler, "take", staticmethod(spy))
    network.step(6.0)
    A.check()
    B.check()
    assert B.runtime.queues != per_link
    return B.runtime.state["n_received"].cpu().long(), len(intake), A.runtime.history.K, len(conn.fabric.topology)


@pytest.mark.parametrize("per_link", [False, True], ids=["queues", "slotted"])
def test_a_slow_event_driven_consumer_takes_in_every_run_at_any_history_depth(monkeypatch, per_link):
    """An event-driven consumer reads its source only when it runs; where the source's history would clear a
    run it hasn't taken in, it gets an intake run (Scheduler.take: gated -- its kernel pulls, delivering
    nothing when nothing is due). Whatever the depth -- 3 (an intake run every round) to 16 -- every link
    arrives as with a history deep enough to need none (64), and nothing overruns (check())."""
    want, n_intake, K, n_links = _slow_consumer(monkeypatch, per_link, 64)
    assert n_intake == 0 and K == 64
    assert int(want.sum()) == 19 * n_links  # (every link of every run spiking: send at its window's end, < 2 ms)
    for depth in (3, 4, 8, 16):
        got, n_intake, K, _ = _slow_consumer(monkeypatch, per_link, depth)
        assert K == depth and n_intake > 0, depth
        assert torch.equal(got, want), depth


# ------------------------------------------------------------ gaps (fail until closed)


def test_a_receive_reading_no_edge_attr_loads_none():
    """A consumer whose receive reads no edge attr (ed_relay: counts its links) -- the delivery stages no
    per-link attr (fused.py _attrs_at, STAGE_W off: no load, no table) and every link still arrives once."""
    from test.nodes.ed_relay import ed_relay
    torch.manual_seed(0)
    A, B = commanded() * 40, ed_relay() * 60
    A.timestep = 1.0
    conn = A >> PD14_connection(0.3) >> B
    conn.delay = 0.5
    fires = torch.rand(40, generator=torch.Generator().manual_seed(1)) < 0.4
    A.fire_now = fires.float()
    assert "BLOCK, False, T_A" in B.fused_kernel().source  # (the delivery: no per-link attr staged)
    A.network.step(2.0)
    offs, tgt = conn.fabric.topology.source_offsets, conn.fabric.topology.target_indices.long()
    count = torch.zeros(60)
    for s in fires.nonzero().flatten().tolist():
        count.index_add_(0, tgt[offs[s]:offs[s + 1]], torch.ones(int(offs[s + 1] - offs[s])))
    assert count.sum() > 0
    assert torch.equal(B.count.cpu(), count)

"""
Populations on the fused kernel's runtime (naer2/population.py: run(),
fused_kernel(), runtime; TODO.md, runtime integration step 3), built
through the DSL and run directly -- no Network: the kernel generated from
their hooks, their dynamic attrs as the runtime's state, their incoming
connections' simulation topologies from Fabric.simulation.
"""

import math
import warnings

import pytest
import torch

from test.networks.PD14.connection import PD14_connection
from test.networks.PD14.neuron import PD14_neuron
from test.networks.PD14.poisson import PD14_poisson
from naer2.sim.recovery import recovery
from test.nodes import commanded

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a real GPU (CUDA/ROCm) to launch the kernel"
)


def _pair(n_src=300, n_dst=500, seed=0, consumer=None):
    """A commanded source into a consumer (commanded by default: it counts what it receives -- n_received, the
    weights' sum in current)."""
    torch.manual_seed(seed)
    src, dst = commanded() * n_src, (consumer or commanded()) * n_dst
    conn = src >> PD14_connection(0.1) >> dst
    conn.weight = torch.rand(conn.shape)
    conn.delay = 0.2
    dst.resolution = 0.1
    return src, dst, conn


def _expected(conn, fires, n):
    """Per target: links of the firing sources, and the sum of their weights."""
    offs, tgt = conn.fabric.topology.source_offsets, conn.fabric.topology.target_indices.long()
    weight = conn.fabric.weight.cpu().double()
    count, total = torch.zeros(n, dtype=torch.int64), torch.zeros(n, dtype=torch.float64)
    for s in fires.nonzero().flatten().tolist():
        count.index_add_(0, tgt[offs[s]:offs[s + 1]], torch.ones(int(offs[s + 1] - offs[s]), dtype=torch.int64))
        total.index_add_(0, tgt[offs[s]:offs[s + 1]], weight[offs[s]:offs[s + 1]])
    return count, total


def test_a_population_runs_its_generated_kernel():
    """The source fires once (round 0); its links reach the consumer in round
    2 (0.2 ms delay) -- every one, with its weight, nothing earlier."""
    src, dst, conn = _pair()
    fires = torch.rand(300, generator=torch.Generator().manual_seed(1)) < 0.3
    for r in range(4):
        t = round(1.0 + 0.1 * r, 6)
        src.fire_now = fires.float() if r == 0 else torch.zeros(300)
        src.run(t, t + 0.1, round_id=r)
        dst.run(t, t + 0.1, round_id=r)
        src.check()
        dst.check()
        if r == 0:
            assert sorted(node for _, node in src.emitted()) == fires.nonzero().flatten().tolist()
            assert src._emission_summary() == (int(fires.sum()), pytest.approx(1.0))
        if r < 2:
            assert int(dst.runtime.state["n_received"].sum()) == 0, r
    count, total = _expected(conn, fires, 500)
    assert count.sum() > 0
    assert torch.equal(dst.runtime.state["n_received"].cpu().long(), count)
    assert torch.allclose(dst.runtime.state["current"].cpu().double(), total, atol=1e-4)


def test_the_state_is_the_population_s_own():
    """A dynamic attr is the runtime's state tensor -- what the kernel writes,
    the attr shows -- and assigning one afterwards swaps the runtime's too."""
    src, dst, _ = _pair(consumer=PD14_neuron(K_cortical=2000))
    dst.potential = torch.full((500,), -60.0)
    dst.run(1.0, 1.1, round_id=0)
    assert dst.potential is dst.runtime.state["potential"]
    assert not torch.all(dst.potential == -60.0)  # the update ran on it
    dst.potential = torch.full((500,), -70.0)
    assert dst.runtime.state["potential"] is dst.potential and dst.potential.is_cuda
    dst.run(1.1, 1.2, round_id=1)
    assert not torch.all(dst.potential == -70.0)


def test_a_population_without_connections():
    """The thalamic Poisson population: no incoming connections, no receive."""
    T = PD14_poisson(rate=0.12, t_start=1.0, t_stop=2.0) * 902
    total = 0
    for r in range(10):
        t = round(1.0 + 0.1 * r, 6)
        T.run(t, t + 0.1, round_id=r)
        total += len(T.emitted())
    T.check()
    assert total > 902  # all at the start, then ~0.12 per ms
    assert torch.all(T.next_spike >= 1.0) and T.next_spike is T.runtime.state["next_spike"]


@pytest.mark.parametrize("chunk", [1, 16], ids=["chunk1", "chunk16"])
def test_a_run_too_large_for_its_ring_stops_and_reruns(chunk):
    """Every group's arena at its minimum (4-record blocks: per slot its
    reserved ones and a partly used one). The burst's intake doesn't fit: that run stops with
    nothing committed, so does every run after it (the source's, the
    consumer's), the ring grows to the run's need x grow_to once the device
    is idle, and every stopped run runs again -- every link delivered,
    exactly, nothing lost, no warning; the rounds after it too (each rerun
    with its own commands). The reruns in chunks (Recovery.rerun_chunk; 1: every run one, a rerun that stops
    again going on from its own run)."""
    src, dst, conn = _pair()
    dst.ring_block, dst.ring_in_flight = 4, 0.0
    rec = recovery("cuda")
    default, rec.rerun_chunk = rec.rerun_chunk, chunk
    try:
        _stop_and_rerun(src, dst, conn)
    finally:
        rec.rerun_chunk = default


def _stop_and_rerun(src, dst, conn):
    # the burst, then a different pattern every round right after it: the runs stopped behind the burst's
    # intake are rerun with the commands they were launched with, not the later ones
    pattern = {r: torch.rand(300, generator=torch.Generator().manual_seed(2 + r)) < (0.3 if r == 0 else 0.01)
               for r in (0, 1, 2, 4)}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # (a lost link warns)
        for r in range(8):
            t = round(1.0 + 0.1 * r, 6)
            src.fire_now = pattern.get(r, torch.zeros(300, dtype=torch.bool)).float()
            src.run(t, t + 0.1, round_id=r)
            dst.run(t, t + 0.1, round_id=r)
            if r == 0:
                start = dst.runtime.ring.n_blocks
                for rt in (src.runtime, dst.runtime):  # a stop noticed late: only once the status slots run out
                    judge = rt.ledger.judge_pending
                    rt.ledger.judge_pending = lambda wait, judge=judge: judge(wait) if wait else None
        dst.check()
    rt = dst.runtime
    assert rt.sizer.stops and rt.sizer.growths
    assert rt.ring.n_blocks > start
    count = sum(_expected(conn, p, 500)[0] for p in pattern.values())
    assert int(count.sum()) > 0
    assert torch.equal(rt.state["n_received"].cpu().long(), count)


def test_a_burst_over_several_slots_shares_its_group_s_log():
    """A burst past every cell's blocks (4-record blocks, a large arena: no stop), its links over four delays
    (0.2-0.5 ms: two slots a group and more): the run writes what its cells don't hold into the group's one overflow
    log -- the slots' entries interleaved, each tagged with its slot and position -- and moves them into the
    cells' new blocks (fused.py _arena_fixup). Every link arrives, exactly; the group logged more than any
    one cell could have (it reports the group's total: the sizer sizes the log per group)."""
    src, dst, conn = _pair()
    conn.delay = 0.2 + 0.1 * torch.randint(0, 4, conn.shape, generator=torch.Generator().manual_seed(8)).float()
    dst.ring_block, dst.ring_in_flight = 4, 4.0  # (4x every segment once: a large arena)
    burst = torch.rand(300, generator=torch.Generator().manual_seed(9)) < 0.3
    logged = 0
    for r in range(8):
        t = round(1.0 + 0.1 * r, 6)
        src.fire_now = (burst if r == 0 else torch.zeros(300, dtype=torch.bool)).float()
        src.run(t, t + 0.1, round_id=r)
        dst.run(t, t + 0.1, round_id=r)
        dst.runtime.settle()
        if r == 1:  # (the burst's intake)
            ring = dst.runtime.ring
            logged = int((ring.stats[:, 1] & 0xFFFFFF).max())  # (bits 24 on: a need)
            per_cell = ring.nblk.view(ring.n_groups, ring.n_slots)  # (the cells' blocks after the fix-up)
            assert int((per_cell > 2).sum(1).max()) >= 2, "the burst outgrew several cells of a group"
    dst.check()
    rt = dst.runtime
    assert not rt.sizer.stops and logged > 0
    count, _ = _expected(conn, burst, 500)
    assert torch.equal(rt.state["n_received"].cpu().long(), count)


def test_delays_over_256_buckets_arrive_exactly():
    """Per-link delays over 40 ms at the 0.1 ms resolution: past 256 delay buckets, a segment's bucket two bytes
    (SimulationTopology.seg_bucket; the pull reads the width off the plan's n_buckets) -- every link of a
    burst arrives, exactly."""
    src, dst, conn = _pair()
    delay = 0.2 + 0.1 * torch.randint(0, 400, conn.shape, generator=torch.Generator().manual_seed(10)).float()
    conn.delay = delay
    burst = torch.rand(300, generator=torch.Generator().manual_seed(11)) < 0.1
    offs, tgt = conn.fabric.topology.source_offsets, conn.fabric.topology.target_indices.long()
    delay = delay.reshape(-1)

    def arrived_by(d_max):  # per target, the burst's links with a delay below d_max
        n = torch.zeros(500, dtype=torch.int64)
        for s_ in burst.nonzero().flatten().tolist():
            sel = delay[offs[s_]:offs[s_ + 1]] < d_max
            n.index_add_(0, tgt[offs[s_]:offs[s_ + 1]][sel], torch.ones(int(sel.sum()), dtype=torch.int64))
        return n

    for r in range(410):
        t = round(1.0 + 0.1 * r, 6)
        src.fire_now = (burst if r == 0 else torch.zeros(300, dtype=torch.bool)).float()
        src.run(t, t + 0.1, round_id=r)
        dst.run(t, t + 0.1, round_id=r)
        if r == 200:  # (20 ms in: each link on time -- its bucket read right -- give or take the slot at hand)
            dst.runtime.settle()
            mid = dst.runtime.state["n_received"].cpu().long()
            assert bool((arrived_by(19.95) <= mid).all()) and bool((mid <= arrived_by(20.25)).all())
    dst.check()
    topo = dst.runtime.plan.topologies[0]
    assert topo.n_buckets > 256 and topo.bucket_bits == 16
    count, _ = _expected(conn, burst, 500)
    assert torch.equal(dst.runtime.state["n_received"].cpu().long(), count)


def test_pairs_past_256_links_take_two_byte_offsets():
    """512-neuron groups and a dense connection: a source's links into one group (its pair) past 256, several
    delay buckets a pair -- a segment's offset in its pair two bytes (SimulationTopology.seg_off; the pull
    reads the width off the plan) -- and every link of a burst arrives at its target in its round, exactly."""
    torch.manual_seed(0)
    src, dst = commanded() * 300, commanded() * 600
    dst.group_size = 512
    conn = src >> PD14_connection(0.9) >> dst
    conn.weight = torch.rand(conn.shape)
    delay = 0.25 + 0.1 * torch.randint(0, 4, conn.shape, generator=torch.Generator().manual_seed(12)).float()
    conn.delay = delay
    dst.resolution = 0.1
    burst = torch.rand(300, generator=torch.Generator().manual_seed(13)) < 0.1
    for r in range(8):
        t = round(1.0 + 0.1 * r, 6)
        src.fire_now = (burst if r == 0 else torch.zeros(300, dtype=torch.bool)).float()
        src.run(t, t + 0.1, round_id=r)
        dst.run(t, t + 0.1, round_id=r)
        dst.runtime.settle()
        if r == 0:  # (each segment's links in the run covering its bucket's arrival, 1.0 + its mean delay: the
            # host's reading of the layout, SimulationTopology.segments, against the kernel's)
            topo = dst.runtime.plan.topologies[0]
            mean, target = topo.bucket_mean.tolist(), topo.link_target.long().tolist()
            due = {}
            fired = set(burst.nonzero().flatten().tolist())
            for s_, g, b, lo, hi in topo.segments():
                if s_ in fired:
                    k = int(torch.floor((torch.tensor(1.0) + torch.tensor(mean[b])) / torch.tensor(0.1)))
                    due.setdefault(k - 10, []).extend(g * 512 + (target[l] & 0xFFFF) for l in range(lo, hi))
            want = torch.zeros(600, dtype=torch.int64)
        for x in due.get(r, []):
            want[x] += 1
        assert torch.equal(dst.runtime.state["n_received"].cpu().long(), want), r
    dst.check()
    topo = dst.runtime.plan.topologies[0]
    assert topo.group_size == 512 and topo.offset_bits == 16
    count, total = _expected(conn, burst, 600)
    assert torch.equal(dst.runtime.state["n_received"].cpu().long(), count)
    assert torch.allclose(dst.runtime.state["current"].cpu().double(), total, atol=1e-3)


def test_a_ring_arena_shrinks_back_and_keeps_what_it_holds():
    """An arena larger than the runs need (here: started at every incoming
    link) shrinks once their need stays below 0.4 of it (need x grow_at
    < half the size) for shrink_window runs -- to grow_to x the need -- and
    keeps what it holds: a burst taken in before the shrink (2 ms delay) and
    delivered after it arrives exactly."""
    src, dst, conn = _pair()
    conn.delay = 2.0
    dst.ring_block, dst.ring_in_flight = 4, 4.0  # (4x every segment once: a large arena)
    burst = torch.rand(300, generator=torch.Generator().manual_seed(3)) < 0.05
    for r in range(30):
        t = round(1.0 + 0.1 * r, 6)
        src.fire_now = (burst if r == 1 else torch.zeros(300, dtype=torch.bool)).float()
        src.run(t, t + 0.1, round_id=r)
        dst.run(t, t + 0.1, round_id=r)
        if r == 0:
            dst.runtime.sizer.shrink_window = 5
            start = dst.runtime.ring.n_blocks
    dst.check()
    rt = dst.runtime
    shrinks = [r for r in rt.sizer.resizes if r[1] < start]
    assert shrinks and 3 <= shrinks[0][0] < 21  # between the burst's intake and its delivery
    assert not [g for g in rt.sizer.growths if g[1] == "arena"]  # (the burst may outgrow the log: a stop, a rerun)
    count, _ = _expected(conn, burst, 500)
    assert int(count.sum()) > 0
    assert torch.equal(rt.state["n_received"].cpu().long(), count)


@pytest.mark.parametrize("queues", [False, True], ids=["slotted", "queues"])
def test_a_shrink_below_the_blocks_in_use_loses_links_and_runs_on(queues):
    """The lost path (never asked for by the runtime: only a shrink below the blocks in use takes it): a burst
    taken in (in the ring for three runs and more), then the arena shrunk to half of them -- the blocks that don't
    fit marked missing, the lost flag up. Delivery skips the missing ones and frees the rest compacted (fused.py
    _free_blocks: the free stacks never hold a -1), part of the burst arrives, none
    twice; a later burst arrives exactly; check() reports the loss. The slotted ring (per-link delays 0.3 /
    0.4 ms), and a queue (one delay, 0.3 ms: the shrink drops its lost blocks from its table, its head and tail
    moved down past them -- Ring.resize: a queue is consumed in order, as a prefix, and never holds a hole)."""
    src, dst, conn = _pair()
    conn.delay = 0.3 if queues else \
        0.3 + 0.1 * (torch.rand(conn.shape, generator=torch.Generator().manual_seed(7)) < 0.5).float()
    dst.ring_block, dst.ring_in_flight = 4, 4.0  # (4x every segment once: a large arena)
    burst = torch.rand(300, generator=torch.Generator().manual_seed(5)) < 0.3
    later = torch.rand(300, generator=torch.Generator().manual_seed(6)) < 0.05
    for r in range(12):
        t = round(1.0 + 0.1 * r, 6)
        src.fire_now = (burst if r == 0 else later if r == 6 else torch.zeros(300, dtype=torch.bool)).float()
        src.run(t, t + 0.1, round_id=r)
        dst.run(t, t + 0.1, round_id=r)
        rt = dst.runtime
        if r == 0:
            assert rt.queues == queues
            rt.sizer.shrink_window = 1 << 30
        if r == 1:  # the burst in the ring (round 1's pull), arriving at 1.3
            rt.settle()
            ring = rt.ring
            floor = ring.n_slots * (ring.keep + 1) + 1  # (the sizer's floor: RingSizer._floors)
            in_use = int(ring.stats[:, 0].max())
            assert in_use // 2 > floor  # (half the blocks in use, past the floor: some kept, some lost)
            ring.resize(n_blocks=in_use // 2)
            assert int(ring.lost[0]) == 1
        if r == 5:  # the burst delivered (or lost), the later one not fired yet
            rt.settle()
            mid = rt.state["n_received"].cpu().long()
    rt.settle()
    count, _ = _expected(conn, burst, 500)
    assert 0 < int(mid.sum()) < int(count.sum()) and bool((mid <= count).all())
    assert torch.equal(rt.state["n_received"].cpu().long() - mid, _expected(conn, later, 500)[0])
    with pytest.raises(RuntimeError, match="lost links"):
        dst.check()


# ------------------------------------------------------------ gaps (fail until closed)


def test_populations_draw_their_own_random_numbers():
    """random.random() draws from the population's own stream (Population.seed:
    RandomLoweringTransformer) -- two populations different by default, the
    same when their seeds are set equal."""
    A = PD14_poisson(rate=0.5, t_start=1.0, t_stop=2.0) * 500
    B = PD14_poisson(rate=0.5, t_start=1.0, t_stop=2.0) * 500
    for pop in (A, B):
        pop.run(1.0, 1.1, round_id=0)  # every neuron fires at the start, then draws its next spike
    assert not torch.equal(A.next_spike, B.next_spike)
    C = PD14_poisson(rate=0.5, t_start=1.0, t_stop=2.0) * 500
    C.seed = A.seed
    C.run(1.0, 1.1, round_id=0)
    assert torch.equal(A.next_spike, C.next_spike)

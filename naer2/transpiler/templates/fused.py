"""
The fused kernel's template: one launch per population and run -- intake,
delivery, update, send and emission in one Gluon kernel, one program per
group. This module is the FIXED part, written by hand and optimized (what
limits optimizing it further: limitations.md, next to this file); the hooks
come in from outside: a kernel entry (generated from a population's hooks,
naer2/transpiler/templates/fused_template.py, or written by hand --
test/fused_reference.py, the reference) calls

  _pull(...)                  phase 1, no user code at all
  _deliver(state, RECEIVE)    phase 2, RECEIVE(state, hit, time, w, srcword,
                              ectx, nodes) -> state a constexpr gluon.jit
                              function, state the tuple of node attrs
                              receive touches; ectx, nodes: for its
                              n2.spike() (_emit_delivered, D-3)
  (update, send: the entry's own code, then)
  _emit_spikes(fires, e)      one n2.spike() site's spikes into the history,
                              then _emit_close() once

 Intake is PULLED: every program takes in its own group's entries
itself, so no program depends on another within the launch (a push intake
appending into any group's ring would need a grid-wide barrier before
delivery).

Per program (group g):
  1. pull intake: for every incoming connection, the runs of its source
     since this consumer last read it (naer2/history.py: slots
     tagged with an earlier round, run id past the last-read id); per spike
     g's segments among the source's (sorted by (group, bucket)) through
     the topology's group directory, every link of them one 16-byte record
     (e, source word, link index, target) in its slot's run of g's ring
     (naer2/ring.py: past the blocks a run holds, into its cell's overflow
     log, moved into new blocks after the pull's last barrier -- see "the
     ring's arenas" below). One stream over every fresh run, in (earliest e,
     connection, run id) order, in blocks of spikes (each spike's run and
     its connection's pointers from read-only LDS tables), a record per
     segment (_pull): its slot by its arrival, or (every incoming
     connection one delay value) its connection's queue -- any sources.
  2. delivery: the due slots of g's ring in slot order, straight from the
     link records: STREAM records at a time, each one 128-bit load, its
     fields staged flat in LDS, walked U links per broadcast LDS read, every
     link received in order by its target lane (the scalar receive: lanes
     compare against the link's target, no cross-lane traffic); a
     delivered slot's blocks go back to the free stack, but for
     the ones it keeps (Ring.keep). Queues: merged by arrival, their segments walked in
     batches (_walk_batch).
  3. update and send (the entry's), emission into the history (flat list
     per run, no per-group sort: consumers order what they need themselves).

Contracts: a run reads source runs from earlier rounds only (round tags);
the last-read run ids are double-buffered by the consumer's run parity (all
programs read the same values); entries arriving before the ring position
go to its first undelivered slot (late), at or past N_SLOTS ahead are far
future (flag 1), lost links flag 0, uniform violations flag 2, a run the
ring is too small for stops (flag 3), a consumer falling behind its
sources' history raises the overrun flag.

`# GAP (...)` / `# LIMITATION (...)` comments mark open work and known
limitations, D-n the decisions in TODO.md; what limits further
optimization here: limitations.md, next to this file.
"""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from naer2.history import EmissionHistory, history_merged, history_ptrs, history_tag
from naer2.ring import FLAG_STOPPED as _FLAG_STOPPED, H_KEEP as _H_KEEP, _ring, _ring_at
from naer2.topology import SimulationTopology, directory_ptrs, topology_ptrs
from naer2.trace import mark, pin, pin_s, trace_end

FUSED_TRACE_TAGS = ("start", "state", "pulled", "slot", "headers", "streamed", "walked", "delivered", "sent", "end",
                    "runs", "spikes", "found", "appended",  # TRACE >= 2: inside the pull
                    "a:segments", "a:mean", "a:claimed", "a:targets", "a:stored",
                    # TRACE >= 3: inside the append, per tile
                    "f:bar", "f:fixed", "f:stored", "d:bar", "d:freed",  # (TRACE >= 3: temporary dissection)
                    "w:counted", "w:placed", "w:stepped", "m:arrivals",  # (TRACE >= 2: the walk's, the merge's)
                    "p:loaded", "p:ranked", "p:placed")  # (TRACE >= 4: the place pass's chunks)
# the pull: fresh runs batched by emission time (~30% over one by one: the former tools/fused_sweep.py, PD14,
# G=256, 780M); the group directory always on (as fast again over binary search)
# delivery walk: links staged in LDS per stream block, links per broadcast LDS read (tools/walk_sweep.py on
# the split kernels, PD14, G=256, 780M: larger U costs more in registers than it saves; an explicit
# occupancy target (waves_per_eu) gains <= 3% and spills beyond 12 waves)
WALK = dict(stream=256, unroll=8)
SPK = gl.constexpr(32)   # spikes per pull block (the slotted ring's decode)
MSEG = gl.constexpr(4)   # the pull's spike layout (LP2: MSEG // 4 per thread); the append packs its own tiles
H_KEEP = gl.constexpr(_H_KEEP)  # the ring header's word: the blocks a delivered slot keeps (naer2/ring.py)
FLAG_STOPPED = gl.constexpr(_FLAG_STOPPED)  # the ring's flag: a run stopped (too small for it), rerun by the host


# ------------------------------------------------- the plan


@triton.jit
def _fused_plan(plan, n_conns):
    """Typed pointers into a FusedPlan buffer."""
    addr = plan.to(tl.pointer_type(tl.int64))
    base = plan + 10 * n_conns
    return (
        addr, addr + n_conns, addr + 2 * n_conns, addr + 3 * n_conns,  # history, topology, link_target, attrs
        addr + 4 * n_conns,                                            # group directory
        base, base + n_conns, base + 2 * n_conns,                      # history cap, topology n_sources, n_segments
        base + 3 * n_conns, base + 4 * n_conns,                        # topology n_buckets (| width << 24), n_links
        base + 6 * n_conns, base + 7 * n_conns,                        # directory n_pairs, words per source
        base + 8 * n_conns,                                            # last-read run ids [2, n_conns]
    )


# Built by Population from its incoming Connections: per connection its source Population's
#   EmissionHistory and its Fabric's SimulationTopology (Fabric.topology + delay at the consumer's slot
#   resolution, the finest among its incoming connections, D-12). Connections numbered grouped by receive
#   variant (D-6, FusedKernel.conn_order): the connection id in every record's source word selects the variant
#   by compile-time comparisons (the generated _receive)
# attr_addr points at each connection's per-link attribute BLOCK (D-7): every attr its receive reads, contiguous per
#   link -- link l's NA slots at block + l NA (SimulationTopology's [n_links, NA], padded to the kernel's NA: the
#   stride a constexpr), slot a its connection's a-th attr
# its rows (n_conns words each): 0-9 the addresses (int64), 10-17 the counts, 18-19 the last-read ids, 20 the
# minimum delays (float32), 21 the histories' programs
PLAN_ROWS, _PLAN_G = 22, 21
PLAN_G = gl.constexpr(_PLAN_G)


class FusedPlan:
    """A consumer's incoming connections, built once into one int32 buffer:
    per connection its source's EmissionHistory and its SimulationTopology
    addresses (+ the topology's link_target and attribute arrays, which the
    delivery walk reads, and its group directory), the history's cap, the
    topology's source, segment, bucket and link counts, its most segments of
    one source, the directory's pair count and words per source, and the
    last-read run ids (double-buffered by the consumer's run parity); per
    connection its minimum delay and its source history's programs."""

    def __init__(self, histories: list[EmissionHistory], topologies: list[SimulationTopology], n_groups: int, device,
                 min_delays: list[float] | None = None):
        n = len(histories)
        if n > 256:
            raise ValueError("a consumer can take at most 256 incoming connections (8-bit connection id)")
        if len({h.K for h in histories}) > 1:
            raise ValueError("all of a consumer's sources must keep histories of the same depth")
        for t in topologies:
            if t.n_sources >= 1 << 24:
                raise ValueError("a source population can have at most 2**24 neurons (24-bit source id)")
            if t.n_groups != n_groups:
                raise ValueError("every incoming topology must use the consumer's group layout")
        self.n_conns, self.histories, self.topologies = n, histories, topologies
        self.K = histories[0].K if histories else 3
        plan = torch.zeros(PLAN_ROWS * n, dtype=torch.int32)
        links = [t.link_addresses() for t in topologies]
        dirs = [t.directory() for t in topologies]
        plan[: 10 * n].view(torch.int64)[:] = torch.tensor(
            [h.buf.data_ptr() for h in histories] + [t.buf.data_ptr() for t in topologies]
            + [a[0] for a in links] + [a[1] for a in links] + [d[0].data_ptr() for d in dirs], dtype=torch.int64)
        max_segs = [int(t.seg_offsets.diff().max()) if t.n_sources else 0 for t in topologies]
        for i, values in enumerate((
            [h.R for h in histories], [t.n_sources for t in topologies], [t.n_segments for t in topologies],
            # (n_buckets: with its offsets' width code, 0 / 1 / 2 bytes, << 24 -- the slotted pull's: _pull)
            [t.n_buckets | (t.offset_bits // 8) << 24 for t in topologies], [t.n_links for t in topologies], max_segs,
            [d[1] for d in dirs], [d[2] for d in dirs],
        )):
            plan[(10 + i) * n:(11 + i) * n] = torch.tensor(values, dtype=torch.int32)
        # per connection its minimum delay as the host schedules with it (a gated run's due time: _gate_skip)
        plan[20 * n:21 * n] = torch.tensor(min_delays if min_delays is not None else [0.0] * n,
                                           dtype=torch.float32).view(torch.int32)
        # per connection its source history's programs (G: a run's spikes in G regions of R, history.py) -- its
        # sign: a uniform producer's (-G: every spike at its window's start, its contract checked: _pull)
        plan[_PLAN_G * n:(_PLAN_G + 1) * n] = torch.tensor([-h.G if h.uniform else h.G for h in histories],
                                                            dtype=torch.int32)
        self.plan = plan.to(device)


# ------------------------------------------------- pull helpers


@triton.jit
def _rand(seed, offs):
    """random.random() as the transpiler lowers it (RandomLoweringTransformer)."""
    return tl.rand(seed, offs)


@triton.jit
def _randn(seed, offs):
    """random.gauss / normalvariate's standard normal, as the transpiler lowers it."""
    return tl.randn(seed, offs)


@triton.jit
def _popcount(x):
    v = x.to(tl.uint32)
    v = v - ((v >> 1) & 0x55555555)
    v = (v & 0x33333333) + ((v >> 2) & 0x33333333)
    v = (v + (v >> 4)) & 0x0F0F0F0F
    return ((v * 0x01010101) >> 24).to(tl.int32)


@gluon.jit
def _segments_of(s, tv, g, dir_offs, dir_ent, dir_words, W):
    """Per spike (source s), its segments into group g as [a, b) and their
    links as [lb, le), through the topology's group directory: three
    dependent steps (bitmap word + directory offset -> the pair's entry and
    the next pair's: first segment | first link << 32 -> the segments); a
    clear bit stops after the first. (Two interleaved binary searches over
    the source's segments instead were ~30% slower, PD14.)"""
    pair, has = _pair_of(s, tv, g, dir_offs, dir_words, W)
    e0 = gl.load(dir_ent + pair, mask=has, other=0)
    e1 = gl.load(dir_ent + pair + 1, mask=has, other=0)
    a, b = (e0 & 0xFFFFFFFF).to(gl.int32), (e1 & 0xFFFFFFFF).to(gl.int32)
    return a, b, (e0 >> 32).to(gl.int32), (e1 >> 32).to(gl.int32)


@gluon.jit
def _pair_of(s, tv, g, dir_offs, dir_words, W):
    """(pair, whether source s reaches group g): the directory's bitmap word and offset (_segments_of)."""
    bit = g % 32
    at = 2 * (s * W + g // 32)
    wb = gl.load(dir_words + at, mask=tv, other=0)
    pre = gl.load(dir_words + at + 1, mask=tv, other=0)
    po = gl.load(dir_offs + s, mask=tv, other=0)
    has = tv & (((wb >> bit) & 1) != 0)
    return po + pre + _popcount(wb & ((1 << bit) - 1)), has


@gluon.jit
def _seg_offset(off_p, code, i, m):
    """Segment i's first link in its pair (SimulationTopology.seg_off): code 1 a byte a segment, 2 two, 0 none
    (one segment a pair: 0)."""
    return _packed(off_p, i, code, m & (code > 0)) & ((1 << (8 * code)) - 1)


@gluon.jit
def _packed(p, i, code, m):
    """Entry i of a packed array of code-byte entries (1 or 2) in int32 words at p, unmasked: its word shifted
    down to it (word i >> (3 - code), without the bit position: an int32 past 2**27 entries)."""
    lw = 3 - code  # (log2 of the entries a word)
    word = gl.load(p + (i >> lw), mask=m, other=0)
    return word >> ((i & ((1 << lw) - 1)) << (code + 2))


@gluon.jit
def _table(x, LAYOUT: gl.constexpr):
    """x (1-D) as a read-only LDS table, looked up with .gather (a barrier after the stores)."""
    t = gl.allocate_shared_memory(x.dtype, x.shape, LAYOUT)
    t.store(x)
    return t


@gluon.jit
def _pick(sel, x):
    """x's value at the one lane where sel holds (0 where none does): a reduction."""
    return gl.sum(gl.where(sel, x, gl.zeros_like(x)), axis=0)


@gluon.jit
def _search(tab, x, base, n, N: gl.constexpr, STRICT: gl.constexpr = False):
    """Per lane: the last index i < n of a sorted table in shared memory (tab[base + i]; N entries at most, a power
    of 2) whose entry is <= x (< x: STRICT) -- 0 where none is (tab[base] past x: the caller's to tell where it
    can be). log2(N) gathers."""
    i = gl.zeros_like(x).to(gl.int32)
    for st in gl.static_range(16):  # (N <= 65536: a probe stride of 0 past log2(N) steps)
        if (N >> (st + 1)) > 0:
            probe = i + (N >> (st + 1))
            v = tab.gather(base + probe, 0)
            if STRICT:
                hit = v < x
            else:
                hit = v <= x
            i = gl.where((probe < n) & hit, probe, i)
    return i


@gluon.jit
def _store_records(rec0, at, e, srcw, l, tgt, m, NUM_WARPS: gl.constexpr):
    """Ring records (e, source word, link index, target) as ONE 128-bit
    store each: the four words joined into a [records, 4] tensor whose rows
    sit whole in one thread. rec0: the ring's word 0; at: each record's
    first word (a multiple of 4); all 1-D, one per record."""
    N: gl.constexpr = at.shape[0]
    LR: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [NUM_WARPS, 1], [1, 0])
    # join adds a last dimension, so the nesting interleaves: join(join(a, c), join(b, d)) -> (a, b, c, d)
    words = gl.reshape(gl.join(gl.join(e.to(gl.int32, bitcast=True), l), gl.join(srcw, tgt)), [N, 4])
    words = gl.convert_layout(words, LR)
    col = gl.arange(0, 4, layout=gl.SliceLayout(0, LR))
    at2 = gl.multiple_of(gl.convert_layout(at, gl.SliceLayout(1, LR)), 4)
    m2 = gl.convert_layout(m, gl.SliceLayout(1, LR))
    gl.store(rec0 + at2[:, None] + col[None, :], words, mask=m2[:, None] & (col[None, :] < 4))


@gluon.jit
def _target_word(l, GROUP_SIZE: gl.constexpr):
    """The 32-bit word holding link l's target."""
    if GROUP_SIZE <= 256:
        return l >> 2
    else:
        return l >> 1


@gluon.jit
def _target_in(word, l, GROUP_SIZE: gl.constexpr):
    """Link l's target out of its 32-bit word."""
    if GROUP_SIZE <= 256:
        return (word >> ((l & 3) * 8)) & 0xFF
    else:
        return (word >> ((l & 1) * 16)) & 0xFFFF


# ------------------------------------------------- the ring's arenas (naer2/ring.py)
#
# A record's place: its run's block (_table_blk: the run's block table), then its index in the group's arena
# (_blk_rec) -- _run_rec, both at once. A run outgrows its blocks only in the pull: there it takes new ones
# off the group's free stack as it fills (_append_segments); delivery frees them (_free_blocks).


@gluon.jit
def _run_rec(cell, pos, table, N_SLOTS: gl.constexpr, BLOCK: gl.constexpr, nb):
    """(record index, valid) of entry pos of a cell's run in its group's arena, not valid where a block is
    missing (-1: the arena ran out when it was claimed; its links are lost)."""
    return _blk_rec(cell, pos, _table_blk(table, cell, pos, N_SLOTS, BLOCK, nb), N_SLOTS, BLOCK, nb)


@gluon.jit
def _table_blk(table, cell, pos, N_SLOTS: gl.constexpr, BLOCK: gl.constexpr, nb):
    """The block id of entry pos of a cell's run, from its block table. (A slot's first blocks at fixed ids
    instead -- no table read -- were ~1% faster on PD14, but fixed a reserve per slot: a long ring's arena
    mostly reserves, 2026-11-29; a delivered slot keeps blocks of its own now, _deliver.)"""
    return gl.load(table + cell * nb + gl.minimum(pos // BLOCK, nb - 1))


@gluon.jit
def _blk_rec(cell, pos, blk, N_SLOTS: gl.constexpr, BLOCK: gl.constexpr, nb):
    """(record index, valid) of entry pos of a cell's run from its block id (_table_blk)."""
    return ((cell // N_SLOTS) * nb + gl.maximum(blk, 0)) * BLOCK + pos % BLOCK, blk >= 0


@gluon.jit
def _free_blocks(table, stack, tp, g, cell, lo, hi, lost, LV: gl.constexpr, nb,
                 NUM_WARPS: gl.constexpr):
    """A delivered run's blocks lo .. hi back on group g's free stack, above tp (delivery keeps the stack's
    top in a register and stores it once at its end: no barriers here). Once an arena ran out (lost: tables
    may hold missing blocks, -1), they are compacted on the way (a scan): the stack never holds a -1. Returns
    the new top."""
    bi = gl.arange(0, 32 * NUM_WARPS, layout=LV)
    if lost == 0:
        for i0 in range(lo, hi, 32 * NUM_WARPS):
            m = i0 + bi < hi
            bid = gl.load(table + cell * nb + i0 + bi, mask=m, other=-1)
            gl.store(stack + g * nb + tp + i0 - lo + bi, bid, mask=m)
        tp = tp + gl.maximum(hi - lo, 0)
    else:
        for i0 in range(lo, hi, 32 * NUM_WARPS):
            bid = gl.load(table + cell * nb + i0 + bi, mask=i0 + bi < hi, other=-1)
            v = (bid >= 0).to(gl.int32)
            gl.store(stack + g * nb + tp + gl.cumsum(v, axis=0) - v, bid, mask=v > 0)
            tp = tp + gl.sum(v, axis=0)
    return tp


@gluon.jit
def _tile_segments(f0, n_pairs, lane, t_m, t_first, t_a, t_b, t_lb, t_le, t_gb, t_off, SPK: gl.constexpr,
                   QUEUES: gl.constexpr):
    """Tile f0's lanes: each its (spike, segment) pair -- its spike by binary search over the spikes' first
    pairs; QUEUES (a segment a spike at most) the spike f0 + lane itself, its segment if it has one -- and the
    segment's delay bucket (QUEUES: none, 0) and link range (its pair's first link + its offset, to the next
    segment's or, its pair's last, the pair's end: _segments_of). Returns (fl, ok, sp, seg, gb, lo_l, n_l)."""
    fl = f0 + lane
    if QUEUES:
        sp = gl.minimum(fl, SPK - 1)
        ok = (fl < n_pairs) & (t_m.gather(sp, 0) > 0)
        seg = t_a.gather(sp, 0)
    else:
        ok = fl < n_pairs
        sp = _search(t_first, fl, 0, SPK, SPK)
        seg = t_a.gather(sp, 0) + (fl - t_first.gather(sp, 0))
    if QUEUES:  # (a queue's cell is its connection: no bucket needed)
        gb = gl.zeros_like(seg)
    else:
        # its bucket: a byte (two where the table's address has its low bit set: SimulationTopology.seg_bucket)
        bk = t_gb.gather(sp, 0)
        wide = (bk & 1).to(gl.int32)
        gb = _packed((bk - wide).to(gl.pointer_type(gl.int32)), seg, 1 + wide, ok) & ((256 << (8 * wide)) - 1)
    ov = t_off.gather(sp, 0)  # (the offsets' words: their address, its low two bits their width's code)
    code = (ov & 3).to(gl.int32)
    off_p = (ov - code).to(gl.pointer_type(gl.int32))
    lb = t_lb.gather(sp, 0)
    nxt = ok & (seg + 1 < t_b.gather(sp, 0))
    lo_l = lb + _seg_offset(off_p, code, seg, ok)
    hi_l = gl.where(nxt, lb + _seg_offset(off_p, code, seg + 1, nxt), t_le.gather(sp, 0))
    n_l = gl.where(ok, hi_l - lo_l, 0)
    return fl, ok, sp, seg, gb, lo_l, n_l


@gluon.jit
def _append_segments(n_sp, t_m, t_first, t_a, t_b, t_lb, t_le, t_e, t_srcw, t_gb, t_off, t_mean, s_tail, s_held,
                     b_tmp, b_kc, tp, lack, g, k_lo, slot_width, rec_src, flags, trace, n_ev, table, stack,
                     N_SLOTS: gl.constexpr, NSV: gl.constexpr, run_cap, SPN: gl.constexpr, TRACE: gl.constexpr,
                     TRACE_CAP: gl.constexpr, NUM_WARPS: gl.constexpr, BLOCK: gl.constexpr, nb,
                     QUEUES: gl.constexpr):
    """n_sp spikes (in LDS tables of SPN, _pull's: their segments taken t_m, segments [t_a, t_b), links [t_lb,
    t_le), e, source word, buckets, offsets, bucket means): every segment -- a spike's links into the group with
    one delay bucket, contiguous in the topology -- appended to its cell's run in group g's ring as ONE record:
    (e, source word, first link, links) -- delivery expands it (SPIKES.md: one delivery). Its cell: its slot (by
    e + its bucket's mean), or QUEUES its connection's queue (the source word's upper byte). Positions in stream
    order (reproducible): per tile, each segment its cell's tail + its rank among the tile's segments for that
    cell (_rank_equal); a cell's new blocks off the group's free stack (tp) as it fills -- none left, or past
    run_cap: lack, the position not written (the run stops at the pull's end). s_tail, s_held (LDS, [NSV]: the
    cells' records and blocks held): committed by the pull's end if nothing lacked. The block's
    segments packed into tiles of one lane each (32 x NUM_WARPS) -- one call for SPN spikes: its barriers per
    tile, not per 32 spikes. Returns (n_ev, tp, lack)."""
    # Packed tiles: the spikes' (spike, segment) pairs as one dense list, T = one lane each (no replicated
    # lanes) -- a tile's work follows the block's segments in all, not its spike with the most (a spike
    # reaches a group through a segment per delay bucket: up to ~20 in PD14, mostly 1-2 links each). A lane
    # finds its spike by binary search over the spikes' first pairs, and the spike's values in LDS tables.
    T: gl.constexpr = 32 * NUM_WARPS
    LT: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    LP: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    gl.barrier()  # (the tables written)
    if QUEUES:  # (the spikes themselves: _tile_segments)
        n_pairs = n_sp
    else:
        ip = gl.arange(0, SPN, layout=LP)
        m1 = gl.where(ip < n_sp, t_m.load(LP), 0)
        first_m = gl.cumsum(m1, axis=0) - m1
        n_pairs = gl.sum(m1, axis=0)
        t_first.store(first_m)
        gl.barrier()
    lane = gl.arange(0, T, layout=LT)
    sc = gl.arange(0, NSV, layout=LT)
    sv = sc < N_SLOTS
    max_held = run_cap // BLOCK  # (a cell's blocks at most)
    for f0 in range(0, n_pairs, T):
        # (the next tile's segments loaded here, before this tile's claim and stores -- a pipeline over the
        # tiles -- was no faster on the 4090, with registers to spare or not: limitations.md)
        fl, ok, sp, seg, gb, lo_l, n_l = _tile_segments(f0, n_pairs, lane, t_m, t_first, t_a, t_b, t_lb, t_le,
                                                         t_gb, t_off, SPN, QUEUES)
        e1 = t_e.gather(sp, 0)
        srcw2 = t_srcw.gather(sp, 0)
        if TRACE >= 3:
            gb = pin(gb)
            n_l = pin(n_l)
            n_ev = mark(trace, n_ev, 14, gl.sum(ok.to(gl.int32), axis=0), TRACE_CAP)
        if QUEUES:  # its connection's queue
            w = ok & (n_l > 0)
            slot = gl.where(w, srcw2 >> 24, 0)
        else:  # its slot, by its arrival: e + its bucket's mean
            mean = gl.load(t_mean.gather(sp, 0).to(gl.pointer_type(gl.float32)) + gb, mask=ok, other=0.0)
            if TRACE >= 3:
                mean = pin(mean)
                n_ev = mark(trace, n_ev, 15, 0, TRACE_CAP)
            k = gl.maximum(gl.floor((e1 + mean) / slot_width).to(gl.int32), k_lo)
            far = ok & (k - k_lo >= N_SLOTS)
            # the flags per lane (masked: normally no lane), not through reductions across warps
            gl.atomic_max(flags + 1 + gl.zeros_like(k), 1, mask=far)
            w = ok & ~far & (n_l > 0)
            slot = gl.where(w, k % N_SLOTS, 0)
        # each segment's position: its slot's tail + its rank among the tile's segments for that slot
        pos = s_tail.gather(slot, 0) + _rank_equal(gl.where(w, slot, -1 - lane), b_tmp, b_kc, NSV, NUM_WARPS)
        held_l = s_held.gather(slot, 0)
        grow = gl.max((w & (pos >= held_l * BLOCK)).to(gl.int32), axis=0)  # (a steady round: no tile)
        gl.barrier()  # (every tail read before the tails move on)
        s_tail.atomic_scatter_add(w.to(gl.int32), slot, 0)
        if grow > 0:
            # the slots' new blocks, off the free stack in slot order (none left, or past run_cap: lack)
            gl.barrier()
            helds = s_held.load(LT)
            want = gl.where(sv, gl.maximum((s_tail.load(LT) + BLOCK - 1) // BLOCK - helds, 0), 0)
            add = gl.minimum(want, gl.maximum(max_held - helds, 0))
            before = gl.cumsum(add, axis=0) - add
            got = gl.minimum(add, gl.maximum(tp - before, 0))
            lack = gl.maximum(lack, gl.sum(want - got, axis=0))
            cells = g * N_SLOTS + sc
            for i in range(0, gl.max(got, axis=0)):
                bid = gl.load(stack + g * nb + gl.maximum(tp - 1 - before - i, 0), mask=i < got, other=-1)
                gl.store(table + cells * nb + helds + i, bid, mask=i < got)
            s_held.store(helds + got)
            tp = tp - gl.sum(got, axis=0)
            gl.barrier()  # (the tables' and s_held's new entries before this tile's reads)
            held_l = s_held.gather(slot, 0)
        if TRACE >= 3:
            pos = pin(pos)
            n_ev = mark(trace, n_ev, 16, 0, TRACE_CAP)
        # stored where its cell holds the position's block
        w = w & (pos < held_l * BLOCK)
        cell = g * N_SLOTS + slot
        rec, okb = _blk_rec(cell, pos, _table_blk(table, cell, pos, N_SLOTS, BLOCK, nb), N_SLOTS, BLOCK, nb)
        _store_records(rec_src - 1, 4 * rec, e1, srcw2, lo_l, n_l, w & okb, NUM_WARPS)
        if TRACE >= 3:
            n_ev = mark(trace, n_ev, 18, 0, TRACE_CAP)
    gl.barrier()  # (the tables read before the next call writes them)
    return n_ev, tp, lack


# ------------------------------------------------- stopping and rerunning a run


# one run's entry in a schedule (naer2/schedule.py: RUN_WORDS int32 words), what a launch would otherwise pass
# as arguments: run id, round id, the slots it delivers (k_lo .. k_hi), its window (t_start, t_end), gated,
# its status slot (-1: the run id mod n_status)
RUN_WORDS = gl.constexpr(8)


@gluon.jit
def _entry_index(sched, sched_i):
    """The run's entry index: sched_i itself if >= 0 -- else -sched_i rows past the schedule's counter (word 0
    of a captured window's schedule: the rounds its earlier blocks ran, naer2/graph.py), so one captured block
    runs wherever the window stands. The counter read only then (a direct run's schedule: pinned host
    memory)."""
    base = gl.load(sched, mask=sched_i < 0, other=0)
    return gl.where(sched_i < 0, base - sched_i, sched_i)


@gluon.jit
def _run_entry(sched, sched_i):
    """Entry sched_i of a run schedule: (run_id, round_id, k_lo, k_hi, t_start, t_end, gated) -- read by every
    program before anything else (the schedule: device memory for a planned window, pinned host memory for a
    direct run; naer2/schedule.py)."""
    e = sched + RUN_WORDS * sched_i
    run_id = gl.load(e)
    round_id = gl.load(e + 1)
    k_lo = gl.load(e + 2)
    k_hi = gl.load(e + 3)
    t_start = gl.load((e + 4).to(gl.pointer_type(gl.float32)))
    t_end = gl.load((e + 5).to(gl.pointer_type(gl.float32)))
    gated = gl.load(e + 6)
    return run_id, round_id, k_lo, k_hi, t_start, t_end, gated


@gluon.jit
def _status_slot(status, sched, sched_i, run_id, n_status, n_groups):
    """This run's status slot (4 n_groups words, _run_status): the entry's word 7, its offset in words -- a
    captured window's runs each their own, in one device buffer in launch order (naer2/graph.py) -- or, -1,
    slot run_id mod n_status (a direct run's or a planned window's: the runtime's pinned host slots, written
    straight from the kernel)."""
    slot = gl.load(sched + RUN_WORDS * sched_i + 7)
    return status + gl.where(slot >= 0, slot, (run_id % n_status) * (4 * n_groups))


# A runtime's event state, [2, EV_HDR + n_groups] int32 double-buffered by run parity (run r reads row r % 2,
# every program writes row (r + 1) % 2: no program reads what another of the same run writes): the ring's
# delivery position (word 0), the runs made (word 1: a skipped gated run doesn't count), and per group its
# first slot still holding records (word EV_HDR + g; INT_MAX: none) -- what a gated run decides on, and where
# it delivers from (a skipped run delivers nothing: the host can't advance the position for it).
EV_HDR = gl.constexpr(2)
EV_NONE = gl.constexpr(2147483647)


@gluon.jit
def _gate_skip(gated, plan, n_conns, ev, run_id, round_id, t_start, t_end, slot_width, n_groups, SK: gl.constexpr,
               KP: gl.constexpr, MAX_CONNS: gl.constexpr, NUM_WARPS: gl.constexpr, QUEUES: gl.constexpr = False):
    """(skip, start) of a gated run (an event-driven population's planned launch: Network.plan): its due time,
    as the host would decide it (naer2/sim/scheduler.py: PopSchedule.next_run_time), is the earliest of (A) every fresh source run with
    spikes -- its earliest emission + its connection's minimum delay (intake's) -- and (B) the end of the first
    slot still holding records after the population's last run (any group's: _ev_close). Nothing
    due before its window's end: skip. Else the run starts at the due time, if later than its planned start --
    a launch is planned at the earliest time an arrival could be due (sources with precise spike times: a little
    later), and covers its window: the run exactly the one due (its start, its bare spikes, its first
    slot). Every program decides alike (from the same headers and event state). An ungated run never skips,
    starts as planned."""
    skip = gated != 0
    start = t_start
    if gated != 0:
        LV: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
        MAX_CJ: gl.constexpr = MAX_CONNS * KP
        (hist_addr, _ta, _lt, _aa, _da, _hc, _ts, _tg, _tb, _tl, _dp, _dw, last_read) = _fused_plan(plan, n_conns)
        cj = gl.arange(0, MAX_CJ, layout=LV)
        c_of = cj // KP
        j_of = cj % KP
        vj = (c_of < n_conns) & (j_of < SK)
        hbuf = gl.load(hist_addr + c_of, mask=vj, other=0)
        hdr = hbuf.to(gl.pointer_type(gl.int32)) + 8 * j_of
        tag = gl.load(hdr.to(gl.pointer_type(gl.int64)), mask=vj, other=0)
        rid = (tag & 0xFFFFFFFF).to(gl.int32)
        rnd = (tag >> 32).to(gl.int32)
        cnt = gl.load(hdr + 2, mask=vj, other=0)
        early = gl.load((hdr + 4).to(gl.pointer_type(gl.float32)), mask=vj, other=float("inf"))
        lastj = gl.load(last_read + (run_id % 2) * n_conns + c_of, mask=vj, other=0)
        dmin = gl.load((plan + 20 * n_conns + c_of).to(gl.pointer_type(gl.float32)), mask=vj, other=0.0)
        fresh = vj & (rid > lastj) & (rnd < round_id) & (cnt > 0)
        due = gl.min(gl.where(fresh, early + dmin, float("inf")), axis=0)
        evp = ev + (run_id % 2) * (EV_HDR + n_groups)
        gi = gl.arange(0, 32 * NUM_WARPS, layout=LV)
        if QUEUES:  # (each group's next arrival, exact: _ev_close; never written yet: NaN bits)
            nxt = gl.to_tensor(float("inf"))
            for g0 in range(0, n_groups, 32 * NUM_WARPS):
                v = gl.load(evp + EV_HDR + g0 + gi, mask=g0 + gi < n_groups, other=EV_NONE).to(gl.float32,
                                                                                                bitcast=True)
                nxt = gl.minimum(nxt, gl.min(gl.where(v == v, v, float("inf")), axis=0))
            due = gl.minimum(due, nxt)
        else:
            first = gl.to_tensor(EV_NONE)
            for g0 in range(0, n_groups, 32 * NUM_WARPS):
                v = gl.load(evp + EV_HDR + g0 + gi, mask=g0 + gi < n_groups, other=EV_NONE)
                first = gl.minimum(first, gl.min(v, axis=0))
            due = gl.minimum(due, gl.where(first < EV_NONE, (first + 1).to(gl.float32) * slot_width, float("inf")))
        skip = due >= t_end - 1e-6 * gl.maximum(gl.abs(t_end), 1.0)  # (due at its end: the next window's)
        start = gl.maximum(t_start, due)
    return skip, start


@gluon.jit
def _ev_close(ev, ring, pid, run_id, k_lo, k_hi, n_groups, N_SLOTS: gl.constexpr, NSP: gl.constexpr,
              NUM_WARPS: gl.constexpr, BLOCK: gl.constexpr, QUEUES: gl.constexpr = False, plan=0, n_conns=0,
              made=1):
    """A run done: the event state for the next run -- the delivery position past this run's slots, the runs
    made (+ made: a skipped gated run, 0), and this group's first slot still holding records (after delivery:
    later per-link arrivals of spikes taken in); QUEUES: instead its next arrival, the earliest queue head's
    e + D_c (float bits; inf: none)."""
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    (rec_time, _ms, _ml, _mn, run_count, head_p, _fl, table, _sk, _tp, _nbk, _lo, _mc, nb,
     _sts) = _ring(ring, BLOCK)
    rp = gl.maximum(k_lo, k_hi + 1)
    sl = gl.arange(0, NSP, layout=LV)
    live = sl < N_SLOTS
    if QUEUES:
        cell = pid * N_SLOTS + sl
        head = gl.load(head_p + cell, mask=live, other=0)
        has = live & (head < gl.load(run_count + cell, mask=live, other=0))
        blk = gl.load(table + cell * nb + head // BLOCK, mask=has, other=0)
        e = gl.load(rec_time + 4 * ((pid * nb + blk) * BLOCK + head % BLOCK), mask=has, other=float("inf"))
        d = gl.load((plan + 20 * n_conns + sl).to(gl.pointer_type(gl.float32)), mask=has, other=0.0)
        first = gl.min(gl.where(has, e + d, float("inf")), axis=0).to(gl.int32, bitcast=True)
    else:
        k = rp + sl
        c = gl.load(run_count + pid * N_SLOTS + k % N_SLOTS, mask=live, other=0)
        first = gl.min(gl.where(live & (c > 0), k, EV_NONE), axis=0)
    src = ev + (run_id % 2) * (EV_HDR + n_groups)
    dst = ev + (1 - run_id % 2) * (EV_HDR + n_groups)
    gl.store(dst, rp)
    gl.store(dst + 1, gl.load(src + 1) + made)
    gl.store(dst + EV_HDR + pid, first)


@gluon.jit
def _run_from(ev, parity, pid, n_groups, k_lo, k_hi, t_start, slot_width):
    """The slot a gated run of program pid starts from -- its delivery's first and its pull's ring base
    (arrivals before it go into it: late; at or past the ring's length past it: far): k_lo (where the
    population's last run left off), or later where the group's ring holds nothing before -- its first slot
    still holding records (_ev_close), at most the run's planned start's slot (and k_hi). An event-driven
    population idle for a while starts at its run, not at its last run's end: the slots between are empty,
    and arrivals a ring's length past that end aren't far."""
    first = gl.load(ev + parity * (EV_HDR + n_groups) + EV_HDR + pid)
    ks = gl.floor(t_start / slot_width).to(gl.int32)
    return gl.maximum(k_lo, gl.minimum(gl.minimum(first, ks), k_hi))


@gluon.jit
def _run_gate(ring, ctl, pid, run_id):
    """Whether program pid takes part in run run_id: not once a run stopped (ctl, the launches' stop word:
    every run that starts after a stop waits for the host to rerun it), not if its group finished this run
    already (a rerun: the groups that finished before the stop skip). Read before anything is written."""
    done = _ring_at(ring, 6)
    return (gl.load(ctl) == 0) & (gl.load(done + pid) < run_id)


@gluon.jit
def _run_done(ring, pid, run_id):
    """Program pid's group finished run run_id (in the ring: what a rerun skips)."""
    gl.store(_ring_at(ring, 6) + pid, run_id)


@gluon.jit
def _run_status(status, ring, pid, run_id, finished):
    """Program pid's last stores: its group's part of the run's status, straight into the run's pinned host
    slot (PopulationRuntime: no copy, no event) -- the blocks it holds and its delivered slots' need (the
    group stats: the pull's, delivery's), its ring's lost bit (1: links lost), and its done word: 2 run_id if it
    finished the run, 2 run_id + 1 if it stopped (or skipped: a run stopped before it) -- the host reads the
    whole run from two reductions: landed once the least done word is >= 2 run_id (a slot's earlier runs
    wrote less), stopped if the largest is odd. Plain stores, done last: the host decides from the done
    words alone whether to rerun (and then reads the ring itself); the rest only sizes."""
    st = _ring_at(ring, 5) + 2 * pid
    fl = _ring_at(ring, 3)
    at = status + 4 * pid
    gl.store(at, gl.load(st))
    gl.store(at + 1, gl.load(st + 1))
    gl.store(at + 2, gl.load(fl))
    gl.store(at + 3, 2 * run_id + gl.where(finished, 0, 1))


# ------------------------------------------------- delivery helpers


# receive's time (D-1, BRUNEL.md): T_A e + T_C k + T_B for a record emitted at e delivered from slot k -- by the
# population's incoming delays: one homogeneous delay D (1, 0, D: exact, e + D -- emission order is arrival order);
# any per-link delays (0, w, w / 2 or w: the slot's center or end -- every link of a slot at one time, so the
# times a target sees never step back); (1, 0, 0) the emission time itself (the reference kernels).
# RECEIVE(state, hit, time, w, srcword, ectx, nodes) -> state is the transpiled receive (_walk_batch), rooted
#   at `hit` (MaskAliasTransformer's is_target: the target lanes); state: the node attrs it touches, as a tuple;
#   edge.x -> the link's staged value of x (here w: its connection's attr); time: the delivery time above. Where
#   its connections run different receive code (D-6: ports, edge attrs), each variant's runs masked to the lanes
#   whose link is one of its connections -- by srcword's connection id (SRC: the inbox keeps every entry's source
#   word; the plan's connections numbered grouped by variant, fused_template); else srcword 0, unused
# send runs there too, after every delivery, rooted at `hit` (D-2) -- and once more after update; only for
#   connections whose receive writes a node attr send reads (fused_template's per-delivery send: PD14_neuron has
#   none). Its n2.spike() (and receive's) fires any number of times per neuron and run (D-3): straight into the
#   run's history (_emit_delivered; ectx: its slot, nodes: the lanes' neurons)
# GAP (D-10): source.x is unsupported for now


@gluon.jit
def _scatter_w(ib_w, ib_x, w, dst, ND: gl.constexpr):
    """A link's directly staged attrs into its inbox entry dst: slot 0 in ib_w, slot a in ib_x[a - 1] (ND > 1: w a
    tuple, slot by slot)."""
    if ND > 1:
        ib_w.scatter(w[0], dst, 0)
        for a in gl.static_range(1, ND):
            ib_x[a - 1].scatter(w[a], dst, 0)
    elif ND == 1:
        ib_w.scatter(w, dst, 0)


@gluon.jit
def _gather_w(ib_w, ib_x, idx, ok, ib_s, ib_l, s_atp, NA: gl.constexpr, ND: gl.constexpr, R: gl.constexpr,
              NUM_WARPS: gl.constexpr):
    """Inbox entries idx's attrs: slot 0's values, or (NA > 1) a tuple of every slot's -- the first ND staged in
    the inbox, the rest loaded through the entry's reference (its source word's connection, its link: the block at
    the connection's attr address + link NA), for the lanes ok."""
    if NA == 0:  # (no per-link attr read: nothing staged, receive's w unused)
        res = gl.zeros_like(idx).to(gl.float32)
    elif ND == 0:  # (every slot through the reference)
        res = _slots_at(_link_block(ib_s.gather(idx, 0), ib_l.gather(idx, 0), ok, s_atp, NA), ok, 0, NA, R,
                        NUM_WARPS)
    elif NA > 1:
        res = (ib_w.gather(idx, 0),)
        for a in gl.static_range(1, ND):
            res = res + (ib_x[a - 1].gather(idx, 0),)
        if NA > ND:
            res = res + _slots_at(_link_block(ib_s.gather(idx, 0), ib_l.gather(idx, 0), ok, s_atp, NA), ok, ND, NA,
                                  R, NUM_WARPS)
    else:
        res = ib_w.gather(idx, 0)
    return res


@gluon.jit
def _slots_at(blk, ok, A0: gl.constexpr, NA: gl.constexpr, R: gl.constexpr, NUM_WARPS: gl.constexpr):
    """Slots A0 .. NA - 1 of the links' blocks blk (the lanes ok; a lane's R rows its own links'), as a tuple -- or
    slot 0's values alone where that is all of them (NA 1). C-wide vector loads, a lane its block's row (a block's
    start aligned to them: its stride a multiple of C), each slot picked out of the lane's own row (no shuffles)."""
    S: gl.constexpr = NA if NA <= 2 else ((NA + 3) // 4) * 4  # (the block's stride: fused_template.attr_stride)
    C: gl.constexpr = 4 if S % 4 == 0 else (2 if S % 2 == 0 else 1)
    L2: gl.constexpr = gl.BlockedLayout([R, C], [32, 1], [NUM_WARPS, 1], [1, 0])
    LR: gl.constexpr = gl.SliceLayout(1, L2)
    cols = gl.arange(0, C, layout=gl.SliceLayout(0, L2))
    bp = gl.multiple_of(gl.convert_layout(blk, LR), 4 * C)
    o = gl.convert_layout(ok, LR)
    res = ()
    for c0 in gl.static_range((A0 // C) * C, NA, C):
        x = gl.load(bp[:, None] + (c0 + cols)[None, :], mask=o[:, None], other=0.0)
        for j in gl.static_range(C):
            if c0 + j >= A0 and c0 + j < NA:
                res = res + (gl.convert_layout(gl.sum(gl.where(cols[None, :] == j, x, 0.0), axis=1), ok.type.layout),)
    if NA == 1:
        res = res[0]
    return res


@gluon.jit
def _src_word(ib_s, ib_a, m_src, idx, SRC: gl.constexpr, SB: gl.constexpr):
    """Inbox entries idx's source word for receive's variant (SRC): from their records (SB: ib_a, each entry's
    record, its source word staged for the batch -- m_src), else the word the inbox keeps (the delivery log's,
    the references'); 0 without SRC."""
    if SB:
        res = m_src.gather(ib_a.gather(idx, 0).to(gl.int32), 0)
    elif SRC:
        res = ib_s.gather(idx, 0)
    else:
        res = 0
    return res


@gluon.jit
def _link_block(sw, lk, ok, s_atp, NA: gl.constexpr):
    """A link's attr block from its reference: its source word's connection (top byte), its link index."""
    conn = gl.where(ok, (sw >> 24) & 0xFF, 0)
    S: gl.constexpr = NA if NA <= 2 else ((NA + 3) // 4) * 4  # (the block's stride: fused_template.attr_stride)
    return s_atp.gather(conn, 0).to(gl.pointer_type(gl.float32)) + lk * S


@gluon.jit
def _pin_first(state):
    """pin() on the state's first member (trace stamps after the work that produced it)."""
    if len(state) > 0:
        state = (pin(state[0]),) + state[1:]
    return state


QLC = gl.constexpr(2048)  # links a queue batch unpacks into its owner lists at once (_walk_batch)


@gluon.jit
def _merge_segments(rec_time, rec0, cell0, cur, nmv, dcls, cv, s_arr, m_t, m_src, m_lo, m_n, table,
                    STREAM: gl.constexpr, NUM_WARPS: gl.constexpr, N_SLOTS: gl.constexpr, BLOCK: gl.constexpr, nb,
                    head, t_cut, trace=0, n_ev=0, TRACE: gl.constexpr = 0, TRACE_CAP: gl.constexpr = 0):
    """The next STREAM - 32 segment records of a population's queues (one a connection: cells cell0 + c) in arrival
    order, each from its head + cursor, only what arrives before t_cut -- an exact merge a block at a time: each
    queue's next STREAM records the candidates (the merged next STREAM are among them), a candidate's rank its place
    in its queue + a binary search into each other queue's (their arrivals in LDS, s_arr: sorted, padded with inf;
    ties: the lower queue first); the records placed whole at their rank -- m_t (arrival), m_src, m_lo (first
    link), m_n (links); their last 32 entries the untaken's dump (a warp's lanes apart, never read: shared memory
    is power-of-2 sized, and a dump past STREAM doubled it). Returns (the records taken, each queue's taken count in
    cv's layout, n_ev: TRACE >= 3 stamps its arrivals loaded). (A queue never holds a missing block: a shrink below its blocks in use drops them from its table,
    its head and tail moved down past them -- Ring.resize.)"""
    LR: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [NUM_WARPS, 1], [1, 0])
    LRQ: gl.constexpr = gl.SliceLayout(1, LR)
    i = gl.arange(0, STREAM, layout=LRQ)
    col = gl.arange(0, 4, layout=gl.SliceLayout(0, LR))
    for c in gl.static_range(N_SLOTS):
        cur_c = _pick(cv == c, cur + head)
        nm_c = _pick(cv == c, nmv)
        d_c = _pick(cv == c, dcls)
        q = cur_c + i
        rec, ok = _run_rec(cell0 + c, q, table, N_SLOTS, BLOCK, nb)
        a = gl.load(rec_time + 4 * rec, mask=(q < nm_c) & ok, other=float("inf")) + d_c
        s_arr.scatter(gl.where(a < t_cut, a, float("inf")), c * STREAM + i, 0)
    gl.barrier()
    if TRACE >= 2:  # (the candidates' arrivals loaded: their block ids, then their time words)
        n_ev = mark(trace, n_ev, 27, 0, TRACE_CAP)
    taken = gl.zeros_like(cur)
    for c in gl.static_range(N_SLOTS):
        cur_c = _pick(cv == c, cur + head)
        nm_c = _pick(cv == c, nmv)
        d_c = _pick(cv == c, dcls)
        q = cur_c + i
        rec, ok = _run_rec(cell0 + c, q, table, N_SLOTS, BLOCK, nb)
        qv = (q < nm_c) & ok
        at = gl.multiple_of(4 * rec, 4)
        words = gl.load(rec0 + at[:, None] + col[None, :], mask=qv[:, None] & (col[None, :] < 4), other=0)
        el, st = gl.split(gl.reshape(words, [STREAM, 2, 2]))  # (e, first link), (source word, links)
        e_i, lo = gl.split(el)
        srcw, nl = gl.split(st)
        a = gl.where(qv, gl.convert_layout(e_i, LRQ).to(gl.float32, bitcast=True) + d_c, float("inf"))
        qv = qv & (a < t_cut)
        a = gl.where(qv, a, float("inf"))
        rank = i
        for c2 in gl.static_range(N_SLOTS):
            if c2 != c:
                # (its entries before a: the last at or before it, + 1 if that one is -- ties: the lower queue's
                # first)
                pos = _search(s_arr, a, c2 * STREAM, STREAM, STREAM, c2 > c)
                v = s_arr.gather(c2 * STREAM + pos, 0)
                if c2 < c:
                    pos = gl.where(v <= a, pos + 1, pos)
                else:
                    pos = gl.where(v < a, pos + 1, pos)
                rank = rank + pos
        take = qv & (rank < STREAM - 32)
        dst = gl.where(take, rank, STREAM - 32 + i % 32)
        m_t.scatter(a, dst, 0)
        m_src.scatter(gl.convert_layout(srcw, LRQ), dst, 0)
        m_lo.scatter(gl.convert_layout(lo, LRQ), dst, 0)
        m_n.scatter(gl.convert_layout(nl, LRQ), dst, 0)
        taken = gl.where(cv == c, gl.sum(take.to(gl.int32), axis=0), taken)
    gl.barrier()
    return gl.sum(taken, axis=0), taken, n_ev


@gluon.jit
def _link_at(fa, r, s_off, m_lo, m_src):
    """Link fa of a block (its records' links side by side), of record r: its link (the record's first + its place)
    and source word."""
    return m_lo.gather(r, 0) + (fa - s_off.gather(r, 0)), m_src.gather(r, 0)


@gluon.jit
def _target_at(link, sw, m, s_ltp, GROUP_SIZE: gl.constexpr):
    """A link's target, from its connection's topology."""
    lt = s_ltp.gather(sw >> 24, 0).to(gl.pointer_type(gl.int32))
    return _target_in(gl.load(lt + _target_word(link, GROUP_SIZE), mask=m, other=0), link, GROUP_SIZE)


@gluon.jit
def _attrs_at(link, sw, m, s_atp, STAGE_W: gl.constexpr, NA: gl.constexpr, NUM_WARPS: gl.constexpr,
              ND: gl.constexpr):
    """A link's weight: its connection's attrs staged directly, ND of its block's NA slots (> 1: a tuple; the rest
    through its reference, its link and source word: _gather_w)."""
    if STAGE_W and ND > 0:  # (ND 0: every slot through the entry's reference -- loaded at receive)
        atp = s_atp.gather(sw >> 24, 0)  # (0: the connection's receive reads no per-link attr, another's does)
        S: gl.constexpr = NA if NA <= 2 else ((NA + 3) // 4) * 4  # (the block's stride: fused_template.attr_stride)
        blk = atp.to(gl.pointer_type(gl.float32)) + link * S  # (the link's block: its NA slots side by side)
        if ND == NA and NA > 1:  # (the whole block, vector loads: a row a lane -- blocks aligned to them)
            w = _slots_at(blk, m & (atp != 0), 0, NA, 1, NUM_WARPS)
        else:
            w = gl.load(blk, mask=m & (atp != 0), other=0.0)
            if ND > 1:
                ws = (w,)
                for a in gl.static_range(1, ND):
                    ws = ws + (gl.load(blk + a, mask=m & (atp != 0), other=0.0),)
                w = ws
    else:
        w = gl.zeros_like(link).to(gl.float32)
    return w


@gluon.jit
def _unpack(f, m, base, n_take, s_off, m_lo, m_src, s_ltp, s_atp, STREAM: gl.constexpr, GROUP_SIZE: gl.constexpr,
            STAGE_W: gl.constexpr, NA: gl.constexpr = 1, NUM_WARPS: gl.constexpr = 4, ND: gl.constexpr = 1):
    """Link f of a batch (its records' links side by side, from base): its target, weight, record (its index in
    the block: its time word m_t's, _entry_time), source word and link -- its record by a search over the records'
    first links (s_off)."""
    r = _search(s_off, base + f, 0, n_take, STREAM)
    link, sw = _link_at(base + f, r, s_off, m_lo, m_src)
    t = _target_at(link, sw, m, s_ltp, GROUP_SIZE)
    return t, _attrs_at(link, sw, m, s_atp, STAGE_W, NA, NUM_WARPS, ND), r, sw, link


@gluon.jit
def _records_on(fa, r0, n_take, s_off, STREAM: gl.constexpr, NUM_WARPS: gl.constexpr, CARRY: gl.constexpr):
    """The records of 32 consecutive links a warp (fa: a warp's lanes side by side), and r0 for its next 32.
    CARRY: no search a link -- r0 the record of the warp's first one; the records starting within the 32 as bits
    (one read of the 32 starts after r0's, a warp's reduction), a link's record r0 + the bits up to it. Two records
    with one start would share a bit: only where every record has links (the queues': _append_segments takes no
    empty segment, the merge no missing block). Else (a slot's: a record without its block has none) a search."""
    if CARRY:
        LV: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
        j = gl.arange(0, 32 * NUM_WARPS, layout=LV) % 32
        p = r0 + 1 + j
        at = s_off.gather(gl.where(p < n_take, p, 0), 0) - (fa - j)  # (its start among the 32: 1 at least)
        on = (p < n_take) & (at > 0) & (at <= 32)
        bits = gl.reshape(gl.where(on, 1 << (at & 31), 0), [NUM_WARPS, 32])  # (bit 0: the next 32's first link)
        word = gl.reshape(gl.zeros_like(bits) + gl.sum(bits, axis=1)[:, None], [32 * NUM_WARPS])
        word = gl.convert_layout(word, LV)
        r = r0 + _popcount(word & ((2 << j) - 1) & ~1)
        r0 = r0 + _popcount(word)
    else:
        r = _search(s_off, fa, 0, n_take, STREAM)
    return r, r0


@gluon.jit
def _walk_batch(n_take, m_t, m_src, m_lo, m_n, s_off, ib_w, ib_a, ib_t, b_cnt, k_t, b_tmp, b_kc, s_atp,
                s_ltp, state, pend, pend_t, lane, mask, pid, ectx, RECEIVE: gl.constexpr, RECV1: gl.constexpr, SEND1: gl.constexpr,
                GROUP_SIZE: gl.constexpr, STREAM: gl.constexpr, NUM_WARPS: gl.constexpr, STAGE_W: gl.constexpr,
                OW: gl.constexpr, T_A: gl.constexpr, tk, LOG: gl.constexpr, ib_s, log_ptr, log_e,
                log_cap, k_log, QL: gl.constexpr, U: gl.constexpr, SPT: gl.constexpr, trace=0, n_ev=0,
                TRACE: gl.constexpr = 0, TRACE_CAP: gl.constexpr = 0, SRC: gl.constexpr = False, ib_x=0,
                NA: gl.constexpr = 1, ND: gl.constexpr = 1, ib_l=0, CARRY: gl.constexpr = False):
    """A block's n_take records delivered (SPIKES.md: one delivery) -- in delivery order, m_t their time words
    (a record's time: T_A m_t + tk), their links a BATCH at a time: whole records, as many as QL - 32 links hold
    (the inboxes' last 32 entries the unused lanes' dump, a warp's lanes apart) -- a longer record split.
    Unpacked (_unpack), partitioned
    stably by their target's OWNER (t // OW: OW neurons share a list) -- each link's RANK, its owner's earlier
    links in the batch -- then walked in STEPS: every neuron reads its owner's next entry, the receive across the
    whole group at once, as many steps as the longest list; no barrier between steps (a list read only by its
    owner's lanes). The rank, by the owners' number (NO = GROUP_SIZE // OW):
    - FEW (NO <= 16, e.g. a warp's lists): one pass -- a chunk's one-hot [L, NO] summed down its links, the
      earlier chunks' counts carried in registers; the lists interleaved, entry k of owner o at k NO + o (a
      place needs no other owner's count: a batch QL // NO links at most, one owner may take them all) -- an
      owner spanning a thread's neurons or more (VEC: OW >= SPT) in blocks of U, entry k at
      (k // U) NO U + o U + k % U: the steps read U entries of a thread's owner at once (one LDS read a thread,
      a warp's a broadcast), then pick each in registers (the per-warp walk's reads);
    - else (e.g. inboxes): each warp a contiguous quarter of the batch, 32 links at a time, twice -- first each
      link's record (_records_on: CARRY, carried from link to link) and target (kept, k_t: loaded once), counted
      per (quarter, owner) (LDS atomics); the lists' starts by a scan, each (quarter, owner)'s cursor; then each
      link placed at its cursor + its rank among its warp's 32 (_place); entry k of owner o at its list's start
      + k, in link order. Every link placed, the last quarter's cursors are the lists' ends, each the next one's
      start: no buffers for the counts and starts.
    OW = 1: a neuron's inbox -- its inputs at one time received one by one, then its per-delivery send once
    (RECV1, SEND1); OW > 1: an owner's list of its neurons' links, each entry its target (ib_t), received and
    sent per entry (RECEIVE). state: the program's neuron layout (lane).
    A time's inputs can span batches (a slot's or a tied volley's records past a batch, or a merge block: the
    queues' ties, the lower connection first -- E's records in one, I's in the next): a neuron's LAST time in a
    batch isn't known to be complete, so its send waits (pend, at pend_t) -- sent at a later batch's start once
    the neuron's first input there is at another time, or (no input of it there) that batch's last record is
    past it (the records in time order); a first input at its time joins it; the delivery's end sends what
    still waits (_deliver). Returns (state, pend, pend_t, n_ev) -- TRACE >= 3: per batch its passes stamped."""
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    L: gl.constexpr = 32 * NUM_WARPS
    NO: gl.constexpr = GROUP_SIZE // OW
    FEW: gl.constexpr = NO <= 16
    VEC: gl.constexpr = FEW and OW > 1 and OW >= SPT
    # (a batch's links at most: one owner may take them all where the lists interleave)
    CAP: gl.constexpr = ((QL - 32) // (NO * U)) * U if VEC else ((QL - 32) // NO if FEW else QL - 32)
    LT: gl.constexpr = gl.BlockedLayout([SPT, U], [32, 1], [NUM_WARPS, 1], [1, 0])
    LN: gl.constexpr = gl.SliceLayout(1, LT)
    # (the entries' time words: kept where a record's time depends on it -- or for the log)
    TIMES: gl.constexpr = (T_A != 0.0) or LOG
    # (receive's variant from each entry's record -- its source word, m_src: the connection -- where nothing else
    # needs the word in the inbox)
    SB: gl.constexpr = SRC and not LOG and NA <= ND
    rq = gl.arange(0, STREAM, layout=LV)
    nv = gl.where(rq < n_take, m_n.gather(rq, 0), 0)
    offv = gl.cumsum(nv, axis=0) - nv
    gl.barrier()  # (s_off is m_n's buffer: every link count read before the offsets overwrite them -- _deliver)
    s_off.store(offv)  # (each record's first link in the block)
    total = gl.sum(nv, axis=0)
    gv = gl.arange(0, GROUP_SIZE, layout=LV)
    fl = gl.arange(0, L, layout=LV)
    gl.barrier()
    # the block's links in batches of CAP at most, in order, each ending at a record's end (a neuron's inputs at
    # one time in one batch: its per-delivery send after them, D-2) -- but a record longer than a batch, split
    # (a link's record by search, _unpack: a batch any link range)
    ends = offv + nv
    if TIMES and OW == 1 and SEND1 is not None:  # (the records' times: the waiting sends' check, below)
        mtv = m_t.gather(rq, 0)
    base = gl.to_tensor(0)
    while base < total:
        nxt = gl.max(gl.where((ends > base) & (ends <= base + CAP), ends, base), axis=0)
        n_links = gl.where(nxt > base, nxt, gl.minimum(total, base + CAP)) - base
        if FEW:
            # 1-2. one pass: each link's rank by a one-hot over the owners, its place k NO + o (a record without its
            # block, lost: target -1, skipped)
            LH: gl.constexpr = gl.BlockedLayout([1, NO], [32, 1], [NUM_WARPS, 1], [1, 0])
            oc = gl.arange(0, NO, layout=gl.SliceLayout(0, LH))
            carry = gl.zeros([NO], gl.int32, layout=gl.SliceLayout(0, LH))
            for f0 in range(0, n_links, L):
                f = f0 + fl
                t, w, a, sw, lk = _unpack(f, f < n_links, base, n_take, s_off, m_lo, m_src, s_ltp, s_atp,
                                          STREAM, GROUP_SIZE, STAGE_W, NA, NUM_WARPS, ND)
                m = (f < n_links) & (t >= 0)
                o = gl.where(m, t // OW, -1)
                oh = (gl.convert_layout(o, gl.SliceLayout(1, LH))[:, None] == oc[None, :]).to(gl.int32)
                rank = gl.sum(oh * (gl.cumsum(oh, axis=0) - oh + carry[None, :]), axis=1)
                carry = carry + gl.sum(oh, axis=0)
                rank = gl.convert_layout(rank, LV)
                if VEC:
                    dst = gl.where(m, (rank // U) * (NO * U) + o * U + rank % U, QL - 32 + fl % 32)
                else:
                    dst = gl.where(m, rank * NO + o, QL - 32 + fl % 32)
                _scatter_w(ib_w, ib_x, w, dst, ND)
                if TIMES or SB:  # (each entry's record: its time, its source word)
                    ib_a.scatter(a.to(gl.uint8), dst, 0)
                if OW > 1:  # (an owner's list: each entry its target)
                    ib_t.scatter(t, dst, 0)
                if LOG or NA > ND:  # (each entry's source word: the delivery log's, the indirect slots' connection)
                    ib_s.scatter(sw, dst, 0)
                if NA > ND:  # (its link: the indirect slots' reference)
                    ib_l.scatter(lk, dst, 0)
            b_cnt.scatter(carry, oc, 0)
            depth = gl.max(carry, axis=0)
            gl.barrier()
            if TRACE >= 2:
                n_ev = mark(trace, n_ev, 25, n_links, TRACE_CAP)
        else:
            # each warp places a contiguous quarter of the batch's links (SEG of them: warp w's [w SEG, (w + 1)
            # SEG)), so a link's place needs only its own warp's counts: per (quarter, owner), b_kc
            SEG = ((n_links + L - 1) // L) * 32
            kc = gl.arange(0, NUM_WARPS * GROUP_SIZE, layout=LV)
            b_kc.store(gl.zeros_like(kc))
            gl.barrier()
            # 1. each link's record and target -- kept, by its place in the batch: the only load of it -- and each
            # (quarter, owner)'s links
            wq = fl // 32
            r0 = wq
            if CARRY:  # (the record of each quarter's first link)
                r0 = _search(s_off, base + wq * SEG, 0, n_take, STREAM)
            for c0 in range(0, SEG, 32):
                f = wq * SEG + c0 + fl % 32
                m = f < n_links
                r, r0 = _records_on(base + f, r0, n_take, s_off, STREAM, NUM_WARPS, CARRY)
                link, sw = _link_at(base + f, r, s_off, m_lo, m_src)
                t = _target_at(link, sw, m, s_ltp, GROUP_SIZE)
                k_t.scatter(t.to(k_t.dtype), gl.where(m, f, QL - 32 + fl % 32), 0)
                b_kc.atomic_scatter_add(m.to(gl.int32), gl.where(m, wq * GROUP_SIZE + t // OW, 0), 0)
            gl.barrier()
            if TRACE >= 2:  # (the batch's targets loaded)
                n_ev = mark(trace, n_ev, 24, n_links, TRACE_CAP)
            # each (quarter, owner)'s cursor: the owner's list start + the earlier quarters' links of it
            cnt = gl.zeros_like(gv)
            for wq in gl.static_range(NUM_WARPS):
                cnt += b_kc.gather(wq * GROUP_SIZE + gv, 0)
            start = gl.cumsum(cnt, axis=0) - cnt
            depth = gl.max(cnt, axis=0)
            gl.barrier()
            cur = start
            for wq in gl.static_range(NUM_WARPS):
                c_w = b_kc.gather(wq * GROUP_SIZE + gv, 0)  # (a thread's own owners: read, then overwritten)
                b_kc.scatter(cur, wq * GROUP_SIZE + gv, 0)
                cur = cur + c_w
            gl.barrier()
            # 2. every link to its place in its owner's list, each warp its quarter in order
            n_ev = _place(n_links, SEG, base, n_take, s_off, m_lo, m_src, k_t, s_atp, ib_w, ib_a, ib_t,
                          ib_s, b_tmp, b_kc, STREAM, GROUP_SIZE, NUM_WARPS, STAGE_W, OW, LOG, QL, TIMES,
                          trace, n_ev, TRACE, TRACE_CAP, SRC, ib_x, NA, ND, ib_l, CARRY)
            if TRACE >= 2:  # (their weights loaded, and placed: _place ends at a barrier)
                n_ev = mark(trace, n_ev, 25, depth, TRACE_CAP)
        # 3. the steps (entry k of owner o: FEW, at k NO + o; else at its list's start + k)
        own = lane // OW
        if FEW:
            cnt_l = b_cnt.gather(own, 0)
            st_l = own
            SK: gl.constexpr = NO
        else:  # (the last quarter's cursors, every link placed: each list's end, the next one's start)
            ends_at: gl.constexpr = (NUM_WARPS - 1) * GROUP_SIZE
            st_l = gl.where(own > 0, b_kc.gather(ends_at + gl.maximum(own - 1, 0), 0), 0)
            cnt_l = b_kc.gather(ends_at + own, 0) - st_l
            SK: gl.constexpr = 1
        nodes = pid * GROUP_SIZE + lane
        if OW == 1 and SEND1 is not None:
            # a waiting send: now if its time is over -- the neuron's first input here at another time, or (none
            # here) the batch's last record past it: the records come in time order, so nothing later is at it
            has0 = cnt_l > 0
            if TIMES:
                tm0 = _entry_time(ib_a, m_t, gl.where(has0, st_l, 0)) * T_A + tk
                in_b = (rq < n_take) & (offv < base + n_links) & (ends > base)
                t_last = gl.max(gl.where(in_b, mtv * T_A + tk, float("-inf")), axis=0)
            else:  # (every entry at tk)
                tm0 = gl.zeros_like(lane).to(gl.float32) + tk
                t_last = tk
            flush = pend & mask & gl.where(has0, tm0 != pend_t, t_last > pend_t)
            if gl.max(flush.to(gl.int32), axis=0) > 0:
                state = SEND1(state, flush, pend_t, gl.zeros_like(pend_t), 0, ectx, nodes)
            pend = pend & ~flush
        if VEC:  # (U entries of each thread's owner at once, each picked in registers; steps none below)
            state = _steps_vec(depth, ib_t, ib_w, ib_a, m_t, m_src, ib_s, b_cnt, state, lane, mask, nodes, ectx,
                               RECEIVE,
                               T_A, tk, TIMES, LOG, log_ptr, log_e, log_cap, k_log, GROUP_SIZE, NUM_WARPS, OW, NO,
                               U, SPT, QL, LN, SRC, ib_x, NA, ND, ib_l, s_atp)
            depth = 0
        if OW == 1 and TIMES:  # (each neuron's first entry's time: carried from step to step below)
            t_nx = _entry_time(ib_a, m_t, gl.where(cnt_l > 0, st_l, 0)) * T_A + tk
        for k in range(0, depth):
            if OW == 1:
                # each neuron's k-th inbox entry (a step: one input a neuron, no block-wide reduction), its
                # per-delivery send (SEND1) after its time's last input -- the next entry at a later time; its last
                # entry in the batch waits (pend: the next batch may continue its time)
                on = (k < cnt_l) & mask
                idx = gl.where(on, st_l + k * SK, 0)
                if TIMES:
                    tm = t_nx
                else:  # (every entry at tk)
                    tm = gl.zeros_like(lane).to(gl.float32) + tk
                sw = _src_word(ib_s, ib_a, m_src, idx, SRC, SB)
                state = RECV1(state, on, tm, _gather_w(ib_w, ib_x, idx, on, ib_s, ib_l, s_atp, NA, ND, SPT,
                                                       NUM_WARPS), sw, ectx, nodes)
                if LOG:
                    _log_links(on, idx, ib_a, m_t, ib_s, nodes, log_ptr, log_e, log_cap, k_log)
                nx_on = on & (k + 1 < cnt_l)
                if TIMES:
                    t_nx = _entry_time(ib_a, m_t, gl.where(nx_on, st_l + (k + 1) * SK, 0)) * T_A + tk
                if SEND1 is not None:
                    if TIMES:
                        done = nx_on & (t_nx != tm)
                    else:  # (one time: its inputs all in only past the batch's last)
                        done = gl.zeros_like(nx_on)
                    state = SEND1(state, done, tm, gl.zeros_like(tm), 0, ectx, nodes)
                    last = on & ~nx_on
                    pend = gl.where(on, last, pend)
                    pend_t = gl.where(last, tm, pend_t)
            else:
                # (each owner's next entry, read by its neurons: received by its target)
                on = (k < cnt_l) & mask
                idx = gl.where(on, st_l + k * SK, 0)
                hit = on & (ib_t.gather(idx, 0) == lane)
                if TIMES:
                    tm = _entry_time(ib_a, m_t, idx) * T_A + tk
                else:  # (every entry at tk)
                    tm = gl.zeros_like(lane).to(gl.float32) + tk
                sw = _src_word(ib_s, ib_a, m_src, idx, SRC, SB)
                state = RECEIVE(state, hit, tm, _gather_w(ib_w, ib_x, idx, hit, ib_s, ib_l, s_atp, NA, ND, SPT,
                                                          NUM_WARPS), sw, ectx, nodes)
                if LOG:
                    _log_links(hit, idx, ib_a, m_t, ib_s, nodes, log_ptr, log_e, log_cap, k_log)
        gl.barrier()
        if TRACE >= 2:
            n_ev = mark(trace, n_ev, 26, depth, TRACE_CAP)
        base = base + n_links
    return state, pend, pend_t, n_ev


@gluon.jit
def _steps_vec(depth, ib_t, ib_w, ib_a, m_t, m_src, ib_s, b_cnt, state, lane, mask, nodes, ectx, RECEIVE: gl.constexpr,
               T_A: gl.constexpr, tk, TIMES: gl.constexpr, LOG: gl.constexpr, log_ptr, log_e, log_cap, k_log,
               GROUP_SIZE: gl.constexpr, NUM_WARPS: gl.constexpr, OW: gl.constexpr, NO: gl.constexpr,
               U: gl.constexpr, SPT: gl.constexpr, QL: gl.constexpr, LN: gl.constexpr, SRC: gl.constexpr = False,
               ib_x=(), NA: gl.constexpr = 1, ND: gl.constexpr = 1, ib_l=0, s_atp=0):
    """_walk_batch's steps where an owner spans a thread's neurons or more (VEC): its lists in blocks of U (entry
    k of owner o at (k // U) NO U + o U + k % U), U entries of a thread's owner read at once -- one LDS read a
    thread, the buffers viewed [QL // U, U] -- each picked in registers and spread over the thread's SPT neurons,
    received by its target."""
    L: gl.constexpr = 32 * NUM_WARPS
    LU: gl.constexpr = gl.BlockedLayout([1, U], [32, 1], [NUM_WARPS, 1], [1, 0])
    LS: gl.constexpr = gl.BlockedLayout([1, SPT], [32, 1], [NUM_WARPS, 1], [1, 0])
    SMU: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    tv = ib_t.reinterpret(gl.int32, [QL // U, U], SMU)
    if ND > 0:
        wv = ib_w.reinterpret(gl.float32, [QL // U, U], SMU)
    else:  # placeholder, never touched (no weight inbox)
        wv = tv
    av = ib_a.reinterpret(gl.uint8, [QL // U, U], SMU)  # (each entry's record: _entry_time)
    SB: gl.constexpr = SRC and not LOG and NA <= ND  # (receive's variant from each entry's record: m_src)
    if (SRC and not SB) or NA > ND:  # (each entry's source word: receive's variant, the indirect slots' connection)
        sv = ib_s.reinterpret(gl.int32, [QL // U, U], SMU)
    else:  # placeholder, never touched (ib_s: one without SRC or LOG)
        sv = tv
    if NA > ND:  # (each entry's link: the indirect slots' reference)
        lv = ib_l.reinterpret(gl.int32, [QL // U, U], SMU)
    else:  # placeholder, never touched
        lv = tv
    th = gl.arange(0, L, layout=gl.SliceLayout(1, LU))
    uc = gl.arange(0, U, layout=gl.SliceLayout(0, LU))
    own_t = (th * SPT) // OW  # (each thread's owner: its first neuron's)
    cnt_t = b_cnt.gather(own_t, 0)
    own = lane // OW
    for g in range(0, (depth + U - 1) // U):
        rows = gl.zeros([L, U], gl.int32, LU) + (g * NO + own_t)[:, None]
        tg = tv.gather(rows, 0)
        if ND > 0:
            wg = wv.gather(rows, 0)
        else:  # placeholder, never touched
            wg = tg
        ag, sg, lg, xg = tg, tg, tg, (tg,)  # (placeholders where unused)
        if TIMES or SB:
            ag = av.gather(rows, 0).to(gl.int32)
        if (SRC and not SB) or NA > ND:
            sg = sv.gather(rows, 0)
        if NA > ND:
            lg = lv.gather(rows, 0)
        if ND > 1:  # (the further direct slots' entries, each [QL // U, U] as the weights')
            xg = (ib_x[0].reinterpret(gl.float32, [QL // U, U], SMU).gather(rows, 0),)
            for a in gl.static_range(2, ND):
                xg = xg + (ib_x[a - 1].reinterpret(gl.float32, [QL // U, U], SMU).gather(rows, 0),)
        for u in gl.static_range(U):
            hit, tm, ws, s_n = _vec_entry(u, g, uc, tg, wg, ag, sg, lg, xg, cnt_t, m_t, mask, lane, s_atp, tk, T_A,
                                          TIMES, SRC, NA, ND, U, L, SPT, GROUP_SIZE, LS, LN, SB, m_src)
            state = RECEIVE(state, hit, tm, ws, s_n, ectx, nodes)
            if LOG:
                _log_links(hit, (g * NO + own) * U + u, ib_a, m_t, ib_s, nodes, log_ptr, log_e, log_cap, k_log)
    return state


@gluon.jit
def _vec_entry(u: gl.constexpr, g, uc, tg, wg, ag, sg, lg, xg, cnt_t, m_t, mask, lane, s_atp, tk, T_A: gl.constexpr,
               TIMES: gl.constexpr, SRC: gl.constexpr, NA: gl.constexpr, ND: gl.constexpr, U: gl.constexpr,
               L: gl.constexpr, SPT: gl.constexpr, GROUP_SIZE: gl.constexpr, LS: gl.constexpr, LN: gl.constexpr,
               SB: gl.constexpr = False, m_src=0):
    """_steps_vec's entry u of block g, for its receive: (hit, time, attrs, source word) -- the attrs staged
    directly picked from the block's rows, the rest loaded through the entry's reference (issued here)."""
    sel = uc[None, :] == u
    t_u = gl.where(g * U + u < cnt_t, gl.sum(gl.where(sel, tg, 0), axis=1), -1)  # (past its count: none)
    hit = mask & (_per_neuron(t_u, L, SPT, GROUP_SIZE, LS, LN) == lane)
    if TIMES:
        a_u = m_t.gather(gl.sum(gl.where(sel, ag, 0), axis=1), 0)
        tm = _per_neuron(a_u, L, SPT, GROUP_SIZE, LS, LN) * T_A + tk
    else:  # (every entry at tk)
        tm = gl.zeros_like(lane).to(gl.float32) + tk
    if SB:  # (the entry's record's source word)
        s_n = _per_neuron(m_src.gather(gl.sum(gl.where(sel, ag, 0), axis=1), 0), L, SPT, GROUP_SIZE, LS, LN)
    elif SRC or NA > ND:
        s_n = _per_neuron(gl.sum(gl.where(sel, sg, 0), axis=1), L, SPT, GROUP_SIZE, LS, LN)
    else:
        s_n = gl.zeros_like(lane)
    if ND > 0:
        w_n = _per_neuron(gl.sum(gl.where(sel, wg, 0.0), axis=1), L, SPT, GROUP_SIZE, LS, LN)
    if NA > ND:  # (the rest through the entry's reference)
        l_n = _per_neuron(gl.sum(gl.where(sel, lg, 0), axis=1), L, SPT, GROUP_SIZE, LS, LN)
        rest = _slots_at(_link_block(s_n, l_n, hit, s_atp, NA), hit, ND, NA, SPT, L // 32)
    if NA == 0:  # (no per-link attr read: receive's w unused)
        ws = gl.zeros_like(lane).to(gl.float32)
    elif ND == 0:
        ws = rest
    elif NA > 1:
        ws = (w_n,)
        for a in gl.static_range(1, ND):
            ws = ws + (_per_neuron(gl.sum(gl.where(sel, xg[a - 1], 0.0), axis=1), L, SPT, GROUP_SIZE, LS, LN),)
        if NA > ND:
            ws = ws + rest
    else:
        ws = w_n
    if not SRC:
        s_n = gl.zeros_like(lane)  # (receive's source word: its variant's, unused with one)
    return hit, tm, ws, s_n


@gluon.jit
def _per_neuron(x, L: gl.constexpr, SPT: gl.constexpr, GROUP_SIZE: gl.constexpr, LS: gl.constexpr,
                LN: gl.constexpr):
    """A value per thread ([L]) as every one of its SPT neurons' ([GROUP_SIZE], the program's neuron layout)."""
    x = gl.convert_layout(x, gl.SliceLayout(1, LS))
    x = gl.zeros([L, SPT], x.dtype, layout=LS) + x[:, None]
    return gl.convert_layout(gl.reshape(x, [GROUP_SIZE]), LN)


@gluon.jit
def _rank_equal(key, b_tmp, b_kc, NK: gl.constexpr, NUM_WARPS: gl.constexpr):
    """Per lane of a chunk (key: [32 NUM_WARPS] in the lanes' layout, < NK; an unused lane a negative key of its
    own): how many earlier lanes share its key -- a stable rank: within its warp, by comparing the warp's 32 keys
    (a row each thread, one vectorized read: b_tmp viewed [NUM_WARPS, 32]); across warps, the counts per
    (warp, key) of the earlier warps (b_kc: [NUM_WARPS NK], LDS atomics). Two barriers; the earlier readers of
    b_tmp and b_kc done (a barrier between two calls)."""
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    L: gl.constexpr = 32 * NUM_WARPS
    L2: gl.constexpr = gl.BlockedLayout([1, 32], [32, 1], [NUM_WARPS, 1], [1, 0])
    SM2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    LK: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    b_tmp.store(key)
    kc = gl.arange(0, NUM_WARPS * NK, layout=LK)
    b_kc.store(gl.zeros_like(kc))
    gl.barrier()
    lane = gl.arange(0, L, layout=LV)
    wq = lane // 32
    has = key >= 0
    b_kc.atomic_scatter_add(has.to(gl.int32), gl.where(has, wq * NK + key, 0), 0)
    # within the warp: the warp's 32 keys a row per thread, the earlier lanes' equal ones counted
    ii = gl.arange(0, L, layout=gl.SliceLayout(1, L2))
    jj = gl.arange(0, 32, layout=gl.SliceLayout(0, L2))
    rows = gl.zeros([L, 32], gl.int32, L2) + (ii // 32)[:, None]
    kw = b_tmp.reinterpret(gl.int32, [NUM_WARPS, 32], SM2).gather(rows, 0)
    ki = gl.convert_layout(key, gl.SliceLayout(1, L2))
    within = gl.sum(((kw == ki[:, None]) & (jj[None, :] < (ii % 32)[:, None])).to(gl.int32), axis=1)
    gl.barrier()  # (the counts in)
    rank = gl.convert_layout(within, LV)
    for w2 in gl.static_range(NUM_WARPS - 1):  # (the earlier warps' counts of the key)
        rank += gl.where(has & (wq > w2), b_kc.gather(gl.where(has, w2 * NK + key, 0), 0), 0)
    return rank


@gluon.jit
def _place(n_links, SEG, base, n_take, s_off, m_lo, m_src, k_t, s_atp, ib_w, ib_a, ib_t, ib_s, b_tmp,
           b_kc, STREAM: gl.constexpr, GROUP_SIZE: gl.constexpr, NUM_WARPS: gl.constexpr, STAGE_W: gl.constexpr,
           OW: gl.constexpr, LOG: gl.constexpr, QL: gl.constexpr, TIMES: gl.constexpr, trace=0, n_ev=0,
           TRACE: gl.constexpr = 0, TRACE_CAP: gl.constexpr = 0, SRC: gl.constexpr = False, ib_x=0,
           NA: gl.constexpr = 1, ND: gl.constexpr = 1, ib_l=0, CARRY: gl.constexpr = False):
    """_walk_batch's partition for many owners, its second pass: every link of the batch to its place in its
    owner's list -- each warp its quarter of the batch (SEG links: warp w's [w SEG, (w + 1) SEG)), 32 at a time
    in order: a link's target kept by the first pass (k_t), its record as there (_records_on), its place its
    (warp, owner)'s cursor (b_kc: the owner's list start + the earlier quarters' and chunks' links of it) + its
    rank among its warp's 32 (their keys compared: _rank_in_warp). No warp reads another's keys or cursors: a
    barrier a chunk (against two ranking all lanes and two more for the running counts before, 2026-12-03).
    Returns n_ev (TRACE >= 4: each chunk's loads, rank, placement stamped)."""
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    L: gl.constexpr = 32 * NUM_WARPS
    fl = gl.arange(0, L, layout=LV)
    wq = fl // 32
    f = wq * SEG + fl % 32
    r0 = wq
    if CARRY:  # (the record of each quarter's first link: _records_on)
        r0 = _search(s_off, base + wq * SEG, 0, n_take, STREAM)
    a, r0 = _records_on(base + f, r0, n_take, s_off, STREAM, NUM_WARPS, CARRY)
    lk, sw = _link_at(base + f, a, s_off, m_lo, m_src)
    w = _attrs_at(lk, sw, f < n_links, s_atp, STAGE_W, NA, NUM_WARPS, ND)
    for c0 in range(0, SEG, 32):
        # the next chunk's weights first -- their loads in flight under this chunk's rank and placement
        f_n = f + 32
        a_n, r0 = _records_on(base + f_n, r0, n_take, s_off, STREAM, NUM_WARPS, CARRY)
        lk_n, sw_n = _link_at(base + f_n, a_n, s_off, m_lo, m_src)
        w_n = _attrs_at(lk_n, sw_n, (f_n < n_links) & (c0 + 32 < SEG), s_atp, STAGE_W, NA, NUM_WARPS, ND)
        m = f < n_links
        t = k_t.gather(gl.where(m, f, 0), 0).to(gl.int32)
        if TRACE >= 4:
            t = pin(t)
            w = pin(w)
            n_ev = mark(trace, n_ev, 28, 0, TRACE_CAP)
        kq = gl.where(m, wq * GROUP_SIZE + t // OW, 0)  # (its warp's cursor for its owner)
        within = _rank_in_warp(gl.where(m, t // OW, -1 - fl), b_tmp, NUM_WARPS)  # (unused: a key of its own)
        if TRACE >= 4:
            within = pin(within)
            n_ev = mark(trace, n_ev, 29, 0, TRACE_CAP)
        dst = gl.where(m, b_kc.gather(kq, 0) + within, QL - 32 + fl % 32)
        _scatter_w(ib_w, ib_x, w, dst, ND)
        if TIMES or (SRC and not LOG and NA <= ND):  # (each entry's record: its time, its source word -- SB)
            ib_a.scatter(a.to(gl.uint8), dst, 0)
        if OW > 1:  # (an owner's list: each entry its target)
            ib_t.scatter(t, dst, 0)
        if LOG or NA > ND:  # (each entry's source word: the delivery log's, the indirect slots' connection)
            ib_s.scatter(sw, dst, 0)
        if NA > ND:  # (its link: the indirect slots' reference)
            ib_l.scatter(lk, dst, 0)
        b_kc.atomic_scatter_add(m.to(gl.int32), kq, 0)  # (its warp's cursors on: read above, by its own lanes)
        if TRACE >= 4:
            n_ev = mark(trace, n_ev, 30, 0, TRACE_CAP)
        f, w, a, sw, lk = f_n, w_n, a_n, sw_n, lk_n
    gl.barrier()  # (every entry placed before the steps read them)
    return n_ev


@gluon.jit
def _rank_in_warp(key, b_tmp, NUM_WARPS: gl.constexpr):
    """Per lane (key: [32 NUM_WARPS] in the lanes' layout; an unused lane a negative key of its own): how many
    earlier lanes OF ITS WARP share its key -- each thread its warp's 32 keys as a row (one vectorized read: b_tmp
    viewed [NUM_WARPS, 32]). A warp writes and reads only its own row: one barrier, between the write and the
    reads (the next call's write after this one's reads: a warp's own program order)."""
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    L: gl.constexpr = 32 * NUM_WARPS
    L2: gl.constexpr = gl.BlockedLayout([1, 32], [32, 1], [NUM_WARPS, 1], [1, 0])
    SM2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    b_tmp.store(key)
    gl.barrier()
    ii = gl.arange(0, L, layout=gl.SliceLayout(1, L2))
    jj = gl.arange(0, 32, layout=gl.SliceLayout(0, L2))
    rows = gl.zeros([L, 32], gl.int32, L2) + (ii // 32)[:, None]
    kw = b_tmp.reinterpret(gl.int32, [NUM_WARPS, 32], SM2).gather(rows, 0)
    ki = gl.convert_layout(key, gl.SliceLayout(1, L2))
    within = gl.sum(((kw == ki[:, None]) & (jj[None, :] < (ii % 32)[:, None])).to(gl.int32), axis=1)
    return gl.convert_layout(within, LV)


@gluon.jit
def _log_links(hit, idx, ib_a, m_t, ib_s, nodes, log_ptr, log_e, log_cap, k_log):
    """The delivery log (tests): every link delivered on the lanes hit, its record -- (slot, connection,
    source, target) and its time word -- in delivery order per target."""
    srcword = ib_s.gather(idx, 0)
    zl = gl.zeros_like(nodes)
    at_log = gl.atomic_add(log_ptr + zl, 1, mask=hit)
    lw = hit & (at_log < log_cap)
    rec = log_ptr + 1 + 4 * at_log
    gl.store(rec, zl + k_log, mask=lw)
    gl.store(rec + 1, srcword >> 24, mask=lw)
    gl.store(rec + 2, srcword & 0xFFFFFF, mask=lw)
    gl.store(rec + 3, nodes, mask=lw)
    gl.store(log_e + at_log, _entry_time(ib_a, m_t, idx), mask=lw)


@gluon.jit
def _entry_time(ib_a, m_t, idx):
    """Owner-list entries' time words: their records' (ib_a: each entry's record in the block, a byte -- a
    quarter of a time word's shared memory: Brunel's delivery 6 KiB less, 2026-12-02)."""
    return m_t.gather(ib_a.gather(idx, 0).to(gl.int32), 0)


@gluon.jit
def _slot_records(rec0, cell, b0, nm, table, m_t, m_src, m_lo, m_n, STREAM: gl.constexpr, NUM_WARPS: gl.constexpr,
                  N_SLOTS: gl.constexpr, BLOCK: gl.constexpr, nb):
    """A slot's record source: records b0 .. b0 + STREAM of the slot's run (cell) into the batch's staging, in
    order -- (e, first link, source word, links), a record without its block (links lost) no links. Each record
    ONE 128-bit load. Returns the records staged."""
    LR: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [NUM_WARPS, 1], [1, 0])
    LRQ: gl.constexpr = gl.SliceLayout(1, LR)
    q = b0 + gl.arange(0, STREAM, layout=LRQ)
    rec, ok = _run_rec(cell, q, table, N_SLOTS, BLOCK, nb)
    qv = (q < nm) & ok
    at = gl.multiple_of(4 * rec, 4)
    col = gl.arange(0, 4, layout=gl.SliceLayout(0, LR))
    words = gl.load(rec0 + at[:, None] + col[None, :], mask=qv[:, None] & (col[None, :] < 4), other=0)
    el, st = gl.split(gl.reshape(words, [STREAM, 2, 2]))  # (e, first link), (source word, links)
    e_i, l = gl.split(el)
    srcw, nl = gl.split(st)
    m_t.store(gl.convert_layout(e_i, LRQ).to(gl.float32, bitcast=True))
    m_lo.store(gl.convert_layout(l, LRQ))
    m_src.store(gl.convert_layout(srcw, LRQ))
    m_n.store(gl.where(qv, gl.convert_layout(nl, LRQ), 0))
    return gl.minimum(nm - b0, STREAM)


@gluon.jit
def _shift_table(table, cell, nb, freed, held, LV: gl.constexpr, NUM_WARPS: gl.constexpr):
    """A queue's block table moved down by its freed blocks: entries freed .. held to 0 .. held - freed (the
    chunks in increasing order: a chunk's sources lie above what any earlier chunk wrote)."""
    bi = gl.arange(0, 32 * NUM_WARPS, layout=LV)
    for i0 in range(0, held - freed, 32 * NUM_WARPS):
        m = i0 + bi < held - freed
        v = gl.load(table + cell * nb + freed + i0 + bi, mask=m, other=-1)
        gl.barrier()
        gl.store(table + cell * nb + i0 + bi, v, mask=m)
        gl.barrier()


# ------------------------------------------------- phase 1: the pull


@gluon.jit
def _spike_block(t0, n_tot, n_runs, tab_first, tab_pair, tab_node, tab_time, LK: gl.constexpr,
                 SPK: gl.constexpr, MAX_CJ: gl.constexpr):
    """Spikes t0 .. t0 + SPK of the pull's stream: each spike's run -- of the n_runs, the last whose first
    spike is at or before it, a binary search over the LDS table in stream order (first[0] = 0; runs without
    spikes start where the next one does, so never the last one) --, the run's (connection, slot) pair (tab_pair), and its
    node and time from the history. Returns (t, tv, cj_t, s, e)."""
    t = t0 + gl.arange(0, SPK, layout=LK)
    tv = t < n_tot
    r = _search(tab_first, t, 0, n_runs, MAX_CJ)
    cj_t = tab_pair.gather(r, 0)
    i = (t - tab_first.gather(r, 0)).to(gl.int64)
    s = gl.load((tab_node.gather(cj_t, 0) + 4 * i).to(gl.pointer_type(gl.int32)), mask=tv, other=0)
    e = gl.load((tab_time.gather(cj_t, 0) + 4 * i).to(gl.pointer_type(gl.float32)), mask=tv, other=0.0)
    return t, tv, cj_t, s, e


@gluon.jit
def _pull_headers(plan, n_conns, SK: gl.constexpr, KP: gl.constexpr, MAX_CONNS: gl.constexpr,
                  NUM_WARPS: gl.constexpr):
    """What the pull reads first -- per connection its last-read run ids (both parities: the run's isn't known
    yet), per (connection, history slot) its history's address and cap and its run's header -- loaded first
    thing in a program, before its schedule entry is even back (none of it depends on the entry; the run's
    own values only filter it, _pull): the chain to the headers is plan -> history -> header, issued with the
    entry's and the gate's loads, not after them. Per pair its topology's and directory's addresses and counts
    and its link targets' address too (the plan's, static: _pull's per-pair LDS tables). Read-only: a gated-off
    run just drops it."""
    MAX_CJ: gl.constexpr = MAX_CONNS * KP
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    (hist_addr, topo_addr, link_target_addr, _attr_addr, dir_addr, hcap_p, t_src_p, t_seg_p, t_bkt_p,
     _t_lnk_p, dpairs_p, dwords_p, last_read) = _fused_plan(plan, n_conns)
    ci = gl.arange(0, MAX_CONNS, layout=LV)
    cv = ci < n_conns
    last0 = gl.load(last_read + ci, mask=cv, other=0)
    last1 = gl.load(last_read + n_conns + ci, mask=cv, other=0)
    cj = gl.arange(0, MAX_CJ, layout=LV)
    c_of = cj // KP
    j_of = cj % KP
    vj = (c_of < n_conns) & (j_of < SK)
    hbuf = gl.load(hist_addr + c_of, mask=vj, other=0)
    hcap = gl.load(hcap_p + c_of, mask=vj, other=0)  # (a source program's region: R spikes, history.py)
    hG = gl.load(plan + PLAN_G * n_conns + c_of, mask=vj, other=0)  # (its programs: G; -G a uniform source)
    lastj0 = gl.load(last_read + c_of, mask=vj, other=0)
    lastj1 = gl.load(last_read + n_conns + c_of, mask=vj, other=0)
    hdr = hbuf.to(gl.pointer_type(gl.int32)) + 8 * j_of
    tag = gl.load(hdr.to(gl.pointer_type(gl.int64)), mask=vj, other=0)  # run id and round, read whole
    cnt = gl.load(hdr + 2, mask=vj, other=0)
    wend = gl.load((hdr + 3).to(gl.pointer_type(gl.float32)), mask=vj, other=0.0)
    early = gl.load((hdr + 4).to(gl.pointer_type(gl.float32)), mask=vj, other=float("inf"))
    mcnt = gl.load(hdr + 6, mask=vj, other=0)  # (its merged list's spikes: with the header's words, not after them)
    topo = (gl.load(topo_addr + c_of, mask=vj, other=0), gl.load(t_src_p + c_of, mask=vj, other=0),
            gl.load(t_seg_p + c_of, mask=vj, other=0), gl.load(t_bkt_p + c_of, mask=vj, other=0),
            gl.load(dir_addr + c_of, mask=vj, other=0),
            gl.load(dpairs_p + c_of, mask=vj, other=0), gl.load(dwords_p + c_of, mask=vj, other=0))
    return last0, last1, hbuf, hcap, hG, lastj0, lastj1, tag, cnt, wend, early, mcnt, topo


@gluon.jit
def _fresh_runs(hdrs, last_read, oflags, n_conns, parity, round_id, SK: gl.constexpr, KP: gl.constexpr,
                MAX_CONNS: gl.constexpr, NUM_WARPS: gl.constexpr):
    """Which of its sources' runs a pull takes in (both pulls' first step): per (connection, history slot) pair
    -- cj = c * KP + j -- the run in it newer than the connection's last read (the run's parity picks the
    last-read ids), emitted before this round, not empty. The last-read ids moved on (the other parity's:
    idempotent across programs), and a run that fell out of the history before this consumer read it flagged
    (oflags). Returns (ci, cv: the connections and which exist; c_of, j_of: each pair's; rid: its run id;
    fresh; n_runs: how many are)."""
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    MAX_CJ: gl.constexpr = MAX_CONNS * KP
    last0, last1, _hbuf, _hcap, _hG, lastj0, lastj1, tag, cnt, _wend, _early, _mcnt, _topo = hdrs
    ci = gl.arange(0, MAX_CONNS, layout=LV)
    cv = ci < n_conns
    last_c = gl.where(parity == 0, last0, last1)
    lastj = gl.where(parity == 0, lastj0, lastj1)
    cj = gl.arange(0, MAX_CJ, layout=LV)
    c_of = cj // KP
    j_of = cj % KP
    vj = (c_of < n_conns) & (j_of < SK)
    rid = (tag & 0xFFFFFFFF).to(gl.int32)
    rnd = (tag >> 32).to(gl.int32)
    # per connection: its newest and oldest run newer than last read (the last-read update, the overrun
    # check), reduced over its slots
    newer = vj & (rid > lastj) & (rnd < round_id)
    newest_c = gl.convert_layout(gl.max(gl.reshape(gl.where(newer, rid, 0), [MAX_CONNS, KP]), axis=1), LV)
    oldest_c = gl.convert_layout(gl.min(gl.reshape(gl.where(newer, rid, 2147483647), [MAX_CONNS, KP]), axis=1),
                                 LV)
    newest_c = gl.maximum(newest_c, last_c)
    gl.store(last_read + (1 - parity) * n_conns + ci, newest_c, mask=cv)  # idempotent across programs
    if gl.max((cv & (oldest_c < 2147483647) & (oldest_c > last_c + 1)).to(gl.int32), axis=0) > 0:
        gl.atomic_max(oflags, 1)  # a run fell out of the history before this consumer read it
    fresh = newer & (cnt > 0)
    return ci, cv, c_of, j_of, rid, fresh, gl.sum(fresh.to(gl.int32), axis=0)


@gluon.jit
def _pull(pid, n_groups, plan, n_conns, ring, wmark_ptr, oflags, ctl, k_lo, slot_width, round_id, parity, hdrs,
          trace, n_ev,
          SK: gl.constexpr, KP: gl.constexpr, MAX_CONNS: gl.constexpr,
          N_SLOTS: gl.constexpr, NSP: gl.constexpr, NUM_WARPS: gl.constexpr, GROUP_SIZE: gl.constexpr,
          TRACE: gl.constexpr, TRACE_CAP: gl.constexpr, BLOCK: gl.constexpr, QUEUES: gl.constexpr = False):
    """Phase 1 of program pid: what the sources emitted since this consumer last read them, into the program's
    group's ring -- every fresh source run as it stands (a uniform source's flat list, every spike at one e; a
    non-uniform one's merged list, in (e, node) order: merged once, by the run's last program, _merge_run), the
    runs one stream in (earliest e, connection, run id) order, each spike's segments into the group one record
    each in their cells (_append_segments): the slotted ring's slots (each spike's segment by its arrival, e +
    its bucket's mean: a slot's records in stream order, every one delivered at the slot's time) or QUEUES the
    connections' queues (one delay a connection: one segment
    a spike; a queue's records in its connection's run order, so in e order). Returns (n_ev (tracing), ok).
    Not ok: the ring is too small for the run -- nothing committed (counts, tables, free stack, watermark as
    they were; only scratch past the counts written), its stop flag and the launches' stop word ctl set: the
    program stops here."""
    # (connection, source history slot) pairs, a power of 2; SK: the sources' history depth
    MAX_CJ: gl.constexpr = MAX_CONNS * KP
    SM: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    # per (connection, slot) / per connection vectors, spikes x (connection, slot) for the spike decode,
    # spikes x segments for the expansion
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    # spikes x segments: one spike row per thread row (8 x warps rows), its MSEG segments over 4
    # threads -- per-spike values (three 64-bit pointers among them) held once per thread, not 4x
    LP2: gl.constexpr = gl.BlockedLayout([1, MSEG // 4], [8, 4], [NUM_WARPS, 1], [1, 0])
    LK: gl.constexpr = gl.SliceLayout(1, LP2)
    (_hist_addr, _topo_addr, _link_target_addr, _attr_addr, _dir_addr, _hcap_p, _t_src_p, _t_seg_p, _t_bkt_p,
     _t_lnk_p, _dpairs_p, _dwords_p, last_read) = _fused_plan(plan, n_conns)
    (rec_time, rec_src, rec_lo, rec_n, run_count, _head, flags, table, stack, top, nblk, _lost, run_cap, nb,
     stats) = _ring(ring, BLOCK)

    # No user code in the pull -- it only moves (e, source, link, target) records into the ring;
    #   every hook runs at delivery, in delivery order (strict per-link order)
    # per (connection, slot): its run's header -- one chain (plan -> history -> header) for everything below,
    # loaded first thing in the program (_pull_headers)
    _l0, _l1, hbuf, hcap, hG, _lj0, _lj1, _tag, cnt, wend, early, mcnt, topo = hdrs
    _ci, _cv, _c_of, j_of, _rid, fresh, n_runs = _fresh_runs(hdrs, last_read, oflags, n_conns, parity, round_id,
                                                              SK, KP, MAX_CONNS, NUM_WARPS)
    # each pair's run, its spikes in order: its source's merged list (history.py: its count the header's word 6;
    # a non-uniform source's merged by (e, node), a uniform one's regions concatenated: _merge_if_last)
    G1 = gl.maximum(gl.where(hG < 0, -hG, hG), 1)
    m_base = 8 * SK + SK * G1 + 2 * SK * G1 * hcap + 1
    node_addr = hbuf + 4 * (m_base + j_of * G1 * hcap).to(gl.int64)
    time_addr = hbuf + 4 * (m_base + SK * G1 * hcap + j_of * G1 * hcap).to(gl.int64)
    # per (connection, slot) pair, everything a spike's decode needs, as read-only LDS tables: a
    # spike looks its pair's values up directly (no barriers, no layout conversions per block)
    # (the plan's per-pair values: loaded first thing, _pull_headers) -- written first, not held in registers
    # through the stream's order
    tb_j, nsrc_j, nseg_j, nbkt_w, dbuf_j, dpairs_j, dwords_j = topo
    nbkt_j, ocode_j = nbkt_w & 0xFFFFFF, nbkt_w >> 24  # (the plan's word: its offsets' width code << 24, FusedPlan)
    _j_offs, j_bkt, j_off, j_mean = topology_ptrs(tb_j.to(gl.pointer_type(gl.int32)), nsrc_j, nseg_j, nbkt_j)
    j_doffs, j_dfirst, j_dwords = directory_ptrs(dbuf_j.to(gl.pointer_type(gl.int32)), nsrc_j, dpairs_j)
    tab_node = _table(node_addr, SM)
    tab_time = _table(time_addr, SM)
    tab_off = _table(j_off.to(gl.int64) | ocode_j.to(gl.int64), SM)  # (the offsets' words | their width code)
    if not QUEUES:  # (a queue takes every spike, one segment each: no contract, no buckets)
        tab_wend = _table(gl.where(hG > 0, float("inf"), wend), SM)  # (inf: a non-uniform source, no contract)
        # the segments' buckets: their words' address, its low bit set where two bytes a bucket (past 256)
        tab_gb = _table(j_bkt.to(gl.int64) | (nbkt_j > 256).to(gl.int64), SM)
        tab_mean = _table(j_mean.to(gl.int64), SM)
    tab_doffs = _table(j_doffs.to(gl.int64), SM)
    tab_dfirst = _table(j_dfirst.to(gl.int64), SM)
    tab_dwords = _table(j_dwords.to(gl.int64), SM)
    tab_W = _table(dwords_j, SM)
    n_spk = gl.where(fresh, mcnt, 0)  # (loaded first thing: _pull_headers)
    # the stream: the fresh runs in (earliest e, pair) order -- (earliest e, connection, run id) order: one
    # connection's runs never share an earliest e (their windows apart) -- each run's place in it and its first
    # spike. All at one e (a uniform round): one scan, its spikes and runs packed in one word (spikes << 32 | runs);
    # else the runs before each and their spikes, by comparison with every run (in LDS). No scan or reduction inside
    # a data-dependent loop or branch (a scan an e-group until 2026-12-25): each gets a fallback for a diverged warp
    # (ptxas), and Brunel's kernel then 161 registers for 128 -- 3 programs a multiprocessor for 4.
    # The rest: past the fresh runs (the stream's search never reaches them).
    ek = gl.where(fresh, early, float("inf"))
    cj = gl.arange(0, MAX_CJ, layout=LV)
    v = gl.where(fresh, (n_spk.to(gl.int64) << 32) | 1, 0)
    before = gl.cumsum(v, axis=0) - v
    place = (before & 0xFFFFFFFF).to(gl.int32)
    first = (before >> 32).to(gl.int32)
    n_tot = gl.sum(n_spk, axis=0)
    if gl.min(ek, axis=0) < gl.max(gl.where(fresh, early, float("-inf")), axis=0):
        s_ek = _table(ek, SM)
        s_nspk = _table(n_spk, SM)
        gl.barrier()
        place = gl.zeros_like(cj)
        first = gl.zeros_like(cj)
        for j in range(0, n_conns * KP):
            at = gl.zeros_like(cj) + j
            ek_j = s_ek.gather(at, 0)
            is_before = (ek_j < ek) | ((ek_j == ek) & (at < cj))
            place += (is_before & (ek_j < float("inf"))).to(gl.int32)
            first += gl.where(is_before, s_nspk.gather(at, 0), 0)  # (no fresh run: no spikes)
    order = gl.where(fresh, place, gl.maximum(cj, n_runs))
    wmark = gl.load(wmark_ptr + pid)
    # in stream order: each run's first spike and its pair
    tab_first = gl.allocate_shared_memory(gl.int32, [MAX_CJ], SM)
    tab_pair = gl.allocate_shared_memory(gl.int32, [MAX_CJ], SM)
    tab_first.scatter(first, order, 0)
    tab_pair.scatter(cj, order, 0)
    # this group's cells -- their records and blocks held, in LDS through the pull (_append_segments: the
    # program the runs' only writer) -- and its free stack's top; committed at the end if the pull fits
    NSV: gl.constexpr = NSP if NSP > 32 * NUM_WARPS else 32 * NUM_WARPS  # (a vector of the cells, no lane twice)
    sl = gl.arange(0, NSV, layout=LV)
    s_tail = gl.allocate_shared_memory(gl.int32, [NSV], SM)
    s_held = gl.allocate_shared_memory(gl.int32, [NSV], SM)
    b_tmp = gl.allocate_shared_memory(gl.int32, [32 * NUM_WARPS], SM)
    b_kc = gl.allocate_shared_memory(gl.int32, [NUM_WARPS * NSV], SM)  # (_rank_equal's counts per warp and cell)
    # the spikes an append takes at once (SPN: its barriers per tile, not per block of SPK), as decoded: segments
    # taken, segments, links, e, source word, buckets, offsets, bucket means (_append_segments)
    SPN: gl.constexpr = 4 * SPK
    # the decode's blocks: SPK spikes (spikes x segments, LP2's rows), or QUEUES (a segment a spike) all SPN at
    # once, a lane each -- the directory's dependent loads once for them all
    SPB: gl.constexpr = SPN if QUEUES else SPK
    LB: gl.constexpr = LV if QUEUES else LK
    sp_m = gl.allocate_shared_memory(gl.int32, [SPN], SM)
    sp_first = gl.allocate_shared_memory(gl.int32, [SPN], SM)
    sp_a = gl.allocate_shared_memory(gl.int32, [SPN], SM)
    sp_b = gl.allocate_shared_memory(gl.int32, [SPN], SM)
    sp_lb = gl.allocate_shared_memory(gl.int32, [SPN], SM)
    sp_le = gl.allocate_shared_memory(gl.int32, [SPN], SM)
    sp_e = gl.allocate_shared_memory(gl.float32, [SPN], SM)
    sp_srcw = gl.allocate_shared_memory(gl.int32, [SPN], SM)
    sp_gb = gl.allocate_shared_memory(gl.int64, [SPN], SM)
    sp_off = gl.allocate_shared_memory(gl.int64, [SPN], SM)
    sp_mean = gl.allocate_shared_memory(gl.int64, [SPN], SM)
    s_tail.store(gl.load(run_count + pid * N_SLOTS + sl, mask=sl < N_SLOTS, other=0))
    s_held.store(gl.load(nblk + pid * N_SLOTS + sl, mask=sl < N_SLOTS, other=0))
    top0 = gl.load(top + pid)
    tp = top0
    lack = gl.to_tensor(0)  # blocks the stack (or a cell's table) couldn't give
    gl.barrier()
    violated = gl.to_tensor(0)
    e_max = gl.to_tensor(float("-inf"))
    if TRACE >= 2:
        n_runs = pin_s(n_runs)
        n_ev = mark(trace, n_ev, 10, n_runs, TRACE_CAP)
    # the stream SPN spikes at a time, in blocks spanning runs and connections: their blocks decoded into the
    # spike tables, then one append
    for c0 in range(0, n_tot, SPN):
        for t0 in range(c0, gl.minimum(n_tot, c0 + SPN), SPB):
            # (loading the next block's spikes here, before this block's appends -- a pipeline over the
            # blocks -- was no faster on the 4090: limitations.md)
            t, tv, cj_t, s, e = _spike_block(t0, n_tot, n_runs, tab_first, tab_pair, tab_node, tab_time, LB, SPB,
                                             MAX_CJ)
            if TRACE >= 2:
                s = pin(s)
                e = pin(e)
                n_ev = mark(trace, n_ev, 11, gl.sum(tv.to(gl.int32), axis=0), TRACE_CAP)
            # GAP (D-10): source.x unsupported for now; taken at emission, it would be read off
            #   the history here, next to the spike's node and e, and travel with its records
            c_t = cj_t // KP
            a, b, lb, le = _segments_of(s, tv, pid, tab_doffs.gather(cj_t, 0).to(gl.pointer_type(gl.int32)),
                                        tab_dfirst.gather(cj_t, 0).to(gl.pointer_type(gl.int64)),
                                        tab_dwords.gather(cj_t, 0).to(gl.pointer_type(gl.int32)),
                                        tab_W.gather(cj_t, 0))
            if TRACE >= 2:
                b = pin(b)
                n_ev = mark(trace, n_ev, 12, gl.sum((b > a).to(gl.int32), axis=0), TRACE_CAP)
            if QUEUES:  # (a queue takes every spike: its delivery merges by arrival)
                take = tv
            else:
                # (the uniform contract, a uniform source's spikes only: none below the watermark -- the
                # uniform spikes taken before -- or past its run's window, else flag 2; a non-uniform source's
                # spikes all taken: a slot's time is its links' time, whatever their order in it)
                wend_t = tab_wend.gather(cj_t, 0)
                uni = wend_t < float("inf")
                take = tv & ((e >= wmark) | ~uni) & (e < wend_t)
                has = b > a
                violated = gl.maximum(violated, gl.max((tv & has & ~take).to(gl.int32), axis=0))
                e_max = gl.maximum(e_max, gl.max(gl.where(take & has & uni, e, float("-inf")), axis=0))
            ip = (t0 - c0) + gl.arange(0, SPB, layout=LB)  # (the block's places in the spike tables)
            sp_m.scatter(gl.where(take, b - a, 0), ip, 0)
            sp_a.scatter(a, ip, 0)
            sp_b.scatter(b, ip, 0)
            sp_lb.scatter(lb, ip, 0)
            sp_le.scatter(le, ip, 0)
            sp_e.scatter(e, ip, 0)
            sp_srcw.scatter((c_t << 24) | s, ip, 0)
            sp_off.scatter(tab_off.gather(cj_t, 0), ip, 0)
            if not QUEUES:
                sp_gb.scatter(tab_gb.gather(cj_t, 0), ip, 0)  # (an address and the buckets' width bit)
                sp_mean.scatter(tab_mean.gather(cj_t, 0), ip, 0)
            if TRACE >= 2:
                n_ev = mark(trace, n_ev, 13, gl.sum(gl.where(take, b - a, 0), axis=0), TRACE_CAP)
        n_ev, tp, lack = _append_segments(
            gl.minimum(n_tot - c0, SPN), sp_m, sp_first, sp_a, sp_b, sp_lb, sp_le, sp_e, sp_srcw, sp_gb, sp_off,
            sp_mean, s_tail, s_held, b_tmp, b_kc, tp, lack, pid, k_lo, slot_width, rec_src, flags, trace, n_ev, table,
            stack, N_SLOTS, NSV, run_cap, SPN, TRACE, TRACE_CAP, NUM_WARPS, BLOCK, nb, QUEUES)
    if violated > 0:
        gl.atomic_max(flags + 2, 1)
    if TRACE >= 3:
        n_ev = mark(trace, n_ev, 19, 0, TRACE_CAP)
    ok = lack == 0
    tails = s_tail.load(LV)
    helds = s_held.load(LV)
    # the run's status: the blocks the group holds -- would hold, if it didn't fit (+ every cell's lacking)
    missing = gl.sum(gl.where(sl < N_SLOTS, gl.maximum((tails + BLOCK - 1) // BLOCK - helds, 0), 0), axis=0)
    gl.store(stats + 2 * pid, nb - tp + missing)
    gl.store(stats + 2 * pid + 1, 0)
    if ok:
        gl.store(run_count + pid * N_SLOTS + sl, tails, mask=sl < N_SLOTS)
        gl.store(nblk + pid * N_SLOTS + sl, helds, mask=sl < N_SLOTS)
        gl.store(top + pid, tp)
    if TRACE >= 3:
        n_ev = mark(trace, n_ev, 21, 0, TRACE_CAP)
    if ok:
        if not QUEUES:
            gl.store(wmark_ptr + pid, gl.maximum(wmark, e_max))
    else:
        # a ring too small for this run: nothing committed; the run stops here, and with it every run that
        # starts after (_run_gate) -- the host resizes and runs them again (naer2/sim/recovery.py)
        gl.atomic_max(flags + FLAG_STOPPED, 1)
        gl.atomic_max(ctl, 1)
    gl.barrier()  # this program's ring entries are complete before it delivers
    if TRACE:
        n_ev = mark(trace, n_ev, 2, n_tot, TRACE_CAP)
    return n_ev, ok


# ------------------------------------------------- phase 2: delivery


@gluon.jit
def _deliver(state, pid, n_groups, plan, n_conns, ring, k_lo, k_hi, offs, lane, mask,
             log_ptr, log_cap, trace, n_ev, ectx, RECEIVE: gl.constexpr, GROUP_SIZE: gl.constexpr,
             N_SLOTS: gl.constexpr, STREAM: gl.constexpr, U: gl.constexpr,
             SPT: gl.constexpr, NUM_WARPS: gl.constexpr, MAX_CONNS: gl.constexpr, LOG: gl.constexpr,
             TRACE: gl.constexpr, TRACE_CAP: gl.constexpr, BLOCK: gl.constexpr, STAGE_W: gl.constexpr = True,
             T_A: gl.constexpr = 1.0, T_C: gl.constexpr = 0.0, T_B: gl.constexpr = 0.0,
             QUEUES: gl.constexpr = False, t_cut=0.0, RECV1: gl.constexpr = None, SEND1: gl.constexpr = None,
             OW: gl.constexpr = 1, SRC: gl.constexpr = False, NA: gl.constexpr = 1, ND: gl.constexpr = 1):
    """Phase 2 of program pid: its group's records delivered (SPIKES.md: one delivery) -- a record source
    staging them in delivery order, a batch at a time, each batch walked over owner lists (_walk_batch: OW; the
    receive RECEIVE per entry, or RECV1 and SEND1 per neuron and time). state: the tuple of node attrs receive
    touches, [GROUP_SIZE] tensors in the program's neuron layout (lane's). ectx: the run's history slot for
    spikes inside delivery (_emit_ctx; () without any).
    The record sources: QUEUES, the population's queues (_pull) merged by arrival up to t_cut (the run's
    end), each from its head (_merge_segments) -- then each head moved on, its passed blocks freed; else the due
    slots k_lo..k_hi, each its records in order (_slot_records), at the slot's time -- then its blocks freed but
    its keep. The log's time word is the record's: a slot's e, a queue's arrival. Returns (state, n_ev)."""
    LT: gl.constexpr = gl.BlockedLayout([SPT, U], [32, 1], [NUM_WARPS, 1], [1, 0])
    LN: gl.constexpr = gl.SliceLayout(1, LT)
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    SM: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    gl.static_assert(GROUP_SIZE == 32 * NUM_WARPS * SPT, "a group: SPT neurons a lane, every lane of every warp")
    (_hist_addr, _topo_addr, _link_target_addr, attr_addr, _dir_addr, _hcap_p, _t_src_p, _t_seg_p, _t_bkt_p,
     _t_lnk_p, _dpairs_p, _dwords_p, _last_read) = _fused_plan(plan, n_conns)
    (rec_time, rec_src, rec_lo, rec_n, run_count, head_p, _flags, table, stack, top, nblk, lost, run_cap, nb,
     stats) = _ring(ring, BLOCK)
    keep_n = gl.load(ring + H_KEEP).to(gl.int32)  # (the blocks a delivered slot keeps: Ring.keep)
    log_e = (log_ptr + 4 * log_cap + 1).to(gl.pointer_type(gl.float32))
    # the connections' attribute blocks (NA slots a link, D-7: the most per-link attrs any variant's receive
    # reads) and link targets, read-only tables
    cq = gl.arange(0, MAX_CONNS, layout=LV)
    s_atp = gl.allocate_shared_memory(gl.int64, [MAX_CONNS], SM)
    if STAGE_W:  # (no per-link attr read: the table unused)
        s_atp.store(gl.load(attr_addr + cq, mask=cq < n_conns, other=0))
    s_ltp = _table(gl.load(_link_target_addr + cq, mask=cq < n_conns, other=0), SM)
    # a batch's records as staged (m_*: time word, source word, first link, links), their links' offsets, the
    # owner lists (ib_*), the partition's counts; a batch up to QL links (Brunel: ~25 a segment, PD14 ~1.6)
    # (the dumps inside, their last 32 words: shared memory limits the programs per multiprocessor here --
    # Brunel on the 4090, 48.7 -> 32.7 KiB with the inboxes' (2026-11-30), -> 28.7 with b_shared below: 2 -> 3
    # programs, the 1 KiB the driver reserves per program counted -- 3 x 32.7 KiB "fit" 100 KiB, 3 x 33.7 don't)
    # (a few-owner batch: QL // owners links at most, the lists interleaved -- a slot's block whole)
    QL: gl.constexpr = QLC if QUEUES else (4 * STREAM if GROUP_SIZE // OW <= 16 else 2 * STREAM)
    m_t = gl.allocate_shared_memory(gl.float32, [STREAM], SM)
    m_src = gl.allocate_shared_memory(gl.int32, [STREAM], SM)
    m_lo = gl.allocate_shared_memory(gl.int32, [STREAM], SM)
    m_n = gl.allocate_shared_memory(gl.int32, [STREAM], SM)
    s_off = m_n  # (each record's first link, over its link count: read before -- _walk_batch)
    if ND > 0:  # (ND 0: every slot through the entry's reference, no weight inbox)
        ib_w = gl.allocate_shared_memory(gl.float32, [QL], SM)
    else:  # placeholder, never touched
        ib_w = m_t
    # each entry's attr slots: the first ND staged (slot a's QL words in ib_x[a - 1]), the rest through its reference
    # -- its link (ib_l) and source word (ib_s: its connection) -- loaded at receive (_gather_w). ND: every one,
    # unless the program then needs more shared memory than the device gives one (PopulationRuntime._direct_slots)
    ib_x = (ib_w,)  # (ND 1: a placeholder)
    if ND > 1:
        ib_x = (gl.allocate_shared_memory(gl.float32, [QL], SM),)
        for a in gl.static_range(2, ND):
            ib_x = ib_x + (gl.allocate_shared_memory(gl.float32, [QL], SM),)
    if NA > ND:
        ib_l = gl.allocate_shared_memory(gl.int32, [QL], SM)
    else:  # placeholder, never touched
        ib_l = m_t
    # (an entry's record in the block, a byte: _entry_time)
    gl.static_assert(STREAM <= 256, "a block's records index a byte (ib_a)")
    ib_a = gl.allocate_shared_memory(gl.uint8, [QL], SM)
    b_tmp = gl.allocate_shared_memory(gl.int32, [32 * NUM_WARPS], SM)
    # few owners: their counts; many: a batch's targets by link (k_t), the counts read off the cursors (b_kc)
    if GROUP_SIZE // OW <= 16:
        b_cnt = gl.allocate_shared_memory(gl.int32, [GROUP_SIZE], SM)
        k_t = b_tmp  # placeholder, never touched
    else:
        b_cnt = b_tmp  # placeholder, never touched
        if GROUP_SIZE <= 256:
            k_t = gl.allocate_shared_memory(gl.uint8, [QL], SM)
        else:
            k_t = gl.allocate_shared_memory(gl.uint16, [QL], SM)
    # many owners: _rank_equal's counts per warp and owner (_place); QUEUES: the merge's candidates' arrivals per
    # queue (s_arr) -- ONE buffer, never live at once (the merge writes all of s_arr first and reads it only
    # itself, a barrier at its end; the walk's ranks come after, a barrier after the walk): Brunel's delivery 4 KiB
    # less, 3 programs a multiprocessor on the 4090 instead of 2 (with each one's 1 KiB reserved: 2026-12-02)
    NKC: gl.constexpr = NUM_WARPS * GROUP_SIZE if GROUP_SIZE // OW > 16 else 0
    NARR: gl.constexpr = MAX_CONNS * STREAM if QUEUES else 0
    if NKC > 0 or NARR > 0:
        b_shared = gl.allocate_shared_memory(gl.int32, [NKC if NKC > NARR else NARR], SM)
    else:  # placeholder, never touched
        b_shared = b_tmp
    if NKC > 0:
        b_kc = b_shared.slice(0, NKC)
    else:  # placeholder, never touched
        b_kc = b_tmp
    if OW > 1:
        ib_t = gl.allocate_shared_memory(gl.int32, [QL], SM)
    else:  # placeholder, never touched
        ib_t = b_tmp
    if LOG or NA > ND:  # (each inbox entry's source word: the delivery log's; the indirect attr slots' connection)
        ib_s = gl.allocate_shared_memory(gl.int32, [QL], SM)
    else:  # placeholder, never touched
        ib_s = b_tmp
    if QUEUES:  # the merge's candidates' arrivals per queue (b_shared's), each connection's (one) delay
        s_arr = b_shared.slice(0, NARR).reinterpret(gl.float32, [NARR], SM)
        cv = gl.arange(0, MAX_CONNS, layout=LV)
        dcls = gl.load((plan + 20 * n_conns + cv).to(gl.pointer_type(gl.float32)), mask=cv < n_conns, other=0.0)
    gl.barrier()
    tp = gl.load(top + pid)  # the group's free-stack top through the delivery, stored once at its end
    lost_v = gl.load(lost)
    # each neuron's per-delivery send waiting for its time's last inputs, and that time (_walk_batch)
    pend = gl.zeros_like(lane) != 0
    pend_t = gl.zeros_like(lane).to(gl.float32)
    if QUEUES:
        # the queues' segment records merged by arrival, a block at a time, until nothing more arrives before
        # t_cut -- each record's time word its arrival
        cellv = pid * N_SLOTS + cv
        cvm = cv < N_SLOTS
        tails = gl.load(run_count + cellv, mask=cvm, other=0)
        heads = gl.load(head_p + cellv, mask=cvm, other=0)
        cur = gl.zeros_like(cv)
        more = gl.to_tensor(1)
        while more > 0:
            nq, taken, n_ev = _merge_segments(rec_time, rec_src - 1, pid * N_SLOTS, cur, tails, dcls, cv, s_arr,
                                              m_t, m_src, m_lo, m_n, table, STREAM, NUM_WARPS, N_SLOTS, BLOCK, nb,
                                              heads, t_cut, trace, n_ev, TRACE, TRACE_CAP)
            cur = cur + taken
            more = nq
            if TRACE:
                n_ev = mark(trace, n_ev, 5, nq, TRACE_CAP)
            state, pend, pend_t, n_ev = _walk_batch(
                                nq, m_t, m_src, m_lo, m_n, s_off, ib_w, ib_a, ib_t, b_cnt, k_t, b_tmp,
                                b_kc, s_atp, s_ltp, state, pend, pend_t, lane, mask, pid, ectx, RECEIVE, RECV1, SEND1, GROUP_SIZE,
                                STREAM, NUM_WARPS, STAGE_W, OW, 1.0, 0.0, LOG, ib_s, log_ptr, log_e,
                                log_cap, k_lo, QL, U, SPT, trace, n_ev, TRACE, TRACE_CAP, SRC, ib_x, NA, ND, ib_l,
                                True)  # (CARRY: a queue's records all have links)
            if TRACE:
                n_ev = mark(trace, n_ev, 6, nq, TRACE_CAP)
            gl.barrier()
        # each queue: its head on, its passed blocks back on the free stack, its table shifted down
        for c in gl.static_range(N_SLOTS):
            cell = pid * N_SLOTS + c
            h = _pick(cv == c, heads + cur)
            n = _pick(cv == c, tails)
            held = gl.load(nblk + cell)
            freed = gl.minimum(h // BLOCK, held)
            if freed > 0:
                tp = _free_blocks(table, stack, tp, pid, cell, 0, freed, lost_v, LV, nb, NUM_WARPS)
                _shift_table(table, cell, nb, freed, held, LV, NUM_WARPS)
                gl.store(nblk + cell, held - freed)
            gl.store(run_count + cell, n - freed * BLOCK)
            gl.store(head_p + cell, h - freed * BLOCK)
    else:  # the slotted ring: its due slots, each its records in order at its time
        need = gl.to_tensor(0)  # (the most blocks a delivered slot's records fill: the sizer's keep, Ring.keep)
        for k in range(k_lo, k_hi + 1):
            cell = pid * N_SLOTS + k % N_SLOTS
            tk = k.to(gl.float32) * T_C + T_B  # (the delivery time's per-slot term: receive's time, above _pin_first)
            nm = gl.minimum(gl.load(run_count + cell), run_cap)
            need = gl.maximum(need, (nm + BLOCK - 1) // BLOCK)
            held = gl.load(nblk + cell)  # (for freeing below: read with the counts, its latency hidden)
            if TRACE:
                nm = pin_s(nm)
                n_ev = mark(trace, n_ev, 3, nm, TRACE_CAP)
            for b0 in range(0, nm, STREAM):
                nq = _slot_records(rec_src - 1, cell, b0, nm, table, m_t, m_src, m_lo, m_n, STREAM, NUM_WARPS,
                                   N_SLOTS, BLOCK, nb)
                if TRACE:
                    n_ev = mark(trace, n_ev, 5, nq, TRACE_CAP)
                state, pend, pend_t, n_ev = _walk_batch(
                                    nq, m_t, m_src, m_lo, m_n, s_off, ib_w, ib_a, ib_t, b_cnt, k_t,
                                    b_tmp, b_kc, s_atp, s_ltp, state, pend, pend_t, lane, mask, pid, ectx, RECEIVE, RECV1, SEND1,
                                    GROUP_SIZE, STREAM, NUM_WARPS, STAGE_W, OW, T_A, tk, LOG, ib_s, log_ptr,
                                    log_e, log_cap, k, QL, U, SPT, trace, n_ev, TRACE, TRACE_CAP, SRC, ib_x, NA, ND, ib_l)
                if TRACE:
                    state = _pin_first(state)
                    n_ev = mark(trace, n_ev, 6, nq, TRACE_CAP)
                gl.barrier()
                if TRACE >= 3:
                    n_ev = mark(trace, n_ev, 22, 0, TRACE_CAP)
            # the delivered cell's blocks back on the group's free stack but its first keep_n (Ring.keep: the
            # slot's next run starts with them, no fix-up for what they hold; none once links were lost -- a table
            # may hold missing blocks then, never to be kept)
            keep = gl.where(lost_v != 0, 0, gl.minimum(held, keep_n))
            tp = _free_blocks(table, stack, tp, pid, cell, keep, held, lost_v, LV, nb, NUM_WARPS)
            if held > keep:
                gl.store(nblk + cell, keep)
            if TRACE >= 3:
                n_ev = mark(trace, n_ev, 23, pin_s(tp), TRACE_CAP)
            gl.store(run_count + cell, 0)
        # the group's stats word: that need (the run's status, the sizer's keep: RingSizer.follow)
        gl.store(stats + 2 * pid + 1, need)
    if OW == 1 and SEND1 is not None:  # the sends still waiting: their times' inputs are all in now
        if gl.max((pend & mask).to(gl.int32), axis=0) > 0:
            state = SEND1(state, pend & mask, pend_t, gl.zeros_like(pend_t), 0, ectx, pid * GROUP_SIZE + lane)
    gl.store(top + pid, tp)
    if TRACE:
        n_ev = mark(trace, n_ev, 7, 0, TRACE_CAP)
    return state, n_ev


# ------------------------------------------------- phase 3: emission


@gluon.jit
def _emit_spikes(fires, e, offs, pid, n_groups, history, hist_cap, run_id, K: gl.constexpr, SPT: gl.constexpr,
                 NUM_WARPS: gl.constexpr):
    """One n2.spike() site's spikes into the history: fires (which lanes
    spiked) and e (their emission times), [GROUP_SIZE] in the program's
    neuron layout -- into program pid's own region of the run (hist_cap
    spikes, history.py), after what its earlier sites put there, in lane
    order: a fixed place, whatever the other programs do. A run can call
    this any number of times (D-3: several sites, a neuron spiking more than
    once, a site in a loop)."""
    LS: gl.constexpr = gl.BlockedLayout([SPT], [32], [NUM_WARPS], [0])
    _n_fire = fires.to(gl.int32)
    _local_pos = gl.convert_layout(gl.cumsum(gl.convert_layout(_n_fire, LS), axis=0), fires.type.layout) - _n_fire
    n_emit = gl.sum(_n_fire, axis=0)
    # the region holds hist_cap (EmissionHistory: its run cap over the programs, default one spike per neuron);
    #   past it the overflow flag (the runtime raises: PopulationRuntime.check)
    (h_tag, h_count, h_wend, h_min, h_counts, h_node, h_time, h_overflow) = history_ptrs(
        history, run_id % K, K, n_groups, hist_cap)
    base = gl.atomic_add(h_counts + pid, n_emit)  # (the program's own count: its sites one after another)
    gl.atomic_add(h_count, n_emit)  # (the run's: a sum, in any order)
    at = pid * hist_cap + base + _local_pos
    put = fires & (base + _local_pos < hist_cap)
    if base + n_emit > hist_cap:
        gl.atomic_max(h_overflow, 1)
    gl.store(h_node + at, offs, mask=put)
    gl.store(h_time + at, e, mask=put)
    gl.atomic_min(h_min, gl.min(gl.where(put, e, float("inf")), axis=0))


@gluon.jit
def _any_lane(m):
    """Whether any lane of the mask m is set: a lowered while loop's test (IfTransformer) -- m [GROUP_SIZE] (the
    program's neurons) or [NUM_WARPS, GROUP_SIZE // NUM_WARPS] (delivery's rows, in receive)."""
    x = m.to(gl.int32)
    if len(x.shape) == 2:
        x = gl.max(x, axis=1)
    return gl.max(x, axis=0) > 0


@gluon.jit
def _emit_ctx(pid, n_groups, history, hist_cap, run_id, K: gl.constexpr):
    """Program pid's region of the run's history slot, for spikes inside delivery (_emit_delivered): (its count,
    the run's count, earliest, its nodes, its times, overflow, its cap)."""
    (_h_tag, h_count, _h_wend, h_min, h_counts, h_node, h_time, h_overflow) = history_ptrs(
        history, run_id % K, K, n_groups, hist_cap)
    return (h_counts + pid, h_count, h_min, h_node + pid * hist_cap, h_time + pid * hist_cap, h_overflow, hist_cap)


@gluon.jit
def _emit_delivered(fire, t, nodes, ectx):
    """An n2.spike() site inside delivery (D-3: in receive, or a send after every delivery): the lanes in fire
    spike at t, straight into the program's region of the run's history (ectx: _emit_ctx) -- a run's slot is
    read only after the run. The queues' batch walk only (_walk_batch: fire over the program's neurons, any
    number of lanes; the template rejects it for a slotted ring, whose walk has a row per warp). Each firing lane
    its place by an atomic -- the run merged into (e, node) order at its end, _merge_run. nodes: the lanes' neurons;
    t: the spike time (broadcast to fire)."""
    gl.static_assert(len(fire.shape) == 1, "spikes inside delivery: the queues' batch walk only")
    p_count, h_count, h_min, h_node, h_time, h_overflow, hist_cap = ectx
    # (per lane, masked: no block-wide reduction -- it runs per step of the walk, firing lanes are rare, and a
    # lane that doesn't fire issues its atomics predicated off. Relaxed: only atomic -- the run's close orders the
    # region before its merge, _merge_if_last. The default, acq_rel, puts barriers around each on AMD, outside the
    # mask: ~10 a step, spikes or none, 2026-12-25)
    zero1 = gl.zeros_like(fire.to(gl.int32))
    pos1 = gl.atomic_add(p_count + zero1, 1, mask=fire, sem="relaxed")
    gl.atomic_add(h_count + zero1, 1, mask=fire, sem="relaxed")
    put1 = fire & (pos1 < hist_cap)
    tt1 = t + gl.zeros_like(zero1.to(gl.float32))
    gl.store(h_node + pos1, nodes, mask=put1)
    gl.store(h_time + pos1, tt1, mask=put1)
    gl.atomic_min(h_min + zero1, tt1, mask=put1, sem="relaxed")
    gl.atomic_max(h_overflow + zero1, 1, mask=fire & (pos1 >= hist_cap), sem="relaxed")


@gluon.jit
def _region_reset(pid, n_groups, history, hist_cap, run_id, K: gl.constexpr):
    """Program pid's count of the run's slot to 0, at its run's start, before it emits: the slot's old
    run stays whole until its producer's next run writes it -- a consumer still reading it (K - 1 runs behind)
    reads its region counts mid-pull, after its header (history.py). The program the count's only writer."""
    (_ht, _hc, _hw, _hm, h_counts, _hn, _hti, _ho) = history_ptrs(history, run_id % K, K, n_groups, hist_cap)
    gl.store(h_counts + pid, 0)


MB = gl.constexpr(1024)  # time bins a run's merge counts its spikes in (fine: ~1 spike a bin at Brunel's rates)


@gluon.jit
def _mbin(e, lo, inv):
    """A spike's time bin in its run's merge (MB over [earliest e, window end)): monotone in e."""
    return gl.minimum(gl.maximum(gl.floor((e - lo) * inv).to(gl.int32), 0), MB - 1)


@gluon.jit
def _merge_if_last(pid, n_groups, history, hist_cap, run_id, t_end, K: gl.constexpr, NUM_WARPS: gl.constexpr,
                   GS: gl.constexpr, UNIFORM: gl.constexpr = False):
    """A producer program's close of its run (SPIKES.md: a source run sorted once): its region written, it counts
    itself done -- one atomic, acquire-release at GPU scope -- and the program that completes the count (the run's
    last: in its launch or a rerun) merges the run into its merged list: by (e, node) (_merge_run), or UNIFORM
    (every spike at the window's start, each region in lane order: node order) its regions concatenated in
    program order (_concat_run) -- the same list every time, whatever the programs' timing (2026-12-04: a
    uniform producer's one flat list, placed by atomics, ordered its consumers' sums differently every run)."""
    (_ht, _hc, _hw, h_min, h_counts, h_node, h_time, _ho) = history_ptrs(history, run_id % K, K, n_groups, hist_cap)
    done_p, mcnt_p, mnode, mtime, snode, stime = history_merged(history, run_id % K, K, n_groups, hist_cap)
    gl.barrier()  # (every warp's region stores, the region's sort, before the count)
    if gl.atomic_add(done_p, 1, sem="acq_rel", scope="gpu") == n_groups - 1:
        if UNIFORM:
            _concat_run(n_groups, h_counts, h_node, h_time, hist_cap, mcnt_p, mnode, mtime, NUM_WARPS, GS)
        else:
            _merge_run(n_groups, h_counts, h_node, h_time, h_min, t_end, hist_cap, mcnt_p, mnode, mtime, snode,
                       stime, NUM_WARPS, GS)


@gluon.jit
def _concat_run(n_groups, h_counts, h_node, h_time, R, mcnt_p, mnode, mtime, NUM_WARPS: gl.constexpr,
                GS: gl.constexpr):
    """A uniform run's G regions into its merged list in program order (each region in lane order: the run in
    node order, every spike at one time), by one program: the regions' starts (a scan over their counts), every
    spike copied to its region's start + its place. The regions are other programs' stores: read past L1 (.cg).
    Its count last."""
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    L: gl.constexpr = 32 * NUM_WARPS
    SM: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    gs = gl.arange(0, GS, layout=LV)
    gv = gs < n_groups
    cnt = gl.where(gv, gl.minimum(gl.load(h_counts + gs, mask=gv, other=0, cache_modifier=".cg"), R), 0)
    n = gl.sum(cnt, axis=0)
    s_st = gl.allocate_shared_memory(gl.int32, [GS], SM)
    s_st.store(gl.cumsum(cnt, axis=0) - cnt)
    gl.barrier()
    lane = gl.arange(0, L, layout=LV)
    for t0 in range(0, n, L):
        t = t0 + lane
        m = t < n
        g = _search(s_st, t, 0, n_groups, GS)
        at = g * R + t - s_st.gather(g, 0)
        gl.store(mnode + t, gl.load(h_node + at, mask=m, other=0, cache_modifier=".cg"), mask=m)
        gl.store(mtime + t, gl.load(h_time + at, mask=m, other=0.0, cache_modifier=".cg"), mask=m)
    gl.store(mcnt_p, n)


@gluon.jit
def _merge_run(n_groups, h_counts, h_node, h_time, h_min, t_end, R, mcnt_p, mnode, mtime, snode, stime,
               NUM_WARPS: gl.constexpr, GS: gl.constexpr):
    """A run's G regions (each in its program's emission order) merged into its merged list in (e, node) order,
    by one program: the regions'
    starts (a scan over their counts); the spikes counted into MB time bins over [earliest e, window end) in LDS,
    the bins' starts by a scan; every spike into its bin's range of the scratch (any order within it: an LDS
    atomic on its bin's start, which moves on -- a bin's start afterwards its end less its count); then each its
    bin's start + its rank among the bin's spikes by (e, node) -- a few each -- in the merged list. The regions
    are other programs' stores: read past L1 (.cg). Its count last."""
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    L: gl.constexpr = 32 * NUM_WARPS
    SM: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    gs = gl.arange(0, GS, layout=LV)
    gv = gs < n_groups
    cnt = gl.where(gv, gl.minimum(gl.load(h_counts + gs, mask=gv, other=0, cache_modifier=".cg"), R), 0)
    n = gl.sum(cnt, axis=0)
    s_st = gl.allocate_shared_memory(gl.int32, [GS], SM)
    s_st.store(gl.cumsum(cnt, axis=0) - cnt)
    lo = gl.load(h_min, cache_modifier=".cg")
    inv = MB / gl.maximum(t_end - lo, 1e-6)
    bc = gl.arange(0, MB, layout=LV)
    s_cnt = gl.allocate_shared_memory(gl.int32, [MB], SM)
    s_bst = gl.allocate_shared_memory(gl.int32, [MB], SM)
    s_cnt.store(gl.zeros_like(bc))
    gl.barrier()
    lane = gl.arange(0, L, layout=LV)
    # 1. the bins' counts
    for t0 in range(0, n, L):
        t = t0 + lane
        m = t < n
        g = _search(s_st, t, 0, n_groups, GS)
        at = g * R + t - s_st.gather(g, 0)
        e = gl.load(h_time + at, mask=m, other=0.0, cache_modifier=".cg")
        s_cnt.atomic_scatter_add(m.to(gl.int32), _mbin(e, lo, inv), 0)
    gl.barrier()
    hv = s_cnt.load(LV)
    s_bst.store(gl.cumsum(hv, axis=0) - hv)
    most = gl.max(hv, axis=0)
    gl.barrier()
    # 2. every spike into its bin's range of the scratch
    for t0 in range(0, n, L):
        t = t0 + lane
        m = t < n
        g = _search(s_st, t, 0, n_groups, GS)
        at = g * R + t - s_st.gather(g, 0)
        e = gl.load(h_time + at, mask=m, other=0.0, cache_modifier=".cg")
        sp = gl.load(h_node + at, mask=m, other=0, cache_modifier=".cg")
        b = _mbin(e, lo, inv)
        q = s_bst.atomic_scatter_add(m.to(gl.int32), b, 0)  # (its place: the bin's start, moved on)
        gl.store(snode + q, sp, mask=m)
        gl.store(stime + q, e, mask=m)
    gl.barrier()  # (the scratch's stores, this program's, before its reads)
    # 3. each its rank within its bin, into the merged list
    for p0 in range(0, n, L):
        q = p0 + lane
        m = q < n
        sp = gl.load(snode + q, mask=m, other=0)
        e = gl.load(stime + q, mask=m, other=0.0)
        b = _mbin(e, lo, inv)
        nb = s_cnt.gather(b, 0)
        bs = s_bst.gather(b, 0) - nb  # (the bin's start: its end -- step 2 moved it there -- less its count)
        rank = gl.zeros_like(q)
        for j in range(0, most):
            v = m & (j < nb)
            e2 = gl.load(stime + bs + j, mask=v, other=0.0)
            s2 = gl.load(snode + bs + j, mask=v, other=0)
            before = (e2 < e) | ((e2 == e) & ((s2 < sp) | ((s2 == sp) & (bs + j < q))))
            rank += (v & before).to(gl.int32)
        gl.store(mnode + bs + rank, sp, mask=m)
        gl.store(mtime + bs + rank, e, mask=m)
    gl.store(mcnt_p, n)


@gluon.jit
def _emit_close(pid, n_groups, history, hist_cap, run_id, round_id, t_end, trace, n_ev, K: gl.constexpr,
                TRACE: gl.constexpr, TRACE_CAP: gl.constexpr):
    """The run's end: program 0 writes its header (window end, then the tag
    -- one store, never a new run id with an old round) and clears the next
    run's slot's header (its regions' counts: each program at its own run's
    start, _region_reset). Returns n_ev (tracing)."""
    if TRACE:
        n_ev = mark(trace, n_ev, 8, 0, TRACE_CAP)
    # GAP (D-11): edge backward out of scope -- needs this run's spikes at every incoming link of each firing
    #   target (a reverse topology), D-11
    G_h = n_groups
    (n_tag, n_count, _nw, n_min, _ncs, _nn, _nt, _no) = history_ptrs(history, (run_id + 1) % K, K, G_h, hist_cap)
    if pid == 0:
        (h_tag, _hc, h_wend, _hm, _hcs, _hn, _ht, _ho) = history_ptrs(history, run_id % K, K, G_h, hist_cap)
        gl.store(h_wend, t_end)
        gl.store(h_tag, history_tag(run_id, round_id))  # one store: never a new run id with an old round
        gl.store(n_tag, history_tag(0, round_id))  # the next run's slot, cleared ahead (see history.py): a
        gl.store(n_count, 0)  # consumer that still needed it sees a gap in run ids and raises its overrun flag
        gl.store(n_min, float("inf"))
        # (its programs-done count and merged count: _merge_if_last)
        n_done, n_mcnt, _mn, _mt, _sn, _st = history_merged(history, (run_id + 1) % K, K, G_h, hist_cap)
        gl.store(n_done, 0)
        gl.store(n_mcnt, 0)
    if TRACE:
        n_ev = mark(trace, n_ev, 9, 0, TRACE_CAP)
        trace_end(trace, n_ev)
    return n_ev

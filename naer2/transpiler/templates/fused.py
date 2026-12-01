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
     ring's arenas" below). The slotted ring takes uniform sources
     only: all fresh runs of one emission time as one stream of spike
     blocks (each spike's run and its connection's pointers from read-only
     LDS tables), a block of spikes x a block of their segments at a time,
     the link loop four links per step. Queues (every incoming connection
     one delay value: _pull_queues) take any sources, a record per segment.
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

from naer2.history import EmissionHistory, history_ptrs, history_tag
from naer2.ring import CNT_BITS as _CNT_BITS, MAX_BLOCKS as _MAX_BLOCKS
from naer2.ring import FLAG_STOPPED as _FLAG_STOPPED, H_KEEP as _H_KEEP, _ring, _ring_at
from naer2.topology import SimulationTopology, directory_ptrs, topology_ptrs
from naer2.trace import mark, pin, pin_s, trace_end

FUSED_TRACE_TAGS = ("start", "state", "pulled", "slot", "headers", "streamed", "walked", "delivered", "sent", "end",
                    "runs", "spikes", "found", "appended",  # TRACE >= 2: inside the pull
                    "a:segments", "a:mean", "a:claimed", "a:targets", "a:stored",
                    # TRACE >= 3: inside the append, per tile
                    "f:bar", "f:fixed", "f:stored", "d:bar", "d:freed")  # (TRACE >= 3: temporary dissection)
# the pull: fresh runs batched by emission time (~30% over one by one: the former tools/fused_sweep.py, PD14,
# G=256, 780M); the group directory always on (as fast again over binary search)
# delivery walk: links staged in LDS per stream block, links per broadcast LDS read (tools/walk_sweep.py on
# the split kernels, PD14, G=256, 780M: larger U costs more in registers than it saves; an explicit
# occupancy target (waves_per_eu) gains <= 3% and spills beyond 12 waves)
WALK = dict(stream=256, unroll=8)
SPK = gl.constexpr(32)   # spikes per pull block (uniform sources)
MSEG = gl.constexpr(4)   # the pull's spike layout (LP2: MSEG // 4 per thread); the append packs its own tiles
H_KEEP = gl.constexpr(_H_KEEP)  # the ring header's word: the blocks a delivered slot keeps (naer2/ring.py)
MAX_BLOCKS = gl.constexpr(_MAX_BLOCKS)  # blocks one run can hold (the claim counter's field)
CNT_BITS = gl.constexpr(_CNT_BITS)  # the claim counter: count | blocks held << CNT_BITS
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
#   VARIANT (GAP, D-6): the connection id in every record's source word then selects the variant by compile-time
#   comparisons
# GAP (D-7): attr_addr points at each connection's per-link attribute BLOCK -- every edge
#   tensor attr its receive (edge.x) or forward (self.x) references, contiguous per link (link l's attrs at
#   block + l * n_attrs; SimulationTopology's [n_attrs, n_links] becomes [n_links, n_attrs]), D-7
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
        # per connection its source history's programs (G: a run's spikes in G regions of R, history.py; 0: one
        # flat list, a uniform producer's)
        plan[_PLAN_G * n:(_PLAN_G + 1) * n] = torch.tensor([h.G if h.regions else 0 for h in histories],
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
def _links_of(s, tv, g, dir_offs, dir_ent, dir_words, W):
    """_segments_of's links alone, [lb, le) (lb == le: none) -- the entries' upper words, 32-bit loads (a
    queue's pull: one segment a pair, no segment index needed)."""
    pair, has = _pair_of(s, tv, g, dir_offs, dir_words, W)
    e32 = dir_ent.to(gl.pointer_type(gl.int32))
    lb = gl.load(e32 + 2 * pair + 1, mask=has, other=0)
    return lb, gl.load(e32 + 2 * pair + 3, mask=has, other=0)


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
def _target_ptr(p, GROUP_SIZE: gl.constexpr):
    """A topology's link targets: uint8 up to a group size of 256, else uint16 (held as int16, read & 0xFFFF)
    -- SimulationTopology.target_bits."""
    if GROUP_SIZE <= 256:
        return p.to(gl.pointer_type(gl.uint8))
    else:
        return p.to(gl.pointer_type(gl.int16))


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
# (_blk_rec) -- _run_rec, both at once. A run outgrows
# its blocks only in the pull: there, _append_links writes past them into the group's overflow log and
# _arena_fixup gives it blocks after the pull's last barrier; delivery frees them (_free_blocks).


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
def _arena_fixup(s_cnt, cnt0, rec0, table, stack, log_rec, log_tag, ovf_cap, top0, g, sl, LV: gl.constexpr,
                N_SLOTS: gl.constexpr, run_cap, BLOCK: gl.constexpr, nb,
                NUM_WARPS: gl.constexpr):
    """After the pull's last barrier, only if some slot grew past its blocks (from the counts in LDS: the same
    answer in every warp). First the check: everything fits -- the group's log within ovf_cap, the blocks
    the slots lack within the free stack, every run within run_cap. If not, nothing is changed (the pull
    wrote only past the committed counts and into the logs: scratch) and the run stops (fits False: the
    host resizes and runs it again). If it fits, every such slot takes what it needs -- + as much again as
    it grew this run where the stack has room for all of that (in a burst, the next run then mostly fits)
    -- and the log's records move into the new blocks. Returns (fits, the new top, the blocks the group
    holds -- would hold, if it didn't fit --, the records the group put into its log): the run's status, the
    runtime sizes the arenas and logs from it."""
    MASK: gl.constexpr = (1 << CNT_BITS) - 1
    packed = s_cnt.load(LV)
    cnt = packed & MASK
    held = packed >> CNT_BITS
    live = sl < N_SLOTS
    need = (cnt + BLOCK - 1) // BLOCK
    new_top = top0
    most = gl.to_tensor(0)
    lack = gl.where(live & (need > held), need - held, 0)
    # (past what a run can hold at all: never fits; past the arena alone, lack > the free stack already)
    lack = gl.where(live & (cnt > MAX_BLOCKS * BLOCK), 1 << 24, lack)
    total = gl.sum(lack, axis=0)  # (the one reduction a run without growth pays)
    fits = gl.to_tensor(1) > 0
    if total > 0:
        # records in the group's log: every slot's past its blocks (_link_record)
        most = gl.sum(gl.where(live, gl.maximum(cnt - held * BLOCK, 0), 0), axis=0)
        fits = fits & (most <= ovf_cap) & (total <= top0)
        if fits:
            grown = (gl.maximum(cnt - cnt0, 0) + BLOCK - 1) // BLOCK
            want = gl.where(lack > 0, gl.minimum(need + grown, MAX_BLOCKS) - held, 0)
            want = gl.minimum(want, nb - held)
            if gl.sum(want, axis=0) > top0:  # no room for the headroom: just what they lack
                want = lack
            before = gl.cumsum(want, axis=0) - want
            cell = g * N_SLOTS + sl
            for i in range(0, gl.max(want, axis=0)):
                bid = gl.load(stack + g * nb + gl.maximum(top0 - 1 - before - i, 0), mask=i < want, other=-1)
                gl.store(table + cell * nb + held + i, bid, mask=live & (i < want))
            s_cnt.store((packed & MASK) | ((held + want) << CNT_BITS))
            gl.barrier()
            # the group's log into the slots' new blocks, in one pass over the lanes: entry f's tag says whose
            # it is -- its slot, its position in the slot's run (_link_record)
            pq = gl.arange(0, 32 * NUM_WARPS, layout=LV)
            for f0 in range(0, most, 32 * NUM_WARPS):
                fl = f0 + pq
                m = fl < most
                tag = gl.load(log_tag + g * ovf_cap + fl, mask=m, other=0)
                p = tag & MASK
                cs = g * N_SLOTS + (tag >> CNT_BITS)
                blk = gl.load(table + cs * nb + gl.minimum(p // BLOCK, nb - 1), mask=m, other=0)
                dst = 4 * ((g * nb + blk) * BLOCK + p % BLOCK)
                src = 4 * (log_rec + g * ovf_cap + fl)
                for fw in gl.static_range(4):
                    gl.store(rec0 + dst + fw, gl.load(rec0 + src + fw, mask=m), mask=m)
            gl.barrier()
            new_top = top0 - gl.sum(want, axis=0)
    used = gl.where(fits, nb - new_top, nb - top0 + total)
    return fits, new_top, used, most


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
def _link_record(rec0, word, blk, j, w, n_l, lo_l, base, lim, l_at, l_end, tag_hi, cell, e2, srcw2, log_rec, log_tag,
                 T: gl.constexpr, NUM_WARPS: gl.constexpr, GROUP_SIZE: gl.constexpr, N_SLOTS: gl.constexpr,
                 BLOCK: gl.constexpr, nb):
    """Every tile segment's j-th link as its ring record; word: the 32-bit word holding its target; blk: its
    record's block id (_table_blk). A position past the blocks its cell holds (lim) goes into its group's
    overflow log instead -- entry l_at + position (the lane's claim there, _append_links; past l_end the log
    is full; log_rec: the index of the logs' records) -- with a tag, tag_hi | position (its slot, for
    _arena_fixup to move it) -- either way one store of the record, its address arithmetic, nothing loaded."""
    wj = w & (j < n_l)
    l = lo_l + j
    tgt = _target_in(word, l, GROUP_SIZE)
    pos = base + j
    rec, ok = _blk_rec(cell, pos, blk, N_SLOTS, BLOCK, nb)
    direct = pos < lim
    entry = l_at + pos
    in_log = (~direct) & (pos < l_end)  # (the log full: not written, _arena_fixup stops the run)
    rec = gl.where(direct, rec, log_rec + entry)
    ok = gl.where(direct, ok, in_log)
    gl.store(log_tag + entry, tag_hi | pos, mask=wj & ~direct & in_log)
    at = 4 * rec
    _store_records(rec0, gl.reshape(at, [T]), gl.reshape(e2, [T]), gl.reshape(srcw2, [T]), gl.reshape(l, [T]),
                   gl.reshape(tgt, [T]), gl.reshape(wj & ok, [T]), NUM_WARPS)


@gluon.jit
def _tile_segments(f0, n_pairs, lane, t_first, t_a, t_b, t_lb, t_le, t_gb, t_off, SPK: gl.constexpr):
    """Tile f0's lanes: each its (spike, segment) pair -- its spike by binary search over the spikes' first
    pairs -- and the segment's delay bucket and link range (its pair's first link + its offset, to the next
    segment's or, its pair's last, the pair's end: _segments_of). Returns (fl, ok, sp, seg, gb, lo_l, n_l)."""
    fl = f0 + lane
    ok = fl < n_pairs
    sp = _search(t_first, fl, 0, SPK, SPK)
    seg = t_a.gather(sp, 0) + (fl - t_first.gather(sp, 0))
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
def _append_links(s, e, take, c, a, b, lb, le, seg_off, seg_gb, bucket_mean, link_tgt, s_cnt, log_cnt, g, k_lo,
                  slot_width,
                  rec_time, rec_src, rec_lo, rec_n, flags, trace, n_ev, table, log_rec, log_tag, ovf_cap,
                  N_SLOTS: gl.constexpr, run_cap, LP2: gl.constexpr, LM: gl.constexpr,
                  SPK: gl.constexpr, MSEG: gl.constexpr,
                  TRACE: gl.constexpr, TRACE_CAP: gl.constexpr, NUM_WARPS: gl.constexpr, GROUP_SIZE: gl.constexpr,
                  BLOCK: gl.constexpr, nb):
    """A block of spikes (uniform sources): every segment [a, b) of the
    ones taken (take) claims a range of its slot's run in group
    g's ring -- the per-slot link counts live in LDS (s_cnt), the program
    being the run's only writer -- and writes one record per link there, in
    link order: (e, source word, link index, target); its links past the
    blocks their cell holds claim a range of the group's overflow log (its
    count: log_cnt, the group's stats word during the pull). The block's segments packed into tiles of one
    lane each (32 x NUM_WARPS)."""
    # Packed tiles: the block's (spike, segment) pairs as one dense list, T = one lane each (no replicated
    # lanes) -- a tile's work follows the block's segments in all, not its spike with the most (a spike
    # reaches a group through a segment per delay bucket: up to ~20 in PD14, mostly 1-2 links each). A lane
    # finds its spike by binary search over the spikes' first pairs, and the spike's values in LDS tables.
    SMT: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    T: gl.constexpr = 32 * NUM_WARPS
    LT: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    m = gl.where(take, b - a, 0)
    srcw_s = (c << 24) | s
    zero = gl.zeros_like(s)  # per-spike pointers: vectors (batched) or the run's scalars, broadcast
    m1 = gl.convert_layout(m, LT)  # (a scan needs a blocked layout, not the tile's slice)
    first_m = gl.cumsum(m1, axis=0) - m1
    n_pairs = gl.sum(m1, axis=0)
    t_first = _table(first_m, SMT)
    t_a = _table(a + zero, SMT)
    t_e = _table(e + zero.to(gl.float32), SMT)
    t_srcw = _table(srcw_s, SMT)
    t_gb = _table(seg_gb + zero.to(gl.int64), SMT)
    t_b = _table(b + zero, SMT)
    t_lb = _table(lb + zero, SMT)
    t_le = _table(le + zero, SMT)
    t_off = _table(seg_off + zero.to(gl.int64), SMT)
    t_mean = _table((bucket_mean + zero).to(gl.int64), SMT)
    t_lt = _table((link_tgt + zero).to(gl.int64), SMT)
    gl.barrier()
    lane = gl.arange(0, T, layout=LT)
    for f0 in range(0, n_pairs, T):
        # (the next tile's segments loaded here, before this tile's claim and stores -- a pipeline over the
        # tiles -- was no faster on the 4090, with registers to spare or not: limitations.md)
        fl, ok, sp, seg, gb, lo_l, n_l = _tile_segments(f0, n_pairs, lane, t_first, t_a, t_b, t_lb, t_le, t_gb,
                                                         t_off, SPK)
        e1 = t_e.gather(sp, 0)
        srcw2 = t_srcw.gather(sp, 0)
        if TRACE >= 3:
            gb = pin(gb)
            n_l = pin(n_l)
            n_ev = mark(trace, n_ev, 14, gl.sum(ok.to(gl.int32), axis=0), TRACE_CAP)
        mean = gl.load(t_mean.gather(sp, 0).to(gl.pointer_type(gl.float32)) + gb, mask=ok, other=0.0)
        if TRACE >= 3:
            mean = pin(mean)
            n_ev = mark(trace, n_ev, 15, 0, TRACE_CAP)
        k = gl.maximum(gl.floor((e1 + mean) / slot_width).to(gl.int32), k_lo)
        far = ok & (k - k_lo >= N_SLOTS)
        # the flags per lane (masked: normally no lane), not through reductions across warps
        gl.atomic_max(flags + 1 + gl.zeros_like(k), 1, mask=far)
        w = ok & ~far
        n_iter = gl.max(gl.where(w, n_l, 0), axis=0)  # before the full check: a bound
        slot = k % N_SLOTS
        n_rec = gl.where(w, n_l, 0)  # (a record per link)
        old = s_cnt.atomic_scatter_add(n_rec, slot, 0)  # the range's start | blocks held
        old = gl.convert_layout(old, LT)
        # the claim's start and its cell's blocks come back together: a lane knows alone which of its
        # positions its cell holds (written directly) and which it doesn't (into the cell's overflow log)
        # -- no lane waits on another, no barrier
        base = old & ((1 << CNT_BITS) - 1)
        lim = (old >> CNT_BITS) * BLOCK
        # the claim's positions past the cell's blocks: a range of the group's log, claimed from its count --
        # masked to the lanes that have any (a quiet tile: none, nothing issued); loff: a position's entry is
        # loff + position
        start = gl.maximum(base, lim)
        n_ovf = gl.maximum(base + n_rec - start, 0)
        loff = gl.atomic_add(log_cnt + gl.zeros_like(n_ovf), n_ovf, mask=n_ovf > 0) - start
        l_at, l_end = g * ovf_cap + loff, ovf_cap - loff  # (per lane: entry l_at + position, below l_end)
        if TRACE >= 3:
            base = pin(base)
            n_ev = mark(trace, n_ev, 16, 0, TRACE_CAP)
        w = w & ~(base + n_rec > run_cap)  # past the capacity: not written (the pull's end stops the run)
        cell = g * N_SLOTS + slot
        tag_hi = slot << CNT_BITS  # (a log entry's tag: its slot, its position)
        # link by link over the tile: iteration j writes every segment's j-th link (work ~ the tile's longest
        # segment: in PD14 a few links); four links per iteration (_link_loads: their loads in flight together)
        e2 = e1
        lt32 = t_lt.gather(sp, 0).to(gl.pointer_type(gl.int32))  # the targets' words (4-byte aligned)
        rec0 = rec_src - 1
        for j in range(0, n_iter, 4):
            x0 = gl.load(lt32 + gl.where(w & (j < n_l), _target_word(lo_l + j, GROUP_SIZE), 0))
            x1 = gl.load(lt32 + gl.where(w & (j + 1 < n_l), _target_word(lo_l + j + 1, GROUP_SIZE), 0))
            x2 = gl.load(lt32 + gl.where(w & (j + 2 < n_l), _target_word(lo_l + j + 2, GROUP_SIZE), 0))
            x3 = gl.load(lt32 + gl.where(w & (j + 3 < n_l), _target_word(lo_l + j + 3, GROUP_SIZE), 0))
            # the records' block ids, in flight with the targets: one round trip per four links
            k0 = _table_blk(table, cell, base + j, N_SLOTS, BLOCK, nb)
            k1 = _table_blk(table, cell, base + j + 1, N_SLOTS, BLOCK, nb)
            k2 = _table_blk(table, cell, base + j + 2, N_SLOTS, BLOCK, nb)
            k3 = _table_blk(table, cell, base + j + 3, N_SLOTS, BLOCK, nb)
            if TRACE >= 3:
                x3 = pin(x3)
                n_ev = mark(trace, n_ev, 17, 0, TRACE_CAP)
            _link_record(rec0, x0, k0, j, w, n_l, lo_l, base, lim, l_at, l_end, tag_hi, cell, e2, srcw2,
                         log_rec, log_tag, T, NUM_WARPS, GROUP_SIZE, N_SLOTS, BLOCK, nb)
            _link_record(rec0, x1, k1, j + 1, w, n_l, lo_l, base, lim, l_at, l_end, tag_hi, cell, e2, srcw2,
                         log_rec, log_tag, T, NUM_WARPS, GROUP_SIZE, N_SLOTS, BLOCK, nb)
            _link_record(rec0, x2, k2, j + 2, w, n_l, lo_l, base, lim, l_at, l_end, tag_hi, cell, e2, srcw2,
                         log_rec, log_tag, T, NUM_WARPS, GROUP_SIZE, N_SLOTS, BLOCK, nb)
            _link_record(rec0, x3, k3, j + 3, w, n_l, lo_l, base, lim, l_at, l_end, tag_hi, cell, e2, srcw2,
                         log_rec, log_tag, T, NUM_WARPS, GROUP_SIZE, N_SLOTS, BLOCK, nb)
            if TRACE >= 3:
                n_ev = mark(trace, n_ev, 18, 0, TRACE_CAP)
    return n_ev


# ------------------------------------------------- stopping and rerunning a run


# one run's entry in a schedule (naer2/schedule.py: RUN_WORDS int32 words), what a launch would otherwise pass
# as arguments: run id, round id, the slots it delivers (k_lo .. k_hi), its window (t_start, t_end), gated,
# its status slot (-1: the run id mod n_status)
RUN_WORDS = gl.constexpr(8)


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
    """This run's status slot (4 n_groups words, _run_status): the entry's word 7 -- a captured window's runs
    each their own, in device memory (naer2/graph.py) -- or, -1, slot run_id mod n_status (a direct run's or
    a planned window's: the runtime's pinned host slots, written straight from the kernel)."""
    slot = gl.load(sched + RUN_WORDS * sched_i + 7)
    slot = gl.where(slot >= 0, slot, run_id % n_status)
    return status + slot * (4 * n_groups)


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
    slot still holding records after the population's last run (any group's: Population._pending_arrival's). Nothing
    due before its window's end: skip. Else the run starts at the due time, if later than its planned start --
    a launch is planned at the earliest time an arrival could be due (sources with precise spike times: a little
    later), and covers its window: the run exactly the stepped one (its start, its bare spikes, its first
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
    (rec_time, _ms, _ml, _mn, run_count, head_p, _fl, table, _sk, _tp, _nbk, _lo, _lr, _oc, _mc, nb,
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
    and arrivals a ring's length past that end aren't far. (A stepped run: the host's, Ring.first_pending.)"""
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
    slot (PopulationRuntime: no copy, no event) -- the blocks it holds and the most it logged (the pull's
    group stats), its ring's lost bit (1: links lost), and its done word: 2 run_id if it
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
#   edge.x -> the link's staged value of x (here w); time: the delivery time above; the code chosen by the link's
#   receive variant, a scalar (warp-uniform) branch on its connection id (D-6)
# send runs there too, after every delivery, rooted at `hit` (D-2) -- and once more after update; only for
#   connections whose receive writes a node attr send reads (fused_template's per-delivery send: PD14_neuron has
#   none). Its n2.spike() (and receive's) fires any number of times per neuron and run (D-3): straight into the
#   run's history (_emit_delivered; ectx: its slot, nodes: the lanes' neurons)
# GAP (D-10): source.x is unsupported for now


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
                    head, t_cut):
    """The next STREAM - 32 segment records of a population's queues (one a connection: cells cell0 + c) in arrival
    order, each from its head + cursor, only what arrives before t_cut -- an exact merge a block at a time: each
    queue's next STREAM records the candidates (the merged next STREAM are among them), a candidate's rank its place
    in its queue + a binary search into each other queue's (their arrivals in LDS, s_arr: sorted, padded with inf;
    ties: the lower queue first); the records placed whole at their rank -- m_t (arrival), m_src, m_lo (first
    link), m_n (links); their last 32 entries the untaken's dump (a warp's lanes apart, never read: shared memory
    is power-of-2 sized, and a dump past STREAM doubled it). Returns (the records taken, each queue's taken count in
    cv's layout). (A queue never holds a missing block: a shrink below its blocks in use drops them from its table,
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
    return gl.sum(taken, axis=0), taken


@gluon.jit
def _unpack(f, m, base, n_take, s_off, m_t, m_lo, m_n, m_src, s_ltp, s_atp, STREAM: gl.constexpr,
            GROUP_SIZE: gl.constexpr, STAGE_W: gl.constexpr, TGT: gl.constexpr):
    """Link f of a batch (its records' links side by side, from base): its target, weight, time word and source
    word -- its record by a search over the records' first links (s_off), its link the record's first + its
    place, its target from the connection's topology; TGT: every record one link carrying its target (m_n), the
    record link f itself."""
    fa = base + f
    if TGT:
        r = fa
        link = m_lo.gather(r, 0)
        conn = m_src.gather(r, 0) >> 24
        t = m_n.gather(r, 0)
    else:
        r = _search(s_off, fa, 0, n_take, STREAM)
        link = m_lo.gather(r, 0) + (fa - s_off.gather(r, 0))
        conn = m_src.gather(r, 0) >> 24
        lt = s_ltp.gather(conn, 0).to(gl.pointer_type(gl.int32))
        t = _target_in(gl.load(lt + _target_word(link, GROUP_SIZE), mask=m, other=0), link, GROUP_SIZE)
    if STAGE_W:
        w = gl.load(s_atp.gather(conn, 0).to(gl.pointer_type(gl.float32)) + link, mask=m, other=0.0)
    else:
        w = gl.zeros_like(f).to(gl.float32)
    return t, w, m_t.gather(r, 0), m_src.gather(r, 0)


@gluon.jit
def _walk_batch(n_take, m_t, m_src, m_lo, m_n, s_off, ib_w, ib_a, ib_t, b_cnt, b_start, b_run, b_tmp, s_atp, s_ltp,
                state, lane, mask, pid, ectx, RECEIVE: gl.constexpr, RECV1: gl.constexpr, SEND1: gl.constexpr,
                GROUP_SIZE: gl.constexpr, STREAM: gl.constexpr, NUM_WARPS: gl.constexpr, STAGE_W: gl.constexpr,
                OW: gl.constexpr, TGT: gl.constexpr, T_A: gl.constexpr, tk, LOG: gl.constexpr, ib_s, log_ptr, log_e,
                log_cap, k_log, QL: gl.constexpr, U: gl.constexpr, SPT: gl.constexpr):
    """A block's n_take records delivered (SPIKES.md: one delivery) -- in delivery order, m_t their time words
    (a record's time: T_A m_t + tk), a BATCH at a time: as many records as QL - 32 links hold (the inboxes' last
    32 entries the unused lanes' dump, a warp's lanes apart). Their links unpacked (_unpack), then partitioned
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
    - else (e.g. inboxes): a count per owner (LDS atomics), the lists' starts by a scan, then each chunk's rank
      by comparing its owners pairwise, the earlier chunks' counts carried in LDS; entry k of owner o at its
      list's start + k.
    OW = 1: a neuron's inbox -- its inputs at one time received one by one, then its per-delivery send once
    (RECV1, SEND1); OW > 1: an owner's list of its neurons' links, each entry its target (ib_t), received and
    sent per entry (RECEIVE). state: the program's neuron layout (lane)."""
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
    rq = gl.arange(0, STREAM, layout=LV)
    if not TGT:  # (records of any links: each record's first link in the block, s_off)
        nv = gl.where(rq < n_take, m_n.gather(rq, 0), 0)
        offv = gl.cumsum(nv, axis=0) - nv
        s_off.store(offv)
    gv = gl.arange(0, GROUP_SIZE, layout=LV)
    fl = gl.arange(0, L, layout=LV)
    gl.barrier()
    r0 = gl.to_tensor(0)
    while r0 < n_take:
        if TGT:  # (one link a record: a batch's links its records)
            base = r0
            r1 = gl.minimum(n_take, r0 + CAP)
            n_links = r1 - r0
        else:
            base = _pick(rq == r0, offv)
            fits = (rq >= r0) & (rq < n_take) & (offv + nv - base <= CAP)
            r1 = gl.maximum(gl.max(gl.where(fits, rq + 1, 0), axis=0), r0 + 1)
            n_links = gl.minimum(gl.sum(gl.where((rq >= r0) & (rq < r1), nv, 0), axis=0), CAP)
        if FEW:
            # 1-2. one pass: each link's rank by a one-hot over the owners, its place k NO + o (a record without its
            # block, lost: target -1, skipped)
            LH: gl.constexpr = gl.BlockedLayout([1, NO], [32, 1], [NUM_WARPS, 1], [1, 0])
            oc = gl.arange(0, NO, layout=gl.SliceLayout(0, LH))
            carry = gl.zeros([NO], gl.int32, layout=gl.SliceLayout(0, LH))
            for f0 in range(0, n_links, L):
                f = f0 + fl
                t, w, a, sw = _unpack(f, f < n_links, base, n_take, s_off, m_t, m_lo, m_n, m_src, s_ltp, s_atp,
                                      STREAM, GROUP_SIZE, STAGE_W, TGT)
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
                ib_w.scatter(w, dst, 0)
                if TIMES:
                    ib_a.scatter(a, dst, 0)
                if OW > 1:  # (an owner's list: each entry its target)
                    ib_t.scatter(t, dst, 0)
                if LOG:  # (each entry's source, for the delivery log)
                    ib_s.scatter(sw, dst, 0)
            b_cnt.scatter(carry, oc, 0)
            depth = gl.max(carry, axis=0)
            gl.barrier()
        else:
            b_cnt.store(gl.zeros_like(gv))
            b_run.store(gl.zeros_like(gv))
            gl.barrier()
            # 1. each owner's links in the batch (a record without its block, lost: target -1, skipped)
            for f0 in range(0, n_links, L):
                f = f0 + fl
                t, _w, _a, _s = _unpack(f, f < n_links, base, n_take, s_off, m_t, m_lo, m_n, m_src, s_ltp, s_atp,
                                        STREAM, GROUP_SIZE, False, TGT)
                m = (f < n_links) & (t >= 0)
                b_cnt.atomic_scatter_add(m.to(gl.int32), gl.where(m, t // OW, 0), 0)
            gl.barrier()
            cnt = b_cnt.load(LV)
            b_start.store(gl.cumsum(cnt, axis=0) - cnt)
            depth = gl.max(cnt, axis=0)
            gl.barrier()
            # 2. every link to its place in its owner's list, chunk by chunk in link order
            _place(n_links, base, n_take, s_off, m_t, m_lo, m_n, m_src, s_ltp, s_atp, ib_w, ib_a, ib_t, ib_s,
                   b_start, b_run, b_tmp, STREAM, GROUP_SIZE, NUM_WARPS, STAGE_W, OW, TGT, LOG, QL, TIMES)
        # 3. the steps (entry k of owner o: FEW, at k NO + o; else at its list's start + k)
        own = lane // OW
        cnt_l = b_cnt.gather(own, 0)
        if FEW:
            st_l = own
            SK: gl.constexpr = NO
        else:
            st_l = b_start.gather(own, 0)
            SK: gl.constexpr = 1
        nodes = pid * GROUP_SIZE + lane
        pk = gl.zeros_like(lane)
        if VEC:  # (U entries of each thread's owner at once, each picked in registers; steps none below)
            state = _steps_vec(depth, ib_t, ib_w, ib_a, ib_s, b_cnt, state, lane, mask, nodes, ectx, RECEIVE,
                               T_A, tk, TIMES, LOG, log_ptr, log_e, log_cap, k_log, GROUP_SIZE, NUM_WARPS, OW, NO,
                               U, SPT, QL, LN)
            depth = 0
        for k in range(0, depth):
            if OW == 1:
                # (each neuron's next inbox entry; a step: its inputs at the next time, received one by one -- dt 0
                # between them -- then its per-delivery send once, SEND1)
                first = (pk < cnt_l) & mask
                if TIMES:
                    tm = ib_a.gather(gl.where(first, st_l + pk * SK, 0), 0) * T_A + tk
                else:  # (every entry at tk)
                    tm = gl.zeros_like(lane).to(gl.float32) + tk
                hit = first
                while gl.max(hit.to(gl.int32), axis=0) > 0:
                    idx = gl.where(hit, st_l + pk * SK, 0)
                    state = RECV1(state, hit, tm, ib_w.gather(idx, 0), 0, ectx, nodes)
                    if LOG:
                        _log_links(hit, idx, ib_a, ib_s, nodes, log_ptr, log_e, log_cap, k_log)
                    pk = pk + hit.to(gl.int32)
                    more = hit & (pk < cnt_l)
                    if TIMES:
                        hit = more & (ib_a.gather(gl.where(more, st_l + pk * SK, 0), 0) * T_A + tk == tm)
                    else:
                        hit = more
                if SEND1 is not None:
                    state = SEND1(state, first, tm, gl.zeros_like(tm), 0, ectx, nodes)
            else:
                # (each owner's next entry, read by its neurons: received by its target)
                on = (k < cnt_l) & mask
                idx = gl.where(on, st_l + k * SK, 0)
                hit = on & (ib_t.gather(idx, 0) == lane)
                if TIMES:
                    tm = ib_a.gather(idx, 0) * T_A + tk
                else:  # (every entry at tk)
                    tm = gl.zeros_like(lane).to(gl.float32) + tk
                state = RECEIVE(state, hit, tm, ib_w.gather(idx, 0), 0, ectx, nodes)
                if LOG:
                    _log_links(hit, idx, ib_a, ib_s, nodes, log_ptr, log_e, log_cap, k_log)
        gl.barrier()
        r0 = r1
    return state


@gluon.jit
def _steps_vec(depth, ib_t, ib_w, ib_a, ib_s, b_cnt, state, lane, mask, nodes, ectx, RECEIVE: gl.constexpr,
               T_A: gl.constexpr, tk, TIMES: gl.constexpr, LOG: gl.constexpr, log_ptr, log_e, log_cap, k_log,
               GROUP_SIZE: gl.constexpr, NUM_WARPS: gl.constexpr, OW: gl.constexpr, NO: gl.constexpr,
               U: gl.constexpr, SPT: gl.constexpr, QL: gl.constexpr, LN: gl.constexpr):
    """_walk_batch's steps where an owner spans a thread's neurons or more (VEC): its lists in blocks of U (entry
    k of owner o at (k // U) NO U + o U + k % U), U entries of a thread's owner read at once -- one LDS read a
    thread, the buffers viewed [QL // U, U] -- each picked in registers and spread over the thread's SPT neurons,
    received by its target."""
    L: gl.constexpr = 32 * NUM_WARPS
    LU: gl.constexpr = gl.BlockedLayout([1, U], [32, 1], [NUM_WARPS, 1], [1, 0])
    LS: gl.constexpr = gl.BlockedLayout([1, SPT], [32, 1], [NUM_WARPS, 1], [1, 0])
    SMU: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    tv = ib_t.reinterpret(gl.int32, [QL // U, U], SMU)
    wv = ib_w.reinterpret(gl.float32, [QL // U, U], SMU)
    av = ib_a.reinterpret(gl.float32, [QL // U, U], SMU)
    th = gl.arange(0, L, layout=gl.SliceLayout(1, LU))
    uc = gl.arange(0, U, layout=gl.SliceLayout(0, LU))
    own_t = (th * SPT) // OW  # (each thread's owner: its first neuron's)
    cnt_t = b_cnt.gather(own_t, 0)
    own = lane // OW
    for g in range(0, (depth + U - 1) // U):
        rows = gl.zeros([L, U], gl.int32, LU) + (g * NO + own_t)[:, None]
        tg = tv.gather(rows, 0)
        wg = wv.gather(rows, 0)
        if TIMES:
            ag = av.gather(rows, 0)
        for u in gl.static_range(U):
            sel = uc[None, :] == u
            t_u = gl.where(g * U + u < cnt_t, gl.sum(gl.where(sel, tg, 0), axis=1), -1)  # (past its count: none)
            hit = mask & (_per_neuron(t_u, L, SPT, GROUP_SIZE, LS, LN) == lane)
            w_n = _per_neuron(gl.sum(gl.where(sel, wg, 0.0), axis=1), L, SPT, GROUP_SIZE, LS, LN)
            if TIMES:
                tm = _per_neuron(gl.sum(gl.where(sel, ag, 0.0), axis=1), L, SPT, GROUP_SIZE, LS, LN) * T_A + tk
            else:  # (every entry at tk)
                tm = gl.zeros_like(lane).to(gl.float32) + tk
            state = RECEIVE(state, hit, tm, w_n, 0, ectx, nodes)
            if LOG:
                _log_links(hit, (g * NO + own) * U + u, ib_a, ib_s, nodes, log_ptr, log_e, log_cap, k_log)
    return state


@gluon.jit
def _per_neuron(x, L: gl.constexpr, SPT: gl.constexpr, GROUP_SIZE: gl.constexpr, LS: gl.constexpr,
                LN: gl.constexpr):
    """A value per thread ([L]) as every one of its SPT neurons' ([GROUP_SIZE], the program's neuron layout)."""
    x = gl.convert_layout(x, gl.SliceLayout(1, LS))
    x = gl.zeros([L, SPT], x.dtype, layout=LS) + x[:, None]
    return gl.convert_layout(gl.reshape(x, [GROUP_SIZE]), LN)


@gluon.jit
def _place(n_links, base, n_take, s_off, m_t, m_lo, m_n, m_src, s_ltp, s_atp, ib_w, ib_a, ib_t, ib_s, b_start, b_run,
           b_tmp, STREAM: gl.constexpr, GROUP_SIZE: gl.constexpr, NUM_WARPS: gl.constexpr, STAGE_W: gl.constexpr,
           OW: gl.constexpr, TGT: gl.constexpr, LOG: gl.constexpr, QL: gl.constexpr, TIMES: gl.constexpr):
    """_walk_batch's partition for many owners, its second pass: every link of the batch to its place in its
    owner's list (b_start: the lists' starts), chunk by chunk in link order -- a chunk's rank by comparing its
    links' owners pairwise, the earlier chunks' counts carried in LDS (b_run)."""
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    L: gl.constexpr = 32 * NUM_WARPS
    L2: gl.constexpr = gl.BlockedLayout([1, 32], [32, 1], [NUM_WARPS, 1], [1, 0])
    LIr: gl.constexpr = gl.SliceLayout(1, L2)
    LJr: gl.constexpr = gl.SliceLayout(0, L2)
    fl = gl.arange(0, L, layout=LV)
    ii = gl.arange(0, L, layout=LIr)
    for f0 in range(0, n_links, L):
        f = f0 + fl
        t, w, a, sw = _unpack(f, f < n_links, base, n_take, s_off, m_t, m_lo, m_n, m_src, s_ltp, s_atp,
                              STREAM, GROUP_SIZE, STAGE_W, TGT)
        m = (f < n_links) & (t >= 0)
        o = gl.where(m, t // OW, 0)
        b_tmp.store(gl.where(m, o, -1 - fl))  # (an unused lane: an owner of its own)
        gl.barrier()
        oi = b_tmp.gather(ii, 0)
        within = gl.zeros_like(ii)
        for j0 in gl.static_range(0, L, 32):
            jj = j0 + gl.arange(0, 32, layout=LJr)
            oj = b_tmp.gather(jj, 0)[None, :]
            within += gl.sum(((oj == oi[:, None]) & (jj[None, :] < ii[:, None])).to(gl.int32), axis=1)
        slot = b_start.gather(o, 0) + b_run.gather(o, 0) + gl.convert_layout(within, LV)
        dst = gl.where(m, slot, QL - 32 + fl % 32)
        ib_w.scatter(w, dst, 0)
        if TIMES:
            ib_a.scatter(a, dst, 0)
        if OW > 1:  # (an owner's list: each entry its target)
            ib_t.scatter(t, dst, 0)
        if LOG:  # (each entry's source, for the delivery log)
            ib_s.scatter(sw, dst, 0)
        gl.barrier()
        b_run.atomic_scatter_add(m.to(gl.int32), o, 0)
        gl.barrier()


@gluon.jit
def _log_links(hit, idx, ib_a, ib_s, nodes, log_ptr, log_e, log_cap, k_log):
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
    gl.store(log_e + at_log, ib_a.gather(idx, 0), mask=lw)


@gluon.jit
def _slot_records(rec0, cell, b0, nm, table, m_t, m_src, m_lo, m_n, STREAM: gl.constexpr, NUM_WARPS: gl.constexpr,
                  N_SLOTS: gl.constexpr, BLOCK: gl.constexpr, nb):
    """A slot's record source: records b0 .. b0 + STREAM of the slot's run (cell) into the batch's staging, in
    order -- each one link carrying its target (e, link, source word, target: _walk_batch's TGT), a record
    without its block (links lost) target -1. Each record ONE 128-bit load. Returns the records staged."""
    LR: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [NUM_WARPS, 1], [1, 0])
    LRQ: gl.constexpr = gl.SliceLayout(1, LR)
    q = b0 + gl.arange(0, STREAM, layout=LRQ)
    rec, ok = _run_rec(cell, q, table, N_SLOTS, BLOCK, nb)
    qv = (q < nm) & ok
    at = gl.multiple_of(4 * rec, 4)
    col = gl.arange(0, 4, layout=gl.SliceLayout(0, LR))
    words = gl.load(rec0 + at[:, None] + col[None, :], mask=qv[:, None] & (col[None, :] < 4), other=0)
    el, st = gl.split(gl.reshape(words, [STREAM, 2, 2]))  # (e, link index), (source word, target)
    e_i, l = gl.split(el)
    srcw, t = gl.split(st)
    m_t.store(gl.convert_layout(e_i, LRQ).to(gl.float32, bitcast=True))
    m_lo.store(gl.convert_layout(l, LRQ))
    m_src.store(gl.convert_layout(srcw, LRQ))
    m_n.store(gl.where(qv, gl.convert_layout(t, LRQ), -1))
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
def _spike_block(t0, n_tot, tab_first, tab_node, tab_time, LK: gl.constexpr, SPK: gl.constexpr,
                 MAX_CJ: gl.constexpr):
    """Spikes t0 .. t0 + SPK of an e-group's stream: each spike's (connection, slot) pair -- the last whose
    first spike is at or before it, a binary search over the LDS table (first[0] = 0; pairs without spikes
    here start where the next one does, so never the last one) -- and its node and time from the history.
    Returns (t, tv, cj_t, s, e)."""
    t = t0 + gl.arange(0, SPK, layout=LK)
    tv = t < n_tot
    cj_t = _search(tab_first, t, 0, MAX_CJ, MAX_CJ)
    i = (t - tab_first.gather(cj_t, 0)).to(gl.int64)
    s = gl.load((tab_node.gather(cj_t, 0) + 4 * i).to(gl.pointer_type(gl.int32)), mask=tv, other=0)
    e = gl.load((tab_time.gather(cj_t, 0) + 4 * i).to(gl.pointer_type(gl.float32)), mask=tv, other=0.0)
    return t, tv, cj_t, s, e


@gluon.jit
def _pull_headers(plan, n_conns, SK: gl.constexpr, KP: gl.constexpr, MAX_CONNS: gl.constexpr,
                  NUM_WARPS: gl.constexpr, TABLES: gl.constexpr):
    """What the pull reads first -- per connection its last-read run ids (both parities: the run's isn't known
    yet), per (connection, history slot) its history's address and cap and its run's header -- loaded first
    thing in a program, before its schedule entry is even back (none of it depends on the entry; the run's
    own values only filter it, _pull): the chain to the headers is plan -> history -> header, issued with the
    entry's and the gate's loads, not after them. TABLES (the slotted ring's pull): per pair its topology's and
    directory's addresses and counts and its link targets' address too (the plan's, static: _pull's
    per-pair LDS tables). Read-only: a gated-off run just drops it."""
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
    hG = gl.load(plan + PLAN_G * n_conns + c_of, mask=vj, other=0)  # (its programs: G; 0: one flat list)
    lastj0 = gl.load(last_read + c_of, mask=vj, other=0)
    lastj1 = gl.load(last_read + n_conns + c_of, mask=vj, other=0)
    hdr = hbuf.to(gl.pointer_type(gl.int32)) + 8 * j_of
    tag = gl.load(hdr.to(gl.pointer_type(gl.int64)), mask=vj, other=0)  # run id and round, read whole
    cnt = gl.load(hdr + 2, mask=vj, other=0)
    wend = gl.load((hdr + 3).to(gl.pointer_type(gl.float32)), mask=vj, other=0.0)
    early = gl.load((hdr + 4).to(gl.pointer_type(gl.float32)), mask=vj, other=float("inf"))
    if TABLES:
        topo = (gl.load(topo_addr + c_of, mask=vj, other=0), gl.load(t_src_p + c_of, mask=vj, other=0),
                gl.load(t_seg_p + c_of, mask=vj, other=0), gl.load(t_bkt_p + c_of, mask=vj, other=0),
                gl.load(dir_addr + c_of, mask=vj, other=0),
                gl.load(dpairs_p + c_of, mask=vj, other=0), gl.load(dwords_p + c_of, mask=vj, other=0),
                # every pair a real connection's link targets (the append reads targets unmasked)
                gl.load(link_target_addr + gl.minimum(c_of, n_conns - 1), mask=c_of * 0 < n_conns, other=0))
    else:
        topo = ()
    return last0, last1, hbuf, hcap, hG, lastj0, lastj1, tag, cnt, wend, early, topo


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
    last0, last1, _hbuf, _hcap, _hG, lastj0, lastj1, tag, cnt, _wend, _early, _topo = hdrs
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
          TRACE: gl.constexpr, TRACE_CAP: gl.constexpr, BLOCK: gl.constexpr):
    """Phase 1 of program pid, the slotted ring (uniform sources only: every source run's spikes share one e):
    what the sources emitted since this consumer last read them, into the program's group's ring; returns
    (n_ev (tracing), ok). Not ok: the ring is too small for the run -- nothing committed (counts, tables, free
    stack, watermark as they were; only scratch past the counts written), its stop flag and the launches' stop
    word ctl set: the program stops here."""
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
    LM: gl.constexpr = gl.SliceLayout(0, LP2)
    (_hist_addr, _topo_addr, _link_target_addr, _attr_addr, _dir_addr, _hcap_p, _t_src_p, _t_seg_p, _t_bkt_p,
     _t_lnk_p, _dpairs_p, _dwords_p, last_read) = _fused_plan(plan, n_conns)
    (rec_time, rec_src, rec_lo, rec_n, run_count, _head, flags, table, stack, top, nblk, _lost, log_rec,
     ovf_cap, run_cap, nb, stats) = _ring(ring, BLOCK)

    # No user code in the pull -- it only moves (e, source, link, target) records into the ring;
    #   every hook runs at delivery, in delivery order (strict per-link order)
    # per (connection, slot): its run's header -- one chain (plan -> history -> header) for everything below,
    # loaded first thing in the program (_pull_headers)
    _l0, _l1, hbuf, hcap, _hG, _lj0, _lj1, _tag, cnt, wend, early, topo = hdrs
    _ci, _cv, _c_of, j_of, _rid, fresh, n_runs = _fresh_runs(hdrs, last_read, oflags, n_conns, parity, round_id, SK,
                                                              KP, MAX_CONNS, NUM_WARPS)
    # the fresh runs, taken in in order of their emission time -- a run's spikes share one e but runs differ, and
    # a slot's run must grow in e
    n_spk = gl.where(fresh, gl.minimum(cnt, hcap), 0)  # (a uniform source's history: one flat list)
    key = gl.where(fresh, early, float("inf"))
    node_addr = hbuf + 4 * (8 * SK + SK + j_of * hcap).to(gl.int64)  # (history.py: G = 1)
    time_addr = node_addr + 4 * (SK * hcap).to(gl.int64)
    wmark = gl.load(wmark_ptr + pid)
    # per (connection, slot) pair, everything a spike's decode needs, as read-only LDS tables: a
    # spike looks its pair's values up directly (no barriers, no layout conversions per block)
    # (the plan's per-pair values: loaded first thing, _pull_headers)
    tb_j, nsrc_j, nseg_j, nbkt_w, dbuf_j, dpairs_j, dwords_j, ltp_j = topo
    nbkt_j, ocode_j = nbkt_w & 0xFFFFFF, nbkt_w >> 24  # (the plan's word: its offsets' width code << 24, FusedPlan)
    _j_offs, j_bkt, j_off, j_mean = topology_ptrs(tb_j.to(gl.pointer_type(gl.int32)), nsrc_j, nseg_j, nbkt_j)
    j_doffs, j_dfirst, j_dwords = directory_ptrs(dbuf_j.to(gl.pointer_type(gl.int32)), nsrc_j, dpairs_j)
    tab_node = _table(node_addr, SM)
    tab_time = _table(time_addr, SM)
    tab_wend = _table(wend, SM)
    tab_off = _table(j_off.to(gl.int64) | ocode_j.to(gl.int64), SM)  # (the offsets' words | their width code)
    # the segments' buckets: their words' address, its low bit set where two bytes a bucket (past 256)
    tab_gb = _table(j_bkt.to(gl.int64) | (nbkt_j > 256).to(gl.int64), SM)
    tab_mean = _table(j_mean.to(gl.int64), SM)
    tab_ltp = _table(ltp_j, SM)
    tab_doffs = _table(j_doffs.to(gl.int64), SM)
    tab_dfirst = _table(j_dfirst.to(gl.int64), SM)
    tab_dwords = _table(j_dwords.to(gl.int64), SM)
    tab_W = _table(dwords_j, SM)
    tab_first = gl.allocate_shared_memory(gl.int32, [MAX_CJ], SM)  # per e-group: each pair's first spike
    # this group's per-slot link counts, in LDS for the pull's appends (it is their only writer)
    sl = gl.arange(0, NSP, layout=LV)
    s_cnt = gl.allocate_shared_memory(gl.int32, [NSP], SM)
    # the records in the group's overflow log, claimed by the appends (_append_links): its stats word, until the
    # pull's end writes the run's status there
    gl.store(stats + 2 * pid + 1, 0)
    # the log's tags (one word an entry, after every group's records: Ring._layout)
    log_tag = rec_src - 1 + 4 * log_rec + 4 * n_groups * ovf_cap
    cnt0 = gl.load(run_count + pid * N_SLOTS + sl, mask=sl < N_SLOTS, other=0)
    # count | blocks held << CNT_BITS, so every claim learns both (_append_links); the free stack top (the
    # counts at the start, cnt0: _arena_fixup's headroom, this run's growth)
    top0 = gl.load(top + pid)
    s_cnt.store(cnt0 | (gl.load(nblk + pid * N_SLOTS + sl, mask=sl < N_SLOTS, other=0) << CNT_BITS))
    gl.barrier()
    violated = gl.to_tensor(0)
    total = gl.to_tensor(0)
    if TRACE >= 2:
        n_runs = pin_s(n_runs)
        n_ev = mark(trace, n_ev, 10, n_runs, TRACE_CAP)
    # all fresh runs sharing an emission time as ONE stream of spikes
    # (normally every source's run of the previous round), in blocks
    # spanning runs and connections; e-groups in order of e -- the distinct emission times one after
    # another, each the least after the last (one reduction a group: quiet rounds have one)
    e0 = gl.min(key, axis=0)
    while e0 < float("inf"):
        n_g = gl.where(fresh & (key == e0), n_spk, 0)
        g_first = gl.cumsum(n_g, axis=0) - n_g
        n_tot = gl.sum(n_g, axis=0)
        total += n_tot
        e_max = gl.to_tensor(float("-inf"))
        tab_first.store(g_first)
        gl.barrier()
        for t0 in range(0, n_tot, SPK):
            # (loading the next block's spikes here, before this block's appends -- a pipeline over the
            # blocks -- was no faster on the 4090: limitations.md)
            t, tv, cj_t, s, e = _spike_block(t0, n_tot, tab_first, tab_node, tab_time, LK, SPK, MAX_CJ)
            if TRACE >= 2:
                s = pin(s)
                e = pin(e)
                n_ev = mark(trace, n_ev, 11, gl.sum(tv.to(gl.int32), axis=0), TRACE_CAP)
            # GAP (D-10): source.x unsupported for now; taken at emission, it would be read off
            #   the history here, next to the spike's node and e, and travel with its records
            wend_t = tab_wend.gather(cj_t, 0)
            c_t = cj_t // KP
            seg_off = tab_off.gather(cj_t, 0)
            seg_gb = tab_gb.gather(cj_t, 0)  # (an address and the buckets' width bit: _tile_segments)
            bucket_mean = tab_mean.gather(cj_t, 0).to(gl.pointer_type(gl.float32))
            ltp_t = _target_ptr(tab_ltp.gather(cj_t, 0), GROUP_SIZE)
            a, b, lb, le = _segments_of(s, tv, pid, tab_doffs.gather(cj_t, 0).to(gl.pointer_type(gl.int32)),
                                tab_dfirst.gather(cj_t, 0).to(gl.pointer_type(gl.int64)),
                                tab_dwords.gather(cj_t, 0).to(gl.pointer_type(gl.int32)),
                                tab_W.gather(cj_t, 0))
            if TRACE >= 2:
                b = pin(b)
                n_ev = mark(trace, n_ev, 12, gl.sum((b > a).to(gl.int32), axis=0), TRACE_CAP)
            # (the uniform contract: no spike below the watermark or past its run's window -- else flag 2)
            take = tv & (e >= wmark) & (e < wend_t)
            has = b > a
            violated = gl.maximum(violated, gl.max((tv & has & ~take).to(gl.int32), axis=0))
            e_max = gl.maximum(e_max, gl.max(gl.where(take & has, e, float("-inf")), axis=0))
            n_ev = _append_links(s, e, take, c_t, a, b, lb, le, seg_off, seg_gb, bucket_mean,
                                 ltp_t, s_cnt, stats + 2 * pid + 1, pid, k_lo, slot_width,
                                 rec_time, rec_src, rec_lo, rec_n,
                                 flags, trace, n_ev, table, log_rec, log_tag, ovf_cap, N_SLOTS, run_cap,
                                 LP2, LM, SPK, MSEG, TRACE, TRACE_CAP, NUM_WARPS, GROUP_SIZE, BLOCK, nb)
            if TRACE >= 2:
                n_ev = mark(trace, n_ev, 13, gl.sum(gl.where(take, b - a, 0), axis=0), TRACE_CAP)
        wmark = gl.maximum(wmark, e_max)  # later e-groups are compared against this one
        gl.barrier()  # the group's appends are in before the next group's (a slot's run grows in e)
        e0 = gl.min(gl.where(key > e0, key, float("inf")), axis=0)
    if violated > 0:
        gl.atomic_max(flags + 2, 1)
    gl.barrier()
    if TRACE >= 3:
        n_ev = mark(trace, n_ev, 19, 0, TRACE_CAP)
    ok, top0, used, most = _arena_fixup(s_cnt, cnt0, rec_src - 1, table, stack, log_rec, log_tag, ovf_cap, top0,
                                       pid, sl, LV, N_SLOTS, run_cap, BLOCK, nb, NUM_WARPS)
    if TRACE >= 3:
        n_ev = mark(trace, n_ev, 20, pin_s(most), TRACE_CAP)
    gl.store(stats + 2 * pid, used)  # the run's status: the blocks the group holds, the records it logged
    gl.store(stats + 2 * pid + 1, most)
    if ok:
        packed = s_cnt.load(LV)  # the counts and block counts back to the ring
        gl.store(run_count + pid * N_SLOTS + sl, packed & ((1 << CNT_BITS) - 1), mask=sl < N_SLOTS)
        gl.store(nblk + pid * N_SLOTS + sl, packed >> CNT_BITS, mask=sl < N_SLOTS)
        gl.store(top + pid, top0)
    if TRACE >= 3:
        n_ev = mark(trace, n_ev, 21, 0, TRACE_CAP)
    if ok:
        gl.store(wmark_ptr + pid, wmark)
    else:
        # a ring too small for this run: nothing committed; the run stops here, and with it every run that
        # starts after (_run_gate) -- the host resizes and runs them again (naer2/sim/recovery.py)
        gl.atomic_max(flags + FLAG_STOPPED, 1)
        gl.atomic_max(ctl, 1)
    gl.barrier()  # this program's ring entries are complete before it delivers
    if TRACE:
        n_ev = mark(trace, n_ev, 2, total, TRACE_CAP)
    return n_ev, ok


# ------------------------------------------------- phase 1, queues (SPIKES.md)
#
# A population whose incoming connections each have one delay value: a queue per (group, connection) -- a cell of
# the ring (N_SLOTS: the connections), its records in emission order, so in arrival order (e + D_c). The pull
# takes a connection's fresh runs in run order (a source's runs follow each other in time), each run's spikes
# merged into (e, node) order from its source programs' sorted regions (history.py) and appended in that order;
# delivery merges the queues by arrival (_deliver_queues). A queue's blocks: all through its block table (it
# keeps none); past the committed count, the pull writes scratch -- committed (counts, blocks, the free
# stack's top) only if the whole pull fits, else the run stops and reruns (naer2/sim/recovery.py).

QNB = gl.constexpr(256)  # time bins a source run's spikes are counted in (their chunks: whole bins)
QCH = gl.constexpr(512)  # the most spikes a chunk merges in LDS (bins grouped to QCH / 2 + one; past: merge path)


@gluon.jit
def _qbin(e, lo, inv):
    """A spike's time bin in its run (QNB over [earliest, window end)): monotone in e."""
    return gl.minimum(gl.maximum(gl.floor((e - lo) * inv).to(gl.int32), 0), QNB - 1)


@gluon.jit
def _qbound(gv, gvalid, bk, start, end, time_p, R_r, lo, inv):
    """Per region g (the lanes): the first index in [start, end) whose bin is bk or later -- a region is sorted by
    e (history.py), so its spikes of the bins before bk are [start, that)."""
    pos = start
    n_max = gl.max(gl.where(gvalid, end - start, 0), axis=0)
    step = gl.to_tensor(1)
    while step * 2 <= n_max:
        step = step * 2
    while step > 0:
        probe = pos + step
        ok = gvalid & (probe <= end)
        e = gl.load(time_p + (gv * R_r + probe - 1).to(gl.int64), mask=ok, other=0.0)
        pos = gl.where(ok & (_qbin(gl.where(ok, e, lo), lo, inv) < bk), probe, pos)
        step = step // 2
    return pos


@gluon.jit
def _qspike(t, s_cp, s_st, node_p, time_p, R_r, m, GP: gl.constexpr):
    """Spike t of a stream over the regions' ranges (s_cp: each range's first, s_st: its start in its region; a
    range without spikes starts where the next does): its node and e."""
    g = _search(s_cp, t, 0, GP, GP)
    i = s_st.gather(g, 0) + (t - s_cp.gather(g, 0))
    at = (g * R_r + i).to(gl.int64)
    return gl.load(node_p + at, mask=m, other=0), gl.load(time_p + at, mask=m, other=0.0), g, i


@gluon.jit
def _qbefore(e, s, g2, start, end, node_p, time_p, R_r, m):
    """Per lane: how many spikes of region g2's range [start, end) come before (e, s) in (e, node) order (the
    region sorted; one neuron is one region's, so never a tie)."""
    pos = gl.zeros_like(s) + start
    step = gl.to_tensor(1)
    while step * 2 <= end - start:
        step = step * 2
    while step > 0:
        probe = pos + step
        ok = m & (probe <= end)
        at = (g2 * R_r + probe - 1).to(gl.int64)
        e2 = gl.load(time_p + at, mask=ok, other=0.0)
        s2 = gl.load(node_p + at, mask=ok, other=0)
        pos = gl.where(ok & ((e2 < e) | ((e2 == e) & (s2 < s))), probe, pos)
        step = step // 2
    return pos - start


@gluon.jit
def _qrank(n_k, s_cp, s_st, s_ce, s_cn, s_se, s_sn, node_p, time_p, R_r, GP: gl.constexpr, NUM_WARPS: gl.constexpr):
    """A chunk of n_k <= QCH spikes (the regions' ranges: s_cp, s_st) into s_se, s_sn in (e, node) order: into LDS
    (s_ce, s_cn), then each spike's place by counting the spikes before it in (e, node, place) -- every place a
    distinct key."""
    L: gl.constexpr = 32 * NUM_WARPS
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    L2: gl.constexpr = gl.BlockedLayout([1, 32], [32, 1], [NUM_WARPS, 1], [1, 0])
    LIr: gl.constexpr = gl.SliceLayout(1, L2)
    LJr: gl.constexpr = gl.SliceLayout(0, L2)
    lane = gl.arange(0, L, layout=LV)
    for f0 in range(0, n_k, L):
        f = f0 + lane
        m = f < n_k
        s, e, _g, _i = _qspike(f, s_cp, s_st, node_p, time_p, R_r, m, GP)
        s_ce.scatter(gl.where(m, e, float("inf")), gl.where(m, f, QCH + (f - f0)), 0)
        s_cn.scatter(s, gl.where(m, f, QCH + (f - f0)), 0)
    gl.barrier()
    for i0 in range(0, n_k, L):
        i = i0 + gl.arange(0, L, layout=LIr)
        vi = i < n_k
        ei = s_ce.gather(gl.minimum(i, QCH - 1), 0)
        ni = s_cn.gather(gl.minimum(i, QCH - 1), 0)
        rank = gl.zeros([L], gl.int32, layout=LIr)
        for j0 in range(0, n_k, 32):
            jj = j0 + gl.arange(0, 32, layout=LJr)
            ej = s_ce.gather(gl.minimum(jj, QCH - 1), 0)[None, :]
            nj = s_cn.gather(gl.minimum(jj, QCH - 1), 0)[None, :]
            e2 = ei[:, None]
            n2 = ni[:, None]
            bf = (ej < e2) | ((ej == e2) & ((nj < n2) | ((nj == n2) & (jj[None, :] < i[:, None]))))
            rank += gl.sum((bf & (jj[None, :] < n_k)).to(gl.int32), axis=1)
        dst = gl.where(vi, rank, QCH + (i - i0))
        s_se.scatter(ei, dst, 0)
        s_sn.scatter(ni, dst, 0)


@gluon.jit
def _qmerge_path(n_k, w0, s_cp, s_st, s_se, s_sn, st_g, en_g, G_r, gv, node_p, time_p, R_r, GP: gl.constexpr,
                 NUM_WARPS: gl.constexpr):
    """Window w0 .. w0 + QCH of a chunk past QCH (a burst in one time bin) into s_se, s_sn in (e, node) order:
    each spike's rank by merge path -- its place in its region's range (st_g .. en_g) + every other region's
    spikes before it (each sorted: _qbefore) -- the window's own placed (slow, rare)."""
    L: gl.constexpr = 32 * NUM_WARPS
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    lane = gl.arange(0, L, layout=LV)
    for f0 in range(0, n_k, L):
        f = f0 + lane
        m = f < n_k
        s, e, g, i = _qspike(f, s_cp, s_st, node_p, time_p, R_r, m, GP)
        rank = f - s_cp.gather(g, 0)
        for g2 in range(0, gl.maximum(G_r, 1)):
            nb2 = _qbefore(e, s, g2, _pick(gv == g2, st_g), _pick(gv == g2, en_g), node_p, time_p, R_r,
                           m & (g != g2))
            rank += gl.where(g != g2, nb2, 0)
        inw = m & (rank >= w0) & (rank < w0 + QCH)
        s_se.scatter(e, gl.where(inw, rank - w0, QCH + (f - f0)), 0)
        s_sn.scatter(s, gl.where(inw, rank - w0, QCH + (f - f0)), 0)


@gluon.jit
def _qappend(n_w, s_se, s_sn, c, cell, tail, held, tp, lack, pid, rec0, table, stack, nb,
             dir_offs, dir_ent, dir_words, dwords_r, lt32, LV: gl.constexpr, NUM_WARPS: gl.constexpr,
             GROUP_SIZE: gl.constexpr, N_SLOTS: gl.constexpr, BLOCK: gl.constexpr):
    """A merged window's n_w spikes (s_se, s_sn: in (e, node) order), a tile at a time: each spike's segment into
    the group (its links there: one delay, one segment) appended to the connection's queue (cell) in that
    order as one record -- positions by a scan, the queue's new blocks off the group's free stack (tp; none
    left: lack). Returns (tail, held, tp, lack)."""
    L: gl.constexpr = 32 * NUM_WARPS
    lane = gl.arange(0, L, layout=LV)
    for u0 in range(0, n_w, L):
        u = u0 + lane
        m = u < n_w
        s = s_sn.gather(gl.minimum(u, QCH - 1), 0)
        e = s_se.gather(gl.minimum(u, QCH - 1), 0)
        lo_l, le = _links_of(s, m, pid, dir_offs, dir_ent, dir_words, dwords_r)
        has = m & (le > lo_l)  # (one delay: one segment a spike and group, its links the pair's)
        n_l = gl.where(has, le - lo_l, 0)
        # one record per spike's segment into the group: (e, source word, its first link, its links) --
        # delivery expands it (_walk_batch)
        one = has.to(gl.int32)
        pos = tail + gl.cumsum(one, axis=0) - one
        tail = tail + gl.sum(one, axis=0)
        need = (tail + BLOCK - 1) // BLOCK
        while held < need:  # the queue's new blocks, off the group's free stack
            if (tp > 0) & (held < nb):
                bid = gl.load(stack + pid * nb + tp - 1)
                gl.store(table + cell * nb + held, bid)
                tp = tp - 1
            else:
                lack = lack + 1
            held = held + 1
        gl.barrier()  # (the table's new entries before this tile's reads)
        blk = gl.load(table + cell * nb + pos // BLOCK, mask=has, other=0)
        rec, ok = _blk_rec(cell, pos, blk, N_SLOTS, BLOCK, nb)
        _store_records(rec0, 4 * rec, e, (c << 24) | s, lo_l, n_l, has & ok & (lack == 0), NUM_WARPS)
    return tail, held, tp, lack


@gluon.jit
def _pull_queues(pid, n_groups, plan, n_conns, ring, oflags, ctl, round_id, parity, hdrs, trace, n_ev,
                 SK: gl.constexpr, KP: gl.constexpr, MAX_CONNS: gl.constexpr, N_SLOTS: gl.constexpr,
                 NUM_WARPS: gl.constexpr, GROUP_SIZE: gl.constexpr, TRACE: gl.constexpr, TRACE_CAP: gl.constexpr,
                 BLOCK: gl.constexpr, GP: gl.constexpr):
    """Phase 1 of program pid, queues (see above): every fresh source run, in (connection, run) order, into its
    connection's queue of the group -- its spikes in (e, node) order (a time histogram, chunks of whole bins, each
    merged by rank in LDS), every link of a spike one record, positions by a scan (no atomics: the program is
    the queue's only writer). Returns (n_ev, ok) as _pull: not ok, nothing committed, the run stops."""
    MAX_CJ: gl.constexpr = MAX_CONNS * KP
    SM: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    LKC: gl.constexpr = gl.BlockedLayout([1, MAX_CJ], [32, 1], [NUM_WARPS, 1], [1, 0])
    L: gl.constexpr = 32 * NUM_WARPS
    (_hist_addr, topo_addr, link_target_addr, _attr_addr, dir_addr, _hcap_p, t_src_p, t_seg_p, _t_bkt_p, _t_lnk_p,
     dpairs_p, dwords_p, last_read) = _fused_plan(plan, n_conns)
    (rec_time, rec_src, _ml, _mn, run_count, _head, flags, table, stack, top, nblk, _lost, _lr, _oc, _mcap,
     nb, stats) = _ring(ring, BLOCK)
    rec0 = rec_src - 1
    _l0, _l1, hbuf, hcap, hG, _lj0, _lj1, _tag, cnt, wend, early, _topo = hdrs
    ci, cv, c_of, j_of, rid, fresh, n_runs = _fresh_runs(hdrs, last_read, oflags, n_conns, parity, round_id, SK, KP,
                                                         MAX_CONNS, NUM_WARPS)
    G1 = gl.maximum(hG, 1)
    cnt_addr = hbuf + 4 * (8 * SK + j_of * G1).to(gl.int64)
    node_addr = hbuf + 4 * (8 * SK + SK * G1 + j_of * G1 * hcap).to(gl.int64)
    time_addr = node_addr + 4 * (SK * G1 * hcap).to(gl.int64)
    n_flat = gl.where(fresh, gl.minimum(cnt, hcap), 0)
    # the fresh runs in (connection, run id) order: each pair's rank
    k_r = gl.convert_layout(gl.where(fresh, c_of * 1048576 + (rid & 1048575), 2147483647), gl.SliceLayout(0, LKC))
    k_l = gl.convert_layout(gl.where(fresh, c_of * 1048576 + (rid & 1048575), 2147483647), gl.SliceLayout(1, LKC))
    cj_r = gl.arange(0, MAX_CJ, layout=gl.SliceLayout(0, LKC))
    cj_l = gl.arange(0, MAX_CJ, layout=gl.SliceLayout(1, LKC))
    before = (k_r[None, :] < k_l[:, None]) | ((k_r[None, :] == k_l[:, None]) & (cj_r[None, :] < cj_l[:, None]))
    order = gl.convert_layout(gl.sum(before.to(gl.int32), axis=1), LV)
    # per connection: its topology, and its queue's count and blocks (committed at the end)
    nsrc_c = gl.load(t_src_p + ci, mask=cv, other=0)
    dbuf_c = gl.load(dir_addr + ci, mask=cv, other=0)
    dpairs_c = gl.load(dpairs_p + ci, mask=cv, other=0)
    dwords_c = gl.load(dwords_p + ci, mask=cv, other=0)
    ltp_c = gl.load(link_target_addr + ci, mask=cv, other=0)
    tails = gl.load(run_count + pid * N_SLOTS + ci, mask=cv, other=0)
    helds = gl.load(nblk + pid * N_SLOTS + ci, mask=cv, other=0)
    tp0 = gl.load(top + pid)
    tp = tp0
    lack = gl.to_tensor(0)  # blocks the free stack couldn't give
    total = gl.to_tensor(0)
    # LDS: the run's histogram, the regions' ranges, a chunk as loaded and as merged
    hist = gl.allocate_shared_memory(gl.int32, [QNB], SM)
    s_cp = gl.allocate_shared_memory(gl.int32, [GP], SM)
    s_st = gl.allocate_shared_memory(gl.int32, [GP], SM)
    s_ce = gl.allocate_shared_memory(gl.float32, [2 * QCH], SM)  # (past QCH: the unused lanes' dump; a lane count <= QCH)
    s_cn = gl.allocate_shared_memory(gl.int32, [2 * QCH], SM)
    s_se = gl.allocate_shared_memory(gl.float32, [2 * QCH], SM)
    s_sn = gl.allocate_shared_memory(gl.int32, [2 * QCH], SM)
    gv = gl.arange(0, GP, layout=LV)
    bq = gl.arange(0, QNB, layout=LV)
    lane = gl.arange(0, L, layout=LV)
    for ri in range(0, n_runs):
        # the run: its connection's queue, its source's history (regions in program order: hG of them, R_r spikes
        # each; G_r 0: one flat list), its time span (the bins), the connection's topology
        sel = order == ri
        c = _pick(sel, c_of)
        G_r = _pick(sel, hG)
        R_r = _pick(sel, hcap)
        node_p = _pick(sel, node_addr).to(gl.pointer_type(gl.int32))
        time_p = _pick(sel, time_addr).to(gl.pointer_type(gl.float32))
        cnt_p = _pick(sel, cnt_addr).to(gl.pointer_type(gl.int32))
        lo = _pick(sel, early)
        inv = QNB / gl.maximum(_pick(sel, wend) - lo, 1e-6)
        selc = ci == c
        dir_offs, dir_ent, dir_words = directory_ptrs(_pick(selc, dbuf_c).to(gl.pointer_type(gl.int32)),
                                                      _pick(selc, nsrc_c), _pick(selc, dpairs_c))
        dwords_r = _pick(selc, dwords_c)
        lt32 = _pick(selc, ltp_c).to(gl.pointer_type(gl.int32))
        cell = pid * N_SLOTS + c
        tail = _pick(selc, tails)
        held = _pick(selc, helds)
        gvalid = gv < gl.maximum(G_r, 1)
        cnt_g = gl.where(G_r == 0, gl.where(gv == 0, _pick(sel, n_flat), 0),
                         gl.minimum(gl.load(cnt_p + gv, mask=gvalid & (G_r > 0), other=0), R_r))
        n_run = gl.sum(cnt_g, axis=0)
        total += n_run
        if TRACE >= 2:
            n_ev = mark(trace, n_ev, 10, pin_s(n_run), TRACE_CAP)  # ("runs": a source run's spikes)
        # 1. its time histogram: chunks of whole bins, QCH / 2 spikes and a bin at most
        hist.store(gl.zeros_like(bq))
        s_cp.store(gl.cumsum(cnt_g, axis=0) - cnt_g)
        s_st.store(gl.zeros_like(gv))
        gl.barrier()
        for t0 in range(0, n_run, L):
            t = t0 + lane
            m = t < n_run
            _s, e, _g, _i = _qspike(t, s_cp, s_st, node_p, time_p, R_r, m, GP)
            hist.atomic_scatter_add(m.to(gl.int32), _qbin(gl.where(m, e, lo), lo, inv), 0)
        gl.barrier()
        hv = hist.load(LV)
        if TRACE >= 2:
            n_ev = mark(trace, n_ev, 11, pin_s(gl.max(hv, axis=0)), TRACE_CAP)  # ("spikes": its histogram)
        cid = (gl.cumsum(hv, axis=0) - hv) // (QCH // 2)
        n_ch = gl.max(gl.where(hv > 0, cid, -1), axis=0) + 1
        st_g = gl.zeros_like(gv)
        for k in range(0, n_ch):
            # 2. the chunk's bins, and per region its range (the regions sorted: one search a boundary)
            en_g = _qbound(gv, gvalid, gl.sum((cid <= k).to(gl.int32), axis=0), st_g, cnt_g, time_p, R_r, lo, inv)
            sz = en_g - st_g
            n_k = gl.sum(sz, axis=0)
            gl.barrier()  # (the last chunk's tables read)
            s_cp.store(gl.cumsum(sz, axis=0) - sz)
            s_st.store(st_g)
            gl.barrier()
            # 3. its spikes in (e, node) order, QCH at a time -- one window, unless a burst in one time bin (equal
            # times) fills the chunk past QCH -- and 4. appended in that order
            for w0 in range(0, n_k, QCH):
                if n_k <= QCH:
                    _qrank(n_k, s_cp, s_st, s_ce, s_cn, s_se, s_sn, node_p, time_p, R_r, GP, NUM_WARPS)
                else:
                    _qmerge_path(n_k, w0, s_cp, s_st, s_se, s_sn, st_g, en_g, G_r, gv, node_p, time_p, R_r, GP,
                                 NUM_WARPS)
                gl.barrier()
                if TRACE >= 2:
                    n_ev = mark(trace, n_ev, 12, n_k, TRACE_CAP)  # ("found": a window ordered)
                tail, held, tp, lack = _qappend(gl.minimum(n_k - w0, QCH), s_se, s_sn, c, cell, tail, held, tp,
                                                lack, pid, rec0, table, stack, nb, dir_offs, dir_ent, dir_words,
                                                dwords_r, lt32, LV, NUM_WARPS, GROUP_SIZE, N_SLOTS, BLOCK)
                gl.barrier()
                if TRACE >= 2:
                    n_ev = mark(trace, n_ev, 13, pin_s(tail), TRACE_CAP)  # ("appended": the window's segments)
            st_g = en_g
        tails = gl.where(selc, tail, tails)
        helds = gl.where(selc, held, helds)
    fits = lack == 0
    gl.store(stats + 2 * pid, gl.where(fits, nb - tp, nb - tp0 + gl.sum(helds - gl.load(nblk + pid * N_SLOTS + ci,
                                                                                      mask=cv, other=0), axis=0)))
    gl.store(stats + 2 * pid + 1, 0)
    if fits:
        gl.store(run_count + pid * N_SLOTS + ci, tails, mask=cv)
        gl.store(nblk + pid * N_SLOTS + ci, helds, mask=cv)
        gl.store(top + pid, tp)
    else:
        gl.atomic_max(flags + FLAG_STOPPED, 1)
        gl.atomic_max(ctl, 1)
    gl.barrier()
    if TRACE:
        n_ev = mark(trace, n_ev, 2, total, TRACE_CAP)
    return n_ev, fits


# ------------------------------------------------- phase 2: delivery


@gluon.jit
def _deliver(state, pid, n_groups, plan, n_conns, ring, k_lo, k_hi, offs, lane, mask,
             log_ptr, log_cap, trace, n_ev, ectx, RECEIVE: gl.constexpr, GROUP_SIZE: gl.constexpr,
             N_SLOTS: gl.constexpr, STREAM: gl.constexpr, U: gl.constexpr,
             SPT: gl.constexpr, NUM_WARPS: gl.constexpr, MAX_CONNS: gl.constexpr, LOG: gl.constexpr,
             TRACE: gl.constexpr, TRACE_CAP: gl.constexpr, BLOCK: gl.constexpr, STAGE_W: gl.constexpr = True,
             T_A: gl.constexpr = 1.0, T_C: gl.constexpr = 0.0, T_B: gl.constexpr = 0.0,
             QUEUES: gl.constexpr = False, t_cut=0.0, RECV1: gl.constexpr = None, SEND1: gl.constexpr = None,
             OW: gl.constexpr = 1):
    """Phase 2 of program pid: its group's records delivered (SPIKES.md: one delivery) -- a record source
    staging them in delivery order, a batch at a time, each batch walked over owner lists (_walk_batch: OW; the
    receive RECEIVE per entry, or RECV1 and SEND1 per neuron and time). state: the tuple of node attrs receive
    touches, [GROUP_SIZE] tensors in the program's neuron layout (lane's). ectx: the run's history slot for
    spikes inside delivery (_emit_ctx; () without any).
    The record sources: QUEUES, the population's queues (_pull_queues) merged by arrival up to t_cut (the run's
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
    (rec_time, rec_src, rec_lo, rec_n, run_count, head_p, _flags, table, stack, top, nblk, lost, _log_rec,
     _ovf_cap, run_cap, nb, stats) = _ring(ring, BLOCK)
    keep_n = gl.load(ring + H_KEEP).to(gl.int32)  # (the blocks a delivered slot keeps: Ring.keep)
    log_e = (log_ptr + 4 * log_cap + 1).to(gl.pointer_type(gl.float32))
    # the connections' attribute pointers (weights by link index) and link targets, read-only tables
    # GAP (D-7): one block pointer per connection; one LDS stage buffer per attr slot -- the most
    #   attrs any variant's receive reads (here: the weight), D-7
    cq = gl.arange(0, MAX_CONNS, layout=LV)
    s_atp = gl.allocate_shared_memory(gl.int64, [MAX_CONNS], SM)
    if STAGE_W:  # (no per-link attr read: the table unused)
        s_atp.store(gl.load(attr_addr + cq, mask=cq < n_conns, other=0))
    s_ltp = _table(gl.load(_link_target_addr + cq, mask=cq < n_conns, other=0), SM)
    # a batch's records as staged (m_*: time word, source word, first link, links -- or the target, one link
    # each), their links' offsets, the owner lists (ib_*), the partition's counts; a queue's batch up to QL
    # links (Brunel: ~25 a segment), a slot's up to STREAM
    # (the dumps inside, their last 32 words: shared memory limits the programs per multiprocessor here --
    # Brunel on the 4090, 48.7 -> 28.7 KiB with the inboxes', 2 -> 3, 2026-11-30)
    # (a few-owner batch: QL // owners links at most, the lists interleaved -- a slot's block whole)
    QL: gl.constexpr = QLC if QUEUES else (4 * STREAM if GROUP_SIZE // OW <= 16 else 2 * STREAM)
    m_t = gl.allocate_shared_memory(gl.float32, [STREAM], SM)
    m_src = gl.allocate_shared_memory(gl.int32, [STREAM], SM)
    m_lo = gl.allocate_shared_memory(gl.int32, [STREAM], SM)
    m_n = gl.allocate_shared_memory(gl.int32, [STREAM], SM)
    s_off = gl.allocate_shared_memory(gl.int32, [STREAM], SM)
    ib_w = gl.allocate_shared_memory(gl.float32, [QL], SM)
    ib_a = gl.allocate_shared_memory(gl.float32, [QL], SM)
    b_cnt = gl.allocate_shared_memory(gl.int32, [GROUP_SIZE], SM)
    b_start = gl.allocate_shared_memory(gl.int32, [GROUP_SIZE], SM)
    b_run = gl.allocate_shared_memory(gl.int32, [GROUP_SIZE], SM)
    b_tmp = gl.allocate_shared_memory(gl.int32, [32 * NUM_WARPS], SM)
    if OW > 1:
        ib_t = gl.allocate_shared_memory(gl.int32, [QL], SM)
    else:  # placeholder, never touched
        ib_t = b_tmp
    if LOG:
        ib_s = gl.allocate_shared_memory(gl.int32, [QL], SM)
    else:  # placeholder, never touched
        ib_s = b_tmp
    if QUEUES:  # the merge's candidates' arrivals per queue, each connection's (one) delay
        s_arr = gl.allocate_shared_memory(gl.float32, [MAX_CONNS * STREAM], SM)
        cv = gl.arange(0, MAX_CONNS, layout=LV)
        dcls = gl.load((plan + 20 * n_conns + cv).to(gl.pointer_type(gl.float32)), mask=cv < n_conns, other=0.0)
    gl.barrier()
    tp = gl.load(top + pid)  # the group's free-stack top through the delivery, stored once at its end
    lost_v = gl.load(lost)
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
            nq, taken = _merge_segments(rec_time, rec_src - 1, pid * N_SLOTS, cur, tails, dcls, cv, s_arr, m_t,
                                        m_src, m_lo, m_n, table, STREAM, NUM_WARPS, N_SLOTS, BLOCK, nb,
                                        heads, t_cut)
            cur = cur + taken
            more = nq
            if TRACE:
                n_ev = mark(trace, n_ev, 5, nq, TRACE_CAP)
            state = _walk_batch(nq, m_t, m_src, m_lo, m_n, s_off, ib_w, ib_a, ib_t, b_cnt, b_start, b_run, b_tmp,
                                s_atp, s_ltp, state, lane, mask, pid, ectx, RECEIVE, RECV1, SEND1, GROUP_SIZE,
                                STREAM, NUM_WARPS, STAGE_W, OW, False, 1.0, 0.0, LOG, ib_s, log_ptr, log_e,
                                log_cap, k_lo, QL, U, SPT)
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
    else:  # the slotted ring: its due slots, each its records in order (one link each, its target) at its time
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
                state = _walk_batch(nq, m_t, m_src, m_lo, m_n, s_off, ib_w, ib_a, ib_t, b_cnt, b_start, b_run,
                                    b_tmp, s_atp, s_ltp, state, lane, mask, pid, ectx, RECEIVE, RECV1, SEND1,
                                    GROUP_SIZE, STREAM, NUM_WARPS, STAGE_W, OW, True, T_A, tk, LOG, ib_s, log_ptr,
                                    log_e, log_cap, k, QL, U, SPT)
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
        # the group's stats word: the records it logged | that need << 24 (the run's status, the sizer)
        sw = stats + 2 * pid + 1
        gl.store(sw, (gl.load(sw) & 0xFFFFFF) | (gl.minimum(need, 127) << 24))
    gl.store(top + pid, tp)
    if TRACE:
        n_ev = mark(trace, n_ev, 7, 0, TRACE_CAP)
    return state, n_ev


# ------------------------------------------------- phase 3: emission


@gluon.jit
def _emit_spikes(fires, e, offs, pid, n_groups, history, hist_cap, run_id, K: gl.constexpr, SPT: gl.constexpr,
                 NUM_WARPS: gl.constexpr, REGIONS: gl.constexpr = False):
    """One n2.spike() site's spikes into the history: fires (which lanes
    spiked) and e (their emission times), [GROUP_SIZE] in the program's
    neuron layout -- REGIONS (a non-uniform producer): into program pid's
    own region of the run (hist_cap spikes, history.py), after what its
    earlier sites put there, in lane order: a fixed place, whatever the
    other programs do; else into the run's one flat list (hist_cap: its
    cap), where one count atomic places them. A run can call
    this any number of times (D-3: several sites, a neuron spiking more than
    once, a site in a loop)."""
    LS: gl.constexpr = gl.BlockedLayout([SPT], [32], [NUM_WARPS], [0])
    _n_fire = fires.to(gl.int32)
    _local_pos = gl.convert_layout(gl.cumsum(gl.convert_layout(_n_fire, LS), axis=0), fires.type.layout) - _n_fire
    n_emit = gl.sum(_n_fire, axis=0)
    # the region holds hist_cap (EmissionHistory: its run cap over the programs, default one spike per neuron);
    #   past it the overflow flag (the runtime raises: PopulationRuntime.check)
    if REGIONS:
        (h_tag, h_count, h_wend, h_min, h_counts, h_node, h_time, h_overflow) = history_ptrs(
            history, run_id % K, K, n_groups, hist_cap)
        base = gl.atomic_add(h_counts + pid, n_emit)  # (the program's own count: its sites one after another)
        gl.atomic_add(h_count, n_emit)  # (the run's: a sum, in any order)
        at = pid * hist_cap + base + _local_pos
    else:
        (h_tag, h_count, h_wend, h_min, h_counts, h_node, h_time, h_overflow) = history_ptrs(
            history, run_id % K, K, 1, hist_cap)
        base = gl.atomic_add(h_count, n_emit)  # this site's place in the run's flat list
        at = base + _local_pos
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
    its place by an atomic -- the region is ordered at the run's end, _sort_region. nodes: the lanes' neurons;
    t: the spike time (broadcast to fire)."""
    gl.static_assert(len(fire.shape) == 1, "spikes inside delivery: the queues' batch walk only")
    p_count, h_count, h_min, h_node, h_time, h_overflow, hist_cap = ectx
    f = fire.to(gl.int32)
    n1 = gl.sum(f, axis=0)
    if n1 > 0:
        zero1 = gl.zeros_like(f)
        pos1 = gl.atomic_add(p_count + zero1, 1, mask=fire)
        gl.atomic_add(h_count, n1)
        put1 = fire & (pos1 < hist_cap)
        tt1 = t + gl.zeros_like(f.to(gl.float32))
        gl.store(h_node + pos1, nodes, mask=put1)
        gl.store(h_time + pos1, tt1, mask=put1)
        gl.atomic_min(h_min, gl.min(gl.where(put1, tt1, float("inf")), axis=0))
        gl.atomic_max(h_overflow + zero1, 1, mask=fire & (pos1 >= hist_cap))


@gluon.jit
def _region_reset(pid, n_groups, history, hist_cap, run_id, K: gl.constexpr):
    """Program pid's count of the run's slot to 0, at its run's start, before it emits (REGIONS): the slot's old
    run stays whole until its producer's next run writes it -- a consumer still reading it (K - 1 runs behind)
    reads its region counts mid-pull, after its header (history.py). The program the count's only writer."""
    (_ht, _hc, _hw, _hm, h_counts, _hn, _hti, _ho) = history_ptrs(history, run_id % K, K, n_groups, hist_cap)
    gl.store(h_counts + pid, 0)


@gluon.jit
def _sort_region(pid, n_groups, history, hist_cap, run_id, K: gl.constexpr, GROUP_SIZE: gl.constexpr,
                 NUM_WARPS: gl.constexpr):
    """Program pid's region of the run's history (history.py) ordered by (e, node), in place -- a non-uniform
    producer's (SPIKES.md: a consumer's queues need a source's runs in e order; the total key makes it the same
    whatever order the warps emitted in). Up to 4 GROUP_SIZE spikes (four a neuron) through LDS: each one's rank among them
    (the ones before it in (e, node, position)), then each written to its rank. More: left as it is, the
    overflow flag set (EmissionHistory: R past 4 GROUP_SIZE raises)."""
    (_ht, _hc, _hw, _hm, h_counts, h_node, h_time, h_overflow) = history_ptrs(history, run_id % K, K, n_groups,
                                                                              hist_cap)
    RS: gl.constexpr = 4 * GROUP_SIZE
    LI: gl.constexpr = 32 * NUM_WARPS
    JB: gl.constexpr = 32
    node = h_node + pid * hist_cap
    time = h_time + pid * hist_cap
    gl.barrier()  # (the program's spikes all in its region: every warp's stores before the reads)
    n = gl.minimum(gl.load(h_counts + pid), hist_cap)
    if n > RS:
        gl.atomic_max(h_overflow, 1)
    elif n > 1:
        SM: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
        L1: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
        L2: gl.constexpr = gl.BlockedLayout([1, JB], [32, 1], [NUM_WARPS, 1], [1, 0])
        LIr: gl.constexpr = gl.SliceLayout(1, L2)
        LJr: gl.constexpr = gl.SliceLayout(0, L2)
        q = gl.arange(0, RS, layout=L1)
        s_e = _table(gl.load(time + q, mask=q < n, other=float("inf")), SM)
        s_n = _table(gl.load(node + q, mask=q < n, other=0), SM)
        gl.barrier()
        for i0 in range(0, n, LI):
            i = i0 + gl.arange(0, LI, layout=LIr)
            vi = i < n
            ei = s_e.gather(gl.minimum(i, RS - 1), 0)
            ni = s_n.gather(gl.minimum(i, RS - 1), 0)
            rank = gl.zeros([LI], gl.int32, layout=LIr)
            for j0 in range(0, n, JB):
                j = j0 + gl.arange(0, JB, layout=LJr)
                ej = s_e.gather(gl.minimum(j, RS - 1), 0)[None, :]
                nj = s_n.gather(gl.minimum(j, RS - 1), 0)[None, :]
                e2 = ei[:, None]
                n2 = ni[:, None]
                before = (ej < e2) | ((ej == e2) & ((nj < n2) | ((nj == n2) & (j[None, :] < i[:, None]))))
                rank += gl.sum((before & (j[None, :] < n)).to(gl.int32), axis=1)
            gl.store(time + rank, ei, mask=vi)
            gl.store(node + rank, ni, mask=vi)


@gluon.jit
def _emit_close(pid, n_groups, history, hist_cap, run_id, round_id, t_end, trace, n_ev, K: gl.constexpr,
                TRACE: gl.constexpr, TRACE_CAP: gl.constexpr, REGIONS: gl.constexpr = False):
    """The run's end: program 0 writes its header (window end, then the tag
    -- one store, never a new run id with an old round) and clears the next
    run's slot's header (its regions' counts: each program at its own run's
    start, _region_reset). Returns n_ev (tracing)."""
    if TRACE:
        n_ev = mark(trace, n_ev, 8, 0, TRACE_CAP)
    # GAP (D-11): edge backward out of scope -- needs this run's spikes at every incoming link of each firing
    #   target (a reverse topology), D-11
    G_h = n_groups if REGIONS else 1
    (n_tag, n_count, _nw, n_min, _ncs, _nn, _nt, _no) = history_ptrs(history, (run_id + 1) % K, K, G_h, hist_cap)
    if pid == 0:
        (h_tag, _hc, h_wend, _hm, _hcs, _hn, _ht, _ho) = history_ptrs(history, run_id % K, K, G_h, hist_cap)
        gl.store(h_wend, t_end)
        gl.store(h_tag, history_tag(run_id, round_id))  # one store: never a new run id with an old round
        gl.store(n_tag, history_tag(0, round_id))  # the next run's slot, cleared ahead (see history.py): a
        gl.store(n_count, 0)  # consumer that still needed it sees a gap in run ids and raises its overrun flag
        gl.store(n_min, float("inf"))
    if TRACE:
        n_ev = mark(trace, n_ev, 9, 0, TRACE_CAP)
        trace_end(trace, n_ev)
    return n_ev

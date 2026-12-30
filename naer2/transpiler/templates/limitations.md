# What limits the fused kernel's further optimization

For whoever tries to make `fused.py` faster next: what bounds it, what any change has to respect, and what was tried
without gain. Timings are from the date given and only comparable within their own line; the current ones are in
STATUS.md.

## The limits

1. **Dependent round trips are the floor.** The kernel is chains of dependent memory loads and synchronization, hidden
   only by the lanes of a block and by the device switching between resident programs -- never by overlapping a
   program's own successive steps.
2. **Registers buy residency.** Holding more state per program cost more occupancy than it saved. What works is
   shorter lifetimes: a value read again where it is needed instead of held from start to end.
3. **No per-link traffic across lanes.** The one-hot receive and register tile extraction cost 4-8 barriers an entry;
   lanes comparing against the link's target need none. Only per-chunk work may communicate.
4. **Write locality, not atomics.** The pull's appends were bound by scattered writes; 16-byte records interleaved by
   cache line fixed it (`_rec`). Returning atomics on shared addresses are cheap -- if relaxed (below).
5. **Code size.** An unrolled walk was slower than the loop.

## Synchronization

- **Any decision across warps is a synchronization.** A reduction over a tile (`gl.max`, `gl.sum`) goes through shared
  memory with a barrier and costs about as much as an explicit one: the warps stop overlapping their waits. Decide
  from what every lane knows alone, or from values read alike after a barrier that exists anyway.
- **Atomics are `acq_rel` by default**, which on AMD puts a release fence, a barrier and an acquire fence around each,
  outside its mask -- paid even when no lane fires. In a hot loop: `sem="relaxed"`, where a later barrier or
  acquire-release atomic orders them (`_emit_delivered`, `_merge_if_last`).
- **Layout conversions are the hidden cost in Gluon:** a `convert_layout` between distributions goes through shared
  memory with a barrier. Replacing a few gathers with register work that needs conversions loses.
- **Gluon has no barrier-free way for one warp to wait for another.** `gl.atomic_poll` waits for the whole block; a
  scalar atomic is broadcast through shared memory with a barrier.
- **Masked loads in the hot loop are expensive** when most lanes use them, cheap when almost none does.
- **A dependent load per record doubles the round trips:** issue it with the loads it doesn't depend on.

## Lanes and warps

- **No more lanes than a group has neurons.** With G < 32 x warps a neuron's values live in several lanes (a replicated
  layout), and `_emit_spikes` then intermittently lost spikes (PD14 at G=64 with 4 warps: the history slot claimed,
  never written). Not pinned to one op; the cumsum over the replicated layout is the likeliest.
  `PopulationRuntime._warps` refuses it.
- **4 warps everywhere** (`runtime._warp_cap`). The 4090: 4 programs of 4 warps a multiprocessor, one wave for PD14; at
  8 warps 2, a second wave. The 780M is best at 4 too (~425 us a round, ~470 at 8). The RX 6600 was faster at 8 (~280
  against ~465) -- not in use now, kept as a point between the iGPU and the large GPUs: its loss until the warps are chosen per device. (2026-11-19 / 21)
- **The tail is per program, not per population.** All programs start together, each covering one group: the
  populations receiving the most links a group (PD14's I_4 and E_5) end the round. Half-size groups for those two
  even it out (`test/networks/PD14/net.py`: SMALL_GROUPS).

## Registers and occupancy

- **Every long program holds its slot the whole round**, so a round takes its waves x one program's time (BRUNEL.md, at
  scale). `tools/brunel_run.py` prints the programs resident and the round's.
- **Count residents with the driver** (cuOccupancyMaxActiveBlocksPerMultiprocessor), not a quotient: NVIDIA reserves
  1 KiB of shared memory a program (sm_80+). **AMD's driver counts half a WGP's shared memory**, 64 KiB of its 128 (two
  halves, a program within one; `tools/experiments/occupancy_lds.py`); `runtime._resident` counts both.
- **Stay at 128 registers or below at 4 warps**: on the 4090 that is 4 programs a multiprocessor, above it 3. Brunel
  takes 127-128 at every size, PD14 146 (its 349 programs fit at 3 a multiprocessor: 384).
- **ptxas allocates with slack, and its choice flips on small changes** (Brunel: 128 or ~160 for the same work). What
  causes it is worth finding (`tools/kernel_regs.py`: the live registers by source line; at calls to shared helpers
  nvdisasm counts every caller's, too many):
  - *Values held from a program's start to its end* -- read again after delivery instead.
  - *A scan or reduction inside a data-dependent loop*: the lanes may have diverged there, so ptxas adds a fallback
    block per shuffle and keeps more registers around it. The pull ordered its streams with a `while` of scans:
    161-163 registers allocated, 98 needed. One scan before (all streams start together), plain comparisons otherwise:
    127-128, Brunel 100k 711 -> ~480 us a round (2026-12-25).
- **What slack is left is taken back where it costs programs, never by spilling** (`compile_options`, sim/runtime.py):
  a kernel whose programs don't all fit at once, registers the limit, is compiled again for one more a multiprocessor
  (NVIDIA `maxnreg`, AMD `waves_per_eu`), taken if more do fit and it spills no more, repeated while it helps. A
  backstop: it can't remove real pressure. Brunel on the 780M: 112 registers, 9 a WGP; 10 would spill 21, so it stays.
- **Other knobs, not used**: `ptx_options="-minnctapersm N"` (an occupancy target; ignores shared memory, ignored with
  a register cap), `ptx_options="--register-usage-level L"` (0..10, default 5), `sched4reg=True`.

## Compile time (Triton)

- Grows superlinearly with the number of *structurally distinct* branches in one kernel, in the TTIR -> TTGIR lowering,
  not in LLVM (per-stage times: `triton.knobs.compilation.listener`). Every receive variant (D-6) is code in the walk.
- Forced unrolling (`tl.static_range`, `tl.sort` over a register tile) multiplies code size and compile time, and ran
  slower too.
- `tl.histogram` compiles to shared memory atomics; a one-hot compare-and-reduce to long cross-lane shuffles.

## Launches and graphs

- **Host-memory stores stall the other kernels.** A status written straight into pinned host memory by every program
  froze the programs still running for ~15-20 us. In captured windows it is in device memory, copied once a window.
- **A barrier kernel between rounds** makes a graph cheap to instantiate (194 -> 1 ms for 100 rounds: 9 + 9 edges a
  round, not 9 x 9). One before the first round too: its kernels as roots started up to ~2.6 ms late.
- **Fused rounds** save the launches' and the barrier's share, ~1-3 us of a PD14 round on the 4090. The cost: the most
  registers and shared memory any population needs, longer compiles.
- **A resize synchronizes before and after its work.** It runs while a round is being launched, and the round's streams
  wait only for what the current stream held when the round began: without the second sync their kernels read the new
  rings before the copies filled them (an illegal address in PD14's volley).

## Memory latency (RTX 4090, 2026-12-03, `tools/latency_probe.py`)

One dependent load at 2.6 GHz: L1 16 ns (42 cycles), L2 107-118 ns (~300), DRAM 149 ns (~390), DRAM with TLB misses
213 ns (~610); a dependent shared memory gather ~30 cycles. The topology lives in DRAM; the ring's arena and the
histories, tens of MiB, mostly in L2.

## Where a program's time goes

**Brunel**: the walk, by far. Its receive steps touch shared memory only and are bound by synchronization and by
imbalance (~45% of the lanes busy); then the count and place passes, the merge's searches across queues, and the
pull's directory chain, one after another per 128 spikes. No breakdown by time is kept here: the last one on the 4090
is older than the changes of 2026-12-25. To measure: `tools/trace_brunel.py --level=3 --intervals`.

**PD14**, an E_23 program, its kernel alone 14.3 us (2026-12-03; ~20 spikes, ~190 segments, ~200 links a round) --
a dozen dependent steps, nothing in a loop long enough to pipeline:

| chain | dependent steps | us |
|---|---|---|
| pull: headers | plan -> 64 pairs' headers | 2.0 (with the start) |
| pull: the spike block (one) | search -> node, time -> directory -> entries | 0.25 + 0.51 |
| pull: the append (~2 tiles) | segments' search -> bucket -> mean -> cell rank, grow -> block id -> store | 0.68 + 2 x 0.84 |
| slot records | block ids -> records | 0.43 (+0.31 to the first slot) |
| walk (one pass: few owners) | records -> targets + weights -> one-hot rank -> place; steps | 1.74 + 2 x 0.74 (+1.0 a second batch) |
| update + send; summary, state | -- | 1.78 + 0.75 |

## What helped, and must stay

- **First reads before everything else**: the run headers, the pull's per-pair plan values and every node attr loaded
  first thing in the program (`_pull_headers`), so their chains overlap: ~2.5 us of a PD14 round.
- **Packed tiles in the append**, one lane a (spike, segment) pair: the pull ~30% shorter on PD14.
- **The record carried along the walk** instead of searched per link, each warp on its own quarter of the batch: Brunel
  50k 465 -> 400 us a round on the 4090. For queues only; a slot can stage records without links, so it searches.
- **Steps without block-wide reductions**: each neuron takes its next entry, whatever its time.
- **Variants of one hook as one body**, their constants picked per link (D-6), and relaxed atomics in the emission:
  Brunel 50k 400 -> 358 us (both together).

## Tried, no gain

- **Prefetching and pipelining**: the append's next tile, the pull's next spike block, delivery's next chunk, the count
  pass's next chunk. Bound by their own work, not their loads' latency; mostly one or two iterations; and the
  registers cost more than it saved.
- **Wider column tiles** in the append (every spike's columns loaded, mostly empty); **balancing links within a packed
  tile** (a second scan and search cost what they save, by the numbers).
- **Segments split per wave**: x1.5 entries, +663 MB, multiplying the expensive part (`tools/experiments/wave_segments.py`).
- **An arrival-slot table in the pull**: the bucket-mean load it replaces is an L1 hit.
- **Pairwise ranks over a whole block** in the place pass (128 shared memory reads a lane) and over the pull's streams
  (166 spills on PD14).
- **One packed table for the tile setup** (doesn't compile in Gluon), or finding a lane's spike in registers (layout
  conversions).
- **Delivery record by record**: SPIKES.md.

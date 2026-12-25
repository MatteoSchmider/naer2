# What limits the fused kernel's further optimization

Findings from optimizing `fused.py` (PD14, G=256, Radeon 780M; RX 6600 for
comparison), kept here for whoever tries to make it faster next: what made
the failed attempts fail, and what any further change has to respect.

## The limits

1. **Registers are the latency budget.** The kernel is chains of
   dependent memory round trips, hidden by switching resident waves.
   Holding more state per program cost more occupancy than it saved: a
   chunk kept in registers (192 VGPRs), prefetching the next chunk (+11-14
   VGPRs), U=16. What did work: shortening lifetimes -- node state loaded
   after delivery when receive doesn't touch it (108 -> 75 VGPRs). Beyond
   ~10-12 programs per WGP the kernel no longer cares; forcing 16
   (waves_per_eu) spills.
2. **No per-link cross-lane traffic.** The one-hot receive and register
   tile extraction cost 4-8 barriers per entry; the scalar receive (lanes
   compare against the link's target) and the in-thread walk group need
   none. Only per-chunk work may communicate (it does: ~25 barriers per
   stream block, histogram / scans / gathers through LDS).
3. **Per-entry costs dominate.** The per-chunk chain is ~60% of the
   delivery's cycles, the walk ~22%, at 1.6 links per segment. Splitting
   segments finer (per wave: x1.5 entries, +663 MB) multiplies the
   expensive part.
4. **Code size.** An unrolled walk over a 256-link stream was slower than
   the loop.
5. **Write locality, not atomics.** The pull's appends were bound by
   scattered writes (16-byte records + cache-line interleaving across
   cells, `_rec`, fixed it); returning atomics on shared addresses are
   cheap.
6. **Program count.** Persistent programs finding their own work: flat
   between 4 and 16 per CU, worse beyond (fixed setup per program).
7. **The chains are the floor.** Delivery: 2-4 chunks per program, each ~2
   dependent global round trips + a barrier; the pull: ~5 dependent steps
   per tile, 1-2 tiles on the critical path.

## Tried and dropped (measured)

One-hot receive; a chunk kept in registers; next-chunk prefetch under the
walk; an unrolled walk; per-wave segments (estimated); an arrival-slot
table in the pull (the bucket-mean load is an L1 hit, the on-chip gather
isn't cheaper); chunked ring runs (sync on append, pointer chasing --
interleaving got the locality instead).

## Compile time (Triton, from the old templates; still applies)

- Compile time grows superlinearly with the number of *structurally
  distinct* branches in one kernel, in the TTIR -> TTGIR lowering, not in
  LLVM (`DISABLE_LLVM_OPT=1` barely changes it; per-stage times from
  `triton.knobs.compilation.listener`). Relevant for D-6's receive
  variants: every variant is code in the walk body.
- Forced unrolling (`tl.static_range`, `tl.sort`'s bitonic network over
  one register tile) multiplies code size and compile time, and ran slower
  too (instruction fetch); real loops instead.
- `tl.histogram` compiles to LDS atomics (`ds_add_u32`); a one-hot
  compare-and-reduce over a tile compiles to long cross-lane shuffle
  chains -- categorically different code.

## Synchronization (from the ring arenas, 2026-11-18)

- **Any decision across warps is a synchronization.** A reduction over a
  tile (`gl.max`, `gl.sum` of a tensor spread over warps) goes through LDS
  with a barrier, and costs about as much as an explicit `gl.barrier()` --
  not because of the instruction, but because the warps stop overlapping
  their memory waits. A per-tile "does anyone need X" check cost ~2.5
  Mcycles of a ~27 Mcycle PD14 round, as much as the barrier it guarded.
  Decide from what every lane knows alone (here: the claim's atomic returns
  the cell's block count with the count), or from values every warp reads
  alike after a barrier that exists anyway.
- **Gluon has no barrier-free way for one warp to wait for another.**
  `gl.atomic_poll` waits for the whole block ("the block waits for all polls
  to finish": a barrier after its loop; with acquire/release one before the
  store too), and a scalar atomic is performed by one thread and broadcast
  through LDS with a barrier -- so a hand-written `while` on
  `gl.atomic_load` has barriers inside its loop. Only inline assembly could
  spin per wave.
- **Masked loads in the hot loop are expensive** when most lanes use them
  (a branch, and the memory waits fall back to waiting for everything); a
  load almost no lane needs, masked off, is cheap (the arenas' table reads
  past a run's reserve).
- **A dependent load per record doubles the round trips:** issue it with
  the loads it doesn't depend on (the arenas' block ids with the link
  targets), or avoid it (fixed reserved blocks: arithmetic addresses).

## Replicated layouts (2026-11-19)

- **No more lanes than a group has neurons.** With G < 32 x warps every
  neuron's values live in several lanes (a replicated layout). PD14 at G=64
  with 4 warps then intermittently lost spikes in `_emit_spikes`: a
  program claimed its place in the history (the count atomic) but none of
  its lanes stored -- its firing lane saw a different position or base than
  the one claimed -- so the slot kept an older run's entry there (found as
  the uniform contract's flag: a consumer took a spike below its
  watermark). Timing-dependent (more often with the host ahead and the
  populations' kernels overlapping), never with 2 warps (8 of 8 runs clean,
  against about 1 in 2 with 4); barriers around the count atomic didn't
  help. Not pinned to one op -- the cumsum over the replicated layout
  (shared memory a replica may read before its owner wrote it) is the
  likeliest. `PopulationRuntime._warps` derives the warps from the group
  size (one lane per neuron, up to 8 warps) and refuses more.
- **Fewer lanes than neurons costs as much.** PD14 on the RX 6600, quiet:
  G=256 at 4 warps (2 neurons per lane) ~465 us a round, GPU-bound; at 8
  warps ~280, host-bound -- each lane's neurons are serial, and half the
  waves hide the memory round trips (limit 1). G=512 at 16 warps ~620:
  1024-thread programs, fewer resident per CU. Device-dependent: the 780M
  (12 CUs) at G=256 is best at 4 warps (~425 us, ~470 at 8). Now 4 warps
  everywhere (`runtime._warp_cap`; see below: the 4090 in graph mode),
  until the warps are chosen per device.

## The RTX 4090 (2026-11-19, PD14 quiet, G=256)

Traced per program (`tools/pd14_phases.py`; kernels: `tools/pd14_kernels.py`): pull ~8-11 us, delivery 3-6,
update + send ~1.3, ~3 us per kernel of launch and scheduling (T, no inputs: 3 us a program, 6.3 a kernel).

- **The append's tiles were the pull's cost** -- ~1 us of dependent steps each (segments, mean, claim,
  targets, store), and a block of 32 spikes took one tile per 4 of its spikes' segments: up to ~20 a spike
  (a segment per delay bucket, mostly 1-2 links), so 5 tiles for ~200 segments. Packing the block's
  (spike, segment) pairs densely, one lane each (`_append_links`), cut the pull ~30% (I_4 10.4 -> 7.2 us,
  the kernels' sum 187 -> 164 us). Wider column tiles (MSEG 8 / 16) were slower: every spike's columns
  loaded and claimed, mostly empty.
- **The fix-up's log moves, one pass over all slots** (a scan, a binary search per lane, instead of two
  reductions per slot for ~80 slots): the tail of growing runs, slowest programs 36-40 -> 28-30 us.
- **Tried, no gain:** software-pipelining the append's link loop (prefetching the next four links' loads:
  hardly more than one link iteration a tile -- with packed tiles ~2.1 on average, still no gain: an
  iteration is bound by its own work, not its loads' latency); prefetching delivery's next stream block
  during the walk (slightly slower: little to overlap with a short walk, more work); four 32-bit record
  stores instead of the converted 128-bit one (within noise).
- **Delivery's walk split by target warp** (a stable partition of each staged block, each warp walking its
  own list): a full block 2.3 -> 2.05 us, a 22-link one 0.2 -> 1.37 us -- the partition (a one-hot
  cumsum, four scatters, a barrier, reductions) costs ~1.2 us a block, the old walk ~9 ns a link, and most
  quiet blocks are short. Delivery is bound by its fixed per-block costs, not the walk.
- **Not tried, by the numbers:** balancing links within a packed tile -- link iterations per tile 1: 25%,
  2: 50%, 3: 17%, 4-6: 8% (~2.1 on average); a second scan and search per tile (~0.8 us, like the tile
  setup) to save ~1.1 iterations of ~0.35 us.
- **The tile setup** (0.77 us: the lane's spike by a 5-step binary search over LDS, then 8 per-spike LDS
  gathers): one packed [8, SPK] table read with one gather didn't compile (Gluon: a 2-D shared gather along
  axis 1 asserts in LinearLayout; rows of a 2-D shared buffer by .index fail on rank); counting the
  spike's first pair in registers ([T, SPK] compares) was slower (0.94 us) -- the layout conversions into
  and out of the [T, SPK] layout go through LDS with barriers, dearer than the gathers.
- **One header chain** (the per-connection last-read / overrun reductions from the per-(connection, slot)
  header loads, not a second plan -> history -> tag chain): ~2% on the pull -- the two chains had been
  issued together already.
- **Layout conversions are the hidden cost in Gluon:** a `convert_layout` between distributions goes
  through LDS with a barrier; replacing a few LDS gathers with register work that needs conversions loses.
- **Measuring GPU busy time:** `tools/pd14_busy.py` (the trace's per-program wall clock, per-round trace
  slices, free-running). RTX 4090, G=256: 105 us busy a round, no overlap between kernels, the longest
  15 us (23 max) -- while the profiler's kernel times are ~25 us: ~10 us a kernel outside the programs.

## Captured windows on the RTX 4090 (2026-11-21, PD14 quiet, G=256)

A round replayed from a captured graph (`naer2/graph.py`): all 9 populations' kernels launched at once, so
what limits a round is the slowest of its ~309 programs running side by side, not launches. Tools:
`tools/pd14_graph_gpu.py` (the replay's GPU time; `--trace`, `--slowest`), `tools/pd14_phases.py --graph`
(phases and steps in one-round graphs; level 3 `--dissect`), `tools/pd14_tail.py`, `tools/pd14_occupancy.py`
(`--targets`), `tools/graph_overhead.py`.

- **Host-memory stores stall the other kernels.** The run status written straight into pinned host memory
  by every program (zero-copy): a kernel finishing with those stores outstanding froze the programs of the
  kernels still running for ~15-20 us, in nearly every round (alone, on one stream: none). The status in
  device memory, copied to the host once per window (the graph's last node): a round's GPU time 65 -> 40 us.
  Stepped runs and planned windows still store theirs zero-copy (and read their entries from host memory): both
  are host-bound, and stepping is for debugging and correctness work, not speed. Device slots tried
  (2026-11-29/30, reverted): PD14's kernels 14 -> 10 us stepped, 30 -> 19 a planned round, but a copy per
  run (~3.5 us of host each, `torch._foreach_copy_` no cheaper) took a stepped round 385 -> 600-750 us wall.
  Only on a starved link (a gen 1 x1 instance, 0.21 GB/s) does zero-copy hurt badly: ~400 us a kernel.
- **Occupancy: 4 warps.** At 8 warps registers (~112-128) allow 2 programs an SM, a round's 309 need 155 SMs
  of 128: a second wave. At 4 warps 4 fit (512 slots): one wave, 40 -> ~29 us. Beyond that registers don't
  matter (a cap of 96 or 80: within noise, 80 spills); G=128 everywhere (615 programs) or G=512: no better.
- **The fused kernel sits at the 4090's register cliff.** Fused, PD14's round is one kernel of 349 programs at 168
  registers a thread (4 warps, no spills; 2026-11-29) -- the most that keeps 3 programs an SM (65536 / (3 x
  128), in steps of 8): 384 resident, one wave. At 176: 2 an SM, 256 resident, a second wave -- a round ~2x.
  The driver's count: cuOccupancyMaxActiveBlocksPerMultiprocessor on the fused kernel's function. (Specific
  to this GPU and network; other devices' budgets differ.)
- **The round's shape costs ~4 us** (9 kernels + the barrier kernel between rounds, against ~1.3 for one
  kernel of all programs: `tools/graph_overhead.py`, programs busy a fixed time) -- fusing the populations
  into one kernel would buy ~3 us. A barrier kernel between rounds makes the graph cheap to instantiate
  (194 -> 1 ms for 100 rounds: 9 + 9 edges a round, not 9 x 9); one before the first round, too (its kernels
  as roots started up to ~2.6 ms late).
- **The tail is per program, not per population.** All programs start together; each covers one group, so a
  big population isn't late, it has more programs. A program costs ~10-12 us fixed plus ~17 ns per link it
  receives: the populations receiving most per group (I_4 ~520 links, E_5 ~440, against ~300-350) end the
  round. Smaller groups (G=128) or 8 warps for just those: ~1 us at best -- the fixed part stays.
- **Stepped runs read their entry from host memory** (the direct schedule): 1-5 us of every program's
  start, growing with the population's programs (uncached PCIe reads, each program its own); in a captured
  window the entries are in device memory (~1.1 us to the run headers, flat). Same-address loads from many
  programs at once cost nothing extra (`tools/same_line_loads.py`: 128 programs, one chain or one each).
- **The walk split by target warp** (`_stage_records`' stable partition, `_walk`: each warp its own neurons'
  links, U a read): staging +0.5 us a stream block (one scan over a one-hot [STREAM, warps] tile, the
  scatters, a barrier), the walk 2.7 -> 1.3 us; a round 28.8 -> ~27 us. At 8 warps (2026-11-19, launched one
  by one) it hadn't paid: the walk is now the tail's load-dependent part, and the partition's LDS work
  hides behind other programs. The 780M (throughput-bound) is ~5-8% slower with it (stream 128: the same).
- **Tried, no gain:** one compare per thread for its SPT neurons (`lane & ~(SPT-1) == t & ~(SPT-1)`: the
  compiler keeps a compare per element and adds the masks); dropping `& mask` in the walk (padding is -1);
  only program 0 storing the shared last-read words.
- **Fixed parts per program** (one-round graphs, median): header chain ~1.6-2.7 us, a spike block 0.4-0.8 +
  ~1.9 a tile (1-2 tiles), fix-up ~0.8-1.7 (mostly the epilogue before its barrier; the growth branch runs
  in <15% of programs), delivery setup ~0.4, freeing a slot's blocks 0.2-0.4, update + send ~1.3.
- **The pull's first reads before everything else** (`_pull_headers`: both parities' last-read ids, the
  histories' addresses, the run headers -- none of it depends on the run's entry): the chain to the headers
  issued with the entry's and the gate's loads, 4 dependent steps -> 2; the header chain ~2.3-2.7 -> ~1.4-2.0
  us, a round ~1 us faster (A/B, 3 pairs). The ring header's offsets hoisted too: no gain (never on the path).
- **E-groups by their distinct emission times** (the least e after the last, one reduction a group) instead
  of a loop over every fresh run with two reductions each, and no all-pairs rank for the batched pull: the
  epilogue before the fix-up's barrier 0.5-1.3 -> ~0.15 us (E_6, I_6: 9 connections, the most fresh runs);
  a round ~0.3 us (6 pairs, within single-run noise).
- **The node state loaded first thing** (every attr, the receive's and update's alike, with the pull's first
  reads): update + send 1.37 -> 1.10 us in every population; a round ~0.35 us (6 pairs, 4 faster; within
  single-run noise -- the 780M too noisy to tell). Registers 120 -> 124, spills 12 -> 2 bytes.
- **Pipelining the pull's spike blocks** (the next block's spikes -- binary search, nodes, times -- loaded
  before this block's segments and appends): no gain alone, and slower with the early node state (most
  programs have one block in quiet rounds; with two, the block's own work bounds it, as the link loop's).
- **The batched pull's per-pair plan values first thing too** (each pair's topology and directory addresses
  and counts, its link targets' address: `_pull_headers`, TABLES): a round ~1.2 us faster (3 pairs, all);
  the header chain ~1.5-1.8 us.
- **Pipelining the append's tiles** (the next tile's spikes and segments loaded before this tile's claim,
  targets and stores): each tile slower (1.94 -> 2.24 us: spills at the compiler's ~128-register default),
  a round ~0.4 us slower; with a 168-register cap (`maxnreg`: no spills, 127-148 used) still no gain -- and
  the cap alone none either.
- **Fused rounds** (`naer2/fusion.py`, `Network.fuse_rounds`, the default since 2026-11-28): a round's 9 populations as one
  kernel (each population's generated body, `fused_template.py: fused_run`, dispatched on the program id),
  bitwise the unfused runs' results (`test/test_fusion.py`). The 4090: the replay's GPU time ~25.8 -> ~25.0
  us a round (3 pairs, all), less than the synthetic ~3 us (`tools/graph_overhead.py`); in the trace a fused
  round spans 21.9 us at the median (the kernel 21.6, 0.32 us to the next round's), against 23.3 unfused --
  the window's mean above it is its slower rounds (p90 27.4) and the graph's start. The fused kernel: ~8 s
  to compile, 168 registers (each population's own: <= 123) -- 3 programs an SM, still one wave; capped at
  128 (4 an SM): no different.

## The chains of dependent loads (RTX 4090, 2026-12-03)

How measured: `tools/latency_probe.py` (a one-program pointer chase, 128-byte strides) for the latencies by level;
`tools/trace_brunel.py --level=3 --intervals` and `tools/trace_round.py 256 --level 3 --intervals` for each chain
in the kernel (every pair of consecutive stamps: how often a program passes it, how long each time). A stamped
interval is a program's wall time: it includes the cycles the SM gave its other programs (4 an SM), so it is the
chain's latency as the program sees it, its own latency at most. Bytes from the code (sectors of 32 B where
lanes share them). Throughput: bytes / measured latency, per program.

Latency of one load, by where its data lives (SM clock 2.6 GHz): L1 16 ns (42 cycles), L2 107-118 ns (~300),
DRAM 149 ns (~390; a 256 MiB buffer, part of it still in the 72 MiB L2), DRAM + TLB misses 213 ns (~610).
Shared memory (LDS): ~30 cycles a dependent gather. Where Brunel's data lives: topology (targets, weights,
directory) 5 B a link -- 2.3 GiB at 50k, DRAM; the ring's arena and block tables, the histories -- tens of MiB,
mostly L2.

**Brunel 50k, an E program, a round of 537 us** (all E and I programs alike; 100k: the same chains, ~20% more
instances each):

| chain | dependent steps | bytes an instance | instances a round | us each (measured / pure latency) | us a round | per program | hidden how |
|---|---|---|---|---|---|---|---|
| pull: headers | plan words -> each run's header (tag, count, window end, earliest e) -> merged count | ~1.3 KB (16 pairs) | 1 | 2.8 (with the program's start) / ~0.4 | 2.8 | 0.5 GB/s | issued first thing (`_pull_headers`), with the run's entry and the node state's loads |
| pull: a spike block | stream search (4 LDS) -> node, time (L2) -> directory word + offset (DRAM) -> 2 entries (DRAM) | 4.4 KB (122 spikes x 36 B) | 10.4 | 1.6 / ~0.6 | 16.6 | 2.7 GB/s | 122 spikes a lane each (one round trip for all); blocks one after another (pipelining tried: no gain) |
| pull: the append | cell rank (LDS, 2 barriers) -> grow check (a block-wide max) -> block id (L1/L2) -> record store | 2.4 KB (4 B + 16 B stored a record) | 10.4 | 1.1 / ~0.15 | 11.2 | -- | none: mostly synchronization |
| merge: arrivals | each queue's candidates' block ids (L1/L2) -> their time words (L2) -> LDS, barrier | 6 KB (3 x 256 x 8 B) | 7.1 | 0.69 / ~0.25 | 5.5 | 8.9 GB/s | the 3 queues unrolled: independent, overlapped |
| merge: records | block ids again (L1) -> 16 B records (L1: the arrivals' lines) -> binary searches across queues (2 x 8 LDS) -> scatter | 15 KB, mostly L1 | 7.1 | 2.1 / ~0.4 | 14.7 | 7 GB/s | as above; the LDS searches the cost |
| walk: count pass | per chunk of 128 links, 15 one after another: record by search (8 LDS) -> link's target word (DRAM) -> LDS atomic | ~3.6 KB of target sectors (1,880 links x 1 B, ~75 records) | 17.4 | 6.3 (0.42 a chunk) / ~0.33 a chunk | 108 | 0.57 GB/s | 128 links a chunk at once; chunks not overlapped |
| walk: place pass | per chunk: the same search -> target again (L1) + weight (DRAM, 4 B a link) -> stable rank (`_rank_equal`: 2 barriers) -> scatter -> 2 barriers | 7.5 KB of weights + the targets again | 17.4 | 10.4 (0.69 a chunk) / ~0.35 a chunk | 180 | 0.72 GB/s | as the count pass |
| walk: steps | LDS only: each neuron's next entry (weight; time through its record) -> per time a block-wide max (a barrier) -> receive (exp) -> send (emission atomics) | -- (no global loads) | 17.4 (16 steps each) | 9.3 (0.58 a step) | 162 | -- | none needed: synchronization-bound |
| queue release, update + send, close | block table -> free stack; state | small | 1 | 0.9 + 3.1 + ~0.3 | 4.3 | -- | -- |

In all, ~470 KB a program and round (~40% of it L1 hits: the merge's records, the place pass's targets), x 197
long programs: ~170 GB/s against the 4090's ~1 TB/s -- the round is bound by latency and synchronization, not by
bandwidth. 84% of a program is the walk; of that, 35% the steps (no memory at all), 40% the place pass, 25% the
count pass. Every chain is one round trip deep per step and as wide as a block's lanes (128): memory-level
parallelism comes from the lanes and from the SM's other programs, never from overlapping a program's own
successive round trips.

**PD14, an E_23 program (the largest population), its kernel alone 14.3 us** (one wave; per program ~20 spikes,
~190 segments, ~200 links a round):

| chain | dependent steps | us (measured) | hidden how |
|---|---|---|---|
| pull: headers | plan -> 64 pairs' headers | 2.0 (with the start) | issued first thing |
| pull: the spike block (one) | search -> node, time -> directory -> entries | 0.25 + 0.51 | 20 spikes, one round trip |
| pull: the append (~2 tiles) | segments' search (LDS) -> bucket -> mean (L1) -> cell rank, grow -> block id -> store | 0.68 + 2 x (0.03 + 0.62 + 0.19) | none |
| slot records | block ids -> records (L2) | 0.43 (+0.31 to the first slot) | -- |
| walk (one pass: few owners) | records -> targets + weights (DRAM) -> one-hot rank -> place; steps | 1.74 + 2 x 0.74 (+1.0 a second batch) | the block's 128 lanes |
| update + send; summary, state | -- | 1.78 + 0.75 | -- |

**The walk's steps without block-wide reductions** (2026-12-03): a step receives each neuron's next entry (one
input a neuron), its send for the neurons whose next entry is later -- the old per-time `while gl.max(hit)` (a
reduction a received input) gone, and the emission's per-call sum and min (`_emit_delivered`: per-lane masked
atomics now). Same order, the same spikes. Steps 9.3 -> 6.2 us a batch (162 -> 108 us a round, Brunel 50k);
GPU a round 50k ~537 -> ~481, 100k ~665 -> ~590 (`tools/brunel_run.py`'s wall at 100k is bimodal, ~670 or
~1070 us a round, from its timed pass's 2 ring resizes -- host time, not the kernel's).

**The place pass, per-warp quarters** (2026-12-03): each warp places a contiguous quarter of the batch -- counts
per (quarter, owner), a cursor each, a link's place its cursor + its rank in its warp: a barrier a chunk instead
of four; the next chunk's loads issued first. Rank 0.36 -> 0.21 us a chunk. A pairwise rank instead (every
lane against the chunk's 128 keys, broadcast reads): 0.85, dropped. Pipelining the count pass the same way: no
gain -- its chunk is bound by the record search, not the target load.

**Tried, set aside: a per-batch record table** (2026-12-03). The record search (8 dependent LDS gathers a link,
then 3 more for its record's fields) is ~40% of the count pass and runs again in the place pass. Searched once
per batch instead -- 4 chunks' searches at once a thread, a byte a link in a 2 KiB table both passes read: Brunel
GPU a round 10k 298 -> 257, 50k 447 -> 433, 100k 569 -> 538 us. Costs: 23.7 KiB shared (4 an SM barely fits);
registers -- all 16 chunks' searches at once held ~60 more at the batch's start (163 a thread, 3 an SM at 100k),
4 at once kept 128; PD14 +0.8 us a round (its few-owner walk unpacks each link once: the table only adds a fill
and a barrier -- the two-pass path alone would avoid that, untested). Left out for its occupancy risk.

PD14's program is a dozen dependent steps end to end, ~0.5-2 us each, nothing in a loop long enough to
pipeline.

## Occupancy and the register allocator (Brunel on the RTX 4090, 2026-12-02)

- **Every long program holds its slot the whole round**, so a round takes its waves x one program's time: Brunel's
  E and I programs against the programs resident at once (`tools/brunel_run.py` prints both, the driver's
  count). A step in the size curve is a wave more (BRUNEL.md, Brunel at scale).
- **Shared memory: the driver reserves 1 KiB per program** (sm_80+). 3 x 32.7 KiB "fit" 100 KiB by the sizes
  alone; 3 x 33.7 don't -- 2 an SM. Count with cuOccupancyMaxActiveBlocksPerMultiprocessor, not a quotient.
  Brunel's delivery: 32.7 -> 22.7 KiB (the merge's candidates and the walk's rank counts in one buffer; an
  owner-list entry's record as a byte, its time read through the record).
- **ptxas allocates with slack, and its choice is per variant.** Brunel's kernel: at most 123 registers live
  (`tools/kernel_regs.py`: nvdisasm's life ranges by source line), 150 allocated -- 3 programs an SM. The
  pressure was values held from a program's start to its end (the run's entry, its status slot, history and
  ring pointers derived from them: CSE keeps one copy live throughout); the run's entry re-read after delivery
  and at the close took the peak to 106, and ptxas then chose 128 by itself (4 an SM, a few cold spills) --
  Brunel 100k / 120k 1205 / 1304 -> 748 / 795 us a round. At 10k the same code compiles to 145 (3 an SM).
- **Lifting the compiler's choice, if it regresses** (only the last used, see below; each a knob on a bad allocation, not a
  property of the kernel -- specific to the device, the network and the compiler version):
  - `ptx_options="-minnctapersm N"`: an occupancy target (at least N programs an SM), ptxas sizing its
    registers to it -- NVIDIA's counterpart of the `waves_per_eu` hint naer2 passes on AMD. Ignored with
    `-maxrregcount`; shared memory not counted by it.
  - `ptx_options="--register-usage-level L"` (0..10, default 5): lower trades register-hungry optimizations
    for fewer registers; no limit set.
  - `sched4reg=True` (Triton's NVIDIA option): LLVM schedules the PTX for register pressure before ptxas,
    which reschedules itself -- the effect on the final count uncertain.
  - `maxnreg` (`PopulationRuntime.maxnreg`): a hard cap -- for probing only (a cap of 128 before the re-read: 4
    an SM, 8-10 cold spills, 3-5% faster even at 3 an SM; the spills' places by `kernel_regs.py --maxnreg`).
- **No scan or reduction inside a data-dependent loop** (2026-12-25): the lanes may have diverged there, so ptxas
  adds a fallback block per shuffle and keeps more registers around it. Brunel's pull ordered its streams with a
  `while` of scans: 153-163 registers allocated, 98 needed on the main path; one scan before (all streams start
  together), a loop of plain comparisons otherwise: 127-128 at 10k, 50k and 100k. 100k: 711 -> ~480 us a round.
- **The slack is taken back where it costs programs, never by spilling** (`compile_options`, sim/runtime.py), on
  both backends and for the device at hand: a kernel whose programs don't all fit at once, registers the limit, is
  compiled again for one more a multiprocessor (NVIDIA `maxnreg`, AMD `waves_per_eu`), taken if more do fit and it
  spills no more, repeated while it helps. The old pull with it on the 4090: 163 -> 128, 484 us at 100k. Brunel on
  the 780M: 112 registers, 9 a WGP; 10 need 96 and spill 21, so it stays. A backstop: stay below 128 (4 warps) by
  the code itself -- the retry can't remove real pressure.
- **AMD's driver counts half a WGP's LDS**: 64 KiB in the device properties and the occupancy query, 128 KiB there
  (two halves, a program within one; `tools/experiments/occupancy_lds.py`) -- `_resident` counts both.

## Streams around a resize, reproducibility (2026-11-22)

- **A resize synchronizes after its work too.** It runs while a round is being launched (a run's judging asks
  for it), and the round's populations' streams wait only for what the current stream held when the round began
  (`Executor.concurrently`'s one event): without the second sync their kernels read the new rings before the
  resize's copies filled them -- free stacks of zeros, two slots in one block, staging reading a mixed record, an
  illegal address in PD14's volley (3/6-6/8 runs on the 4090). Everything that synchronized near a resize hid it
  (the caching allocator off, a host-side invariant check, the device-side arena check's rebuild -- that check,
  every block popped and freed counted on the device, removed 2026-11-30: kernel complexity; in git history).
- **Reproducibility**: delivery order within a slot follows the pull's LDS atomic claims, so two runs can sum a
  neuron's inputs in a different order (last bits). In practice the runs are reproducible (planned windows:
  bitwise, 3 of 3; PD14 stayed spike-for-spike identical across two paths for 8000 rounds). A guaranteed order
  isn't cheap: a tile's 128 lanes claim ~20-50 different slots (a segment per delay bucket, ~3-6 lanes a slot),
  so aggregating the claims per slot needs a pass per distinct slot, and claiming warp by warp ~4 barriers a
  tile -- more than the claim costs now (~0.3 us a tile).

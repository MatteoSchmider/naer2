# naer2 — status and open points

Every population runs one fused Gluon kernel per run (pull intake, delivery, update, send, emission),
generated from its hooks (`naer2/transpiler/templates/fused.py` the fixed template -- what limits optimizing it
further: `limitations.md` next to it -- and `fused_template.py` its generator). The host side (`naer2/sim/`): the
scheduler plans who runs when (horizons, rounds), the executor launches it -- `Network.step` runs windows
replayed from captured device graphs in pieces (`naer2/schedule.py`, `naer2/graph.py`), every round's populations
fused into one kernel by default (`naer2/fusion.py`, one per warps class), a clock-only network's windows extrapolated
(`naer2/periodic.py`); each population's runtime holds its state, emission history (`naer2/history.py`), ring
(`naer2/ring.py`: per group an arena of blocks) and plan of incoming `SimulationTopology`s, its ledger judges the
runs' statuses, its sizer follows their need, the device's recovery reruns a stopped run. `Network` is the
facade. PD14 (`test/networks/PD14/net.py`): rates within a few percent of the published model, 19.7 us GPU / 20.0
wall per 0.1 ms round warm on the RTX 4090 -- a real-time factor of 0.20 (`tools/pd14_bench.py`, 2026-12-05);
Brunel A (`test/networks/Brunel/`): GPU per 1.5 ms round 276 / 454 / 586 / 647 us at 10k / 50k / 100k / 120k,
latency- and synchronization-bound (~20% of the 4090's DRAM bandwidth; BRUNEL.md, limitations.md: the chains).

Run everything with `python -m pytest` (unit + test; the 8 `test_gap_*` fail by design). Open gaps are those
tests and `# GAP (...)` comments in the code (`grep -rn "GAP (" naer2`); known limitations are
`# LIMITATION (...)` comments and `naer2/transpiler/templates/limitations.md`; D-n are the decisions below.
PLAN.md has the order of the larger work.

Open points, ordered around refactor B (the front end and model structures: PLAN.md), 2026-12-04. Before it: what
is independent of the front end (small, long open), and the features whose implementation decides how the
refactor looks around them. With it: what reshapes the structures it touches. After it: what gets considerably
easier on the new structure. Sizes: **S** hours, **M** a day or two, **L** a project of its own.

## 1. Now -- small, long open, independent of the front end

- **[S] Planning and execution in one pass**: a captured or planned window walks its rounds twice (plan(), then
  the entries: Schedule); one pass could do both. Brunel 10k, windows of 100 rounds (2026-12-04): plan() 47.7 us
  a round, the Schedule 16.5 -- 64 us of host a round, hidden under the GPU's 276 (the next window is planned
  while one runs). Matters only where a round's GPU time is shorter: one pass would spare part of the 16.5, the
  scheduler's own 48 the larger share (clock-only networks extrapolate instead: naer2/periodic.py).
- **[S] Empty source runs needn't be read**: the consumer's overrun check counts any gap in run ids; a run's
  header naming its source's previous run with spikes would let a gap of empty runs pass, and spare the intake
  runs for them (`Scheduler.take`) -- a detail, for event-driven networks with mostly silent sources.
- **[x] step() the only path** (2026-12-05): step(dt) runs the rounds starting in [T, T + dt) in captured windows of 128
  rounds on a fixed grid, run in pieces (2026-12-05: Executor.advance; a piece's rounds in counted blocks of 2^j
  from the window's round counter, fused.py _entry_index; test_step.py). PD14 script (tools/step_script.py):
  0.70 s vs 1.90 s for windows per step; loops of 1 / 5 / 25 / 250 rounds a step at 31 / 22.5 / 22.8 / 21.5 us a
  round. The special cases it handles (the host-stepped path run_stepped() removed 2026-12-05):
  - host state mid-window: a window's plan is committed as it starts, so network.t, a runtime's run_id and
    the scheduler's states are at its end while the device is at the piece's (network.time is where it
    stands) -- what reads them (a history by run id, test_brunel_gpu's _run; the scheduler tests) needs the
    device's position instead
  - a network changed mid-window raises (a population merged in); finishing first is the user's
  - a state attr assigned mid-window: the pending runs settled first (a drain: a rerun must read the values its
    launch read), then copied into the runtime's tensor (the window's graphs hold its address) -- a script
    assigning between every step pays a drain each (Population.__setattr__)
  - without CUDA: raises (the windows are device graphs)
  - a step's windows of 128 rounds -- the shortest scripts pay their capture (~75 ms PD14, both turns, 16 blocks)
  The order (2026-12-05): (1) run_graph moved into step(rounds=n) -- done; the device's position:
  Network.position / runs_made; (2) run_planned removed (step raises without CUDA) -- done; (3) run_stepped and the
  stepping scheduler removed, their tests on step() (run counts derived, run ids read via position) -- done;
  (4) Population.run removed, its tests (test_population_fused_gpu, test_early_return_gpu) on small networks
  driven by step() -- done; PopulationRuntime.run stays (2026-12-05, the user's call): the runtime-level
  kernel tests (hand-built runtimes, reference kernels: test_fused_gpu, test_fused_generated_gpu, ...) and the
  PD14 harness (tools/pd14_setup.py and the tools on it) run runtimes directly.
- **[x] A network whose groups' warps differ can't fuse its rounds** (2026-12-05): FusedRound raised (one
  launch, one block size) -- e.g. a 512-neuron group size next to the default 32, so step() failed. Now fused
  per class (naer2/fusion.py FusedRounds: warps and compile options alike), a class of one its own kernel, a
  round one launch per class it runs whole (test_fusion::test_populations_of_different_warps_fuse_per_class).
- **[x] A connection added once runtimes exist isn't picked up** (2026-12-05): a connection into a population
  whose runtime exists, or a delay or edge attr set on one, was ignored without a word (its kernel bakes a
  homogeneous delay and constant edge attrs in, its ring and device topologies are built once). Now it raises
  (naer2/connection.py `_check_not_running`; test_step.py). Reconnecting instead -- the consumer's kernel,
  ring and plan rebuilt, what its ring holds carried over, the windows captured anew -- would be an [L] of its
  own, worth it only with a use for networks growing while they run.

## 2. Before refactor B -- features whose implementation shapes it

- **[M each] D-6, D-7** (each a failing test until closed, checking the behaviour end to end):
  - `test_fused_generated_gpu::test_gap_receive_variants_per_connection` -- D-6, per-connection receive code.
    Its design (below) predates the walk over owner lists: a step's lanes now hold different links, so a variant
    is selected per lane (each variant present run masked to its lanes), no longer a scalar branch per link.
  - `test_gap_several_per_link_attrs` -- D-7, several per-link attrs (one block per link; the walk's owner
    lists stage one weight a link today -- each further attr an owner-list buffer, shared memory at the
    4-programs-an-SM edge on the 4090).
  They decide how per-connection code and per-link attributes are laid out (plan numbering, the fabric's attr
  blocks): the refactor should know those shapes.
- **[M] Scalar weights** (a connection's weight one value): today every weight is a per-link tensor -- Brunel's
  too (J, -g J: `torch.full`), ~4 B a link on the device, and the walk's place pass loads it per link (the largest
  share of a link's bytes, its only DRAM leg besides the target: limitations.md, the chains). A constant edge attr
  is baked into the receive code (`_receive_variant`'s constants), so connections with different constants are
  different receive variants -- D-6, a gap. Instead: a per-connection value in the plan (read by its record's
  connection), no per-link array, the same receive code for every connection -- with D-6 and D-7, the third
  shape of an edge attr (per link, per connection, in the code). What NEST and GeNN use for Brunel and PD14.

## 3. With refactor B

- **[L] Refactor B** (front end, model structures): `Population` is a god class (shape and config, dynamic attrs,
  the ring and delivery configuration, kernel generation and cache, device placement); `Topology` as plain
  tensors (regions and positions lighter -- doubtful there); edges, nodes, patterns, updates, receives, kernel,
  fabric each a file -- packaged more tightly. (The runtime keeps its buffers and its running in one class: a
  buffer structure apart would move ~90 outside reads -- revisit with it.)
- **[M] The pattern interface**, designed with it: one interface, batched -- `pattern(rows, source_region,
  target_region, rng) -> (counts, flat indices)` for a batch of rows (per source; `rows = "target"` where a
  pattern is per target, e.g. a fixed in-degree: the builder turns it around, a count and a scatter), `rng`
  counter-based by row (a row's links whatever the batching or device); today's per-position patterns looped
  over as the fallback. What the build-time work below runs on.

## 4. After refactor B -- easier on the new structure

- **[L] Build time** (PLAN.md, phase 1's baseline): Brunel 100k takes ~60 s to build its topologies and ~14 s
  more to its first window (120k: 87 + 18 s, the host at 25.8 GiB of the instance's 27: the largest that builds;
  2026-12-02); it should take a few seconds. The host keeps ~3.5 B a link past the first step (0.4 once
  malloc_trim'd: the rest is the allocator's), the canonical topologies (int32 targets, 4 B a link: the device's
  are already a byte or two) until it -- each build phase keeps its result only (2026-11-30). Left: the topology
  build -- a pattern called per source from Python (Brunel 100k: 36 s), a pattern drawing a whole connection at
  once (Brunel's fixed in-degree: its sort, ~20 B per link of its largest connection at the host's peak). With
  the batched patterns (section 3): batch size and device the builder's (bounded memory, built on the GPU the
  same way); the canonical topology chunked by source ranges (the simulation build is already). PD14's first
  captured window ~10 s (the fused compile).
- **[M each] Edge hooks and the rest of the gaps**, on the new structure:
  - `test_gap_edge_forward` -- edge forward on link lanes while staging, with D-8 documented in the code;
    `random.*` there must draw by the link, not the neuron lane (RandomLoweringTransformer's `offs`)
  - `test_gap_edge_forward_destination` -- D-9
  - `test_gap_source_attrs` -- D-10
  - `test_gap_edge_backward` -- D-11 (a reverse topology)
  - `test_coverage::test_gap_coverage_network_generates[C/D]` -- the coverage network through edge forward and
    D-10
- **[L] More models and learning rules**: beyond PD14 and Brunel A -- on the edge hooks: Brunel with STDP
  (Morrison et al. 2007, NEST's hpc_benchmark: naer1's main benchmark) first, then further rules and node models.
- **[L] Autotuning per device**: the group size (`SimulationTopology.locality`; default 32, PD14 measured at 256
  only), the warps per program (4 everywhere for now, `runtime._warp_cap` -- the RX 6600 was faster at 8 when
  stepped), the walk split by target warp (slower on the 780M, limitations.md) -- measured at startup.
- **[M] README.md** (out of date: "What's deliberately not here yet" says nothing runs a kernel, and names
  `Population._execute_update_kernel`) and **[M] the test suite** (structure, speed, coverage; no direct unit
  tests for `AttrPrefixTransformer`, `SelfAttrTransformer`, `TargetMaskTransformer`, `GluonTransformer`,
  `UsedMemberFinder` / `AssignedMemberFinder`; unused fixtures `lif_cd_weightless`, the two triplet STDP edges).
- **[L] PD14 with a Poisson background, and Brunel, against NEST and GeNN**: PD14 exists with a DC drive (here:
  V_rest shifted) and with a Poisson one; compared directly with NEST (its most rigorous settings) and GeNN
  (2023, Poisson drive on an RTX 4090: real-time factor 0.272, ~27 us per 0.1 ms round; naer2 0.19 with the DC
  drive, 2026-12-04) -- accuracy, speed, and the front end's definition and build time. They use scalar weights:
  a rough comparison until naer2 has them too (section 2).
- **[L] The raw kernel's performance, again**: Brunel runs 5-14x above its bandwidth floor (a link's target and
  weight, 32-118 MB a round at 50k-100k) and ~2-3x above its program's own dependent chain -- bound by shared
  memory chains and barriers, ~20% of the DRAM bandwidth (limitations.md: the chains, with what's left: the record
  search per link -- a per-batch table measured, set aside for its registers --, the steps' imbalance, the
  merge's cross-queue searches, the pull's directory chain, ptxas's register choice per variant). With tensor
  weights there's no external target (the other simulators use scalar weights): our own models and the
  physical and algorithmic limits -- bandwidth, latency -- are the measure.

## Known limitations (not open work)

- Runs are reproducible -- every producer's run in one order, its regions merged (non-uniform) or concatenated
  (uniform) by its last program, the consumers' records in the pull's stream order (2026-12-04; PD14 +1 us GPU a
  round for its concatenation: 18.7 -> 19.7). fp32 time, though, merges distinct events on long runs (~1 us apart
  at 10 s).
- Host readbacks of device state go through `PopulationRuntime.settle()` (a stopped run rerun first) -- anything
  reading a history or ring directly on the host must call it; a rerun reads the state tensors its launch read
  (the journal keeps them): replacing a state tensor between runs is safe (Population attrs do), writing into one
  in place isn't without a settle() first.

## Decisions (D-n, judged together 2026-11-14; referenced from the code)

- **D-1 receive's `time` by the population's incoming delays** (revised
  2026-11-22, BRUNEL.md) -- the records keep the emission time, in
  emission order; per target the times never step back. One homogeneous
  delay D over every incoming link: exact, e + D. Several homogeneous
  values: exact too -- a queue per connection (SPIKES.md), merged by
  arrival (ties: the lower connection first); the delivery log then
  records arrivals. Per-link delays: every link
  of a slot at the slot's time, its center by default, its end with
  `Population.slot_time = "end"`. A bare n2.spike() in receive fires at
  exactly that time.
- **D-2 send runs after every delivery** (rooted at the target lane) and
  once more after update -- only where the delivery can change send's
  outcome: the connection's receive writes a node attr send reads
  (`ReadMemberFinder`). PD14_neuron: no per-delivery send. With one owner
  a neuron (OW = 1), once per neuron and time, after all its inputs at that
  time -- across batches too (2026-12-02: a tied volley past a batch ran it
  early, Brunel 60k's runaway; SPIKES.md).
- **D-3 any number of spikes per neuron and run** (n2.spike() in receive,
  in the per-delivery send, at several send sites) -- revised 2026-11-22:
  inside delivery each spike goes straight into the run's history (one
  masked atomic per firing lane: fused.py `_emit_delivered`), not through
  a per-program buffer -- the history is a flat list in no order, and
  spikes are rare next to links. The history's cap per population
  (`Population.history_cap`, default one spike per neuron and run); a run
  beyond it loses the rest and check() raises. Queues and the slotted ring
  alike (one walk, 2026-12-02): on a slotted ring at the slot's time.
- **D-4 bare n2.spike() emits at the window's start, t_start** -- inside
  delivery at exactly the delivery time (BRUNEL.md).
- **D-5 `uniform_emission`** (this population's own spikes, every
  n2.spike() bare; `FusedKernel.uniform_emission`): its history one flat
  list (else a region per program, as emitted -- any size --, merged once
  by the run's last program into (e, node) order). The pull takes any sources, the slotted ring and queues alike
  (2026-12-02, SPIKES.md).
- **D-6 per-connection receive code, selected per source spike** (a gap; the
  walk's lanes now hold different links -- a variant per lane, section 2):
  a small VARIANT index -- connections with the same (receive hook, edge
  type) share one (PD14: one for all 8) -- from the connection id in the
  record's source word, the plan's connections numbered grouped by
  variant so the test is compile-time comparisons (c < B1, c < B2, ...).
  In the walk a link is uniform over the program's lanes: a scalar
  branch, only the taken variant executes; the costs are code size and
  registers (every attr any variant touches stays live). Forward runs on
  link lanes while staging, where the variant varies per lane: each
  variant present runs masked to its lanes.
- **D-7 per-link attrs as one block per link** (a gap): link l's attrs
  contiguous ([n_links, n_attrs]), the plan's per-connection pointer at
  the block; the stage loads a link's variant's attrs into attr slots,
  the walk selects them per link.
- **D-8 limitation, documented in the code:** one link twice in one
  stream block (its source spiking in two runs taken in together) is read
  by both lanes before either stores -- the later works on a stale value,
  the last store wins.
- **D-9 gap:** forward's `destination.x` (the target neuron's state) --
  the link's target is known while staging, its state in scope in the
  walk.
- **D-10 `source.x` unsupported for now**: read at delivery it is a later
  value than at emission in the pull model; a real solution (e.g. carried
  with the spike) later. Edge hooks writing `source.x` / `destination.x`
  stay unsupported.
- **D-11 edge backward out of scope for now** (needs a reverse topology).
- **D-12 one slot width per consumer: the finest resolution its incoming
  connections require**; the coarser-resolution case may be optimized
  later.
- **D-13 event-driven scheduling reads the source's summary (count,
  earliest e) from the history header on the host** -- gone with the stepped path (2026-12-05): planned
  windows assume every possible arrival, a gated run reads the header on the device (fused.py _gate_skip).

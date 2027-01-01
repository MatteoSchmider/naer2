# naer2 — status and open points

Every population runs one fused Gluon kernel per run (pull intake, delivery, update, send, emission), generated from
its hooks: `naer2/transpiler/templates/fused.py` is the fixed template, `fused_template.py` its generator,
`limitations.md` next to them what limits optimizing it further. The host side is `naer2/sim/`: the scheduler plans
who runs when, the executor launches it. `Network.step` replays windows captured as device graphs
(`naer2/schedule.py`, `naer2/graph.py`), every round's populations fused into one kernel by default
(`naer2/fusion.py`), a clock-only network's windows extrapolated (`naer2/periodic.py`). Each population's runtime
holds its state, emission history (`naer2/history.py`), ring (`naer2/ring.py`) and plan of incoming
`SimulationTopology`s; its ledger judges the runs' statuses, its sizer follows their need, the device's recovery
reruns a stopped run.

The other notes: STATUS.md (performance, bottlenecks, the code's worst parts), PLAN.md (the order of the work),
SPIKES.md (how spikes are stored, taken in and delivered), BRUNEL.md (the model and its validation).

Run everything with `python -m pytest` (unit + test; the gap tests -- `-k gap` -- fail by design). Open gaps are those
tests and `# GAP (...)` comments in the code (`grep -rn "GAP (" naer2`); D-n are the decisions below. Sizes: **S**
hours, **M** a day or two, **L** a project of its own.

## 1. Small, independent of the front end

- **[S] The register retry on NVIDIA**: `compile_options` was rewritten for every device without an NVIDIA card at
  hand. On the next instance: `test/test_register_cap.py`, then Brunel 100k (expected: 128 registers, ~480 us).
- **[S] `tools/pd14_occupancy.py`** prints an empty table.
- **[S] A hook's local variable named as an attribute** is mixed up with it, without an error: `V = self.V * 2`, then
  `self.W = V + self.V` becomes `u_W = u_V + u_V` (`HookTranspiler`: `self_prefix` and `local_prefix` are both `u_`).
  The `transpile` in `toys/chain/hook.py` keeps them apart.
- **[?] PD14 crashes the 780M now and then** (launch failure or hang, a GPU reset). A lead, not
  confirmed: at least one died before its fused kernel was compiled, and torch's `argsort` / `unique` are known to
  fail that way in topology builds on ROCm (tools/README.md).

## 2. Before refactor B -- designed on paper

- **[M] Edge values and edge forward**: prototyped in `toys/edge_values.py`, to be integrated -- a value's type
  (constant, per link, a rule drawn at the build, a formula computed in the kernel) decides what it does, one
  interface; forward is generated as the first part of receive. One value shared by every link is put off. The
  implementation comes with and after the refactor (section 4).
- **[M] The pattern interface**, one and batched -- `pattern(rows, source_region, target_region, rng) -> (counts, flat
  indices)` for a batch of rows (per source; `rows = "target"` where a pattern is per target, e.g. a fixed in-degree:
  the builder turns it around, a count and a scatter), `rng` counter-based by row (a row's links whatever the batching
  or device); today's per-position patterns looped over as the fallback. What the build-time work runs on.

## 3. With refactor B

- **[L] Refactor B** (front end, model structures): what is wrong today and what is proposed is in STATUS.md. The
  runtime keeps its buffers and its running in one class; a buffer structure apart would move ~90 outside reads --
  revisit with it.

## 4. After refactor B -- easier on the new structure

- **[L] Build time** (the baseline: PLAN.md): Brunel 100k took ~60 s to build its topologies and ~14 s more to its
  first window (2026-12-02); it should take a few seconds. The cost: a pattern called per source from Python (36 of
  the 60 s), a pattern drawing a whole connection at once (Brunel's fixed in-degree: its sort sets the host's memory
  peak). With the batched patterns: batch size and device the builder's (bounded memory, built on the GPU the same
  way); the canonical topology chunked by source ranges (the simulation build is already). PD14's first captured
  window ~10 s (the fused compile).
- **[M each] Edge hooks and the rest of the gaps**:
  - `test_gap_edge_forward` -- forward as the first part of receive (`toys/edge_values.py`), the attrs it assigns
    stored back to the link; `random.*` there must draw by the link, not the neuron lane (RandomLoweringTransformer's
    `offs`)
  - `test_gap_edge_forward_destination` -- D-9, with it
  - `test_gap_source_attrs` -- D-10
  - `test_gap_edge_backward` -- D-11 (a reverse topology)
  - `test_gap_coverage_network_generates[C/D]` -- the coverage network through edge forward and D-10
- **[M] Scalar dynamic attrs** (with the edge hooks): a scalar given to an edge attr the edge's forward or backward
  assigns (conn.weight = 0.2 on a plastic synapse) is one value shared by every link -- it needs that value in
  memory, read and written atomically by every delivery that updates it; today the kernel build raises
  (`Fabric.dynamic_scalars`, fused_template `_variants`). A scalar no hook assigns is a literal in the receive code
  (Brunel's J and -g J, test_scalar_weights.py); values picked by connection cost a select each -- past a few, a
  per-connection value in the plan instead.
- **[L] The kernel path, refactored once more**: many constexpr branches and parameters threaded through each
  function (variants, attr slots, references, trace marks, queues, owner lists); restructured on the new front
  end's shapes.
- **[S] PD14 with its true fixed total number of links** (spec eq. (1)): every link draws both its ends (`fixed_total`
  in `toys/typed_network/test_typed_tensor.py`). `PD14_connection` gives every source the same rounded number: no
  spread in the out-degrees, and small connections off (I_4 -> I_6 -32%, I_4 -> I_5 -15%; all together 0.02%). Its links
  change: the PD14 baselines are measured again with it.
- **[L] More models and learning rules** on the edge hooks: Brunel with STDP (Morrison et al. 2007, NEST's
  hpc_benchmark: naer1's main benchmark) first, then further rules and node models. Without them: Brunel's model B
  (different parameters per population, a delay distribution; BRUNEL.md).
- **[L] Tuning per device**, measured at startup: the group size (`SimulationTopology.locality`; default 32, PD14
  measured at 256 only), the warps per program (4 everywhere, `runtime._warp_cap` -- the RX 6600 was faster at 8).
- **[M] README.md** (a proper introduction; today only the directory layout) and **[M] the test suite** (structure,
  speed, coverage; no direct unit tests for `AttrPrefixTransformer`, `SelfAttrTransformer`, `TargetMaskTransformer`,
  `GluonTransformer`, `UsedMemberFinder` / `AssignedMemberFinder`).
- **[L] The comparisons**: accuracy, speed, and the front end's definition and build time. Brunel against NEST, GeNN and
  Spice -- the speed targets for it, all with scalar weights as naer2 now has. PD14 with a Poisson background against
  NEST (its most rigorous settings) and GeNN (2023, RTX 4090: a real-time factor of 0.272, ~27 us per 0.1 ms round;
  naer2 0.20 with a DC drive).
- **[L] The raw kernel's performance, again** -- bound by shared memory chains and barriers. What is left: the
  receive steps' imbalance (~45% of the lanes busy in Brunel), the merge's searches across queues, the pull's
  directory chain. Ideas not tried: the slotted pull's flag atomic relaxed (fused.py `_append_segments`, the
  far-future flag: PD14), a batch's spikes emitted once instead of per step, larger batches or a long list carried
  over into the next. The chains haven't been measured on the 4090 since the 2026-12-25 changes.

## Known limitations (not open work)

- Runs are reproducible: a producer's run has one order (merged by (e, node), or concatenated, by its last
  program), and a consumer's records follow the pull's stream. fp32 time, though, merges distinct events on long
  runs (~1 us apart at 10 s).
- Host readbacks of device state go through `PopulationRuntime.settle()` (a stopped run rerun first) -- anything
  reading a history or ring directly on the host must call it; a rerun reads the state tensors its launch read
  (the journal keeps them): replacing a state tensor between runs is safe (Population attrs do), writing into one
  in place isn't without a settle() first.

## Decisions (D-n, referenced from the code)

- **D-1 receive's `time` by the population's incoming delays** (BRUNEL.md) -- the records keep the emission time;
  per target the times never step back. Every incoming connection one delay value: exact, e + D, a queue per
  connection merged by arrival (ties: the lower connection first). Per-link delays: every link of a slot at the
  slot's time, its center by default, its end with `Population.slot_time = "end"`. A bare n2.spike() in receive
  fires at exactly that time.
- **D-2 send runs after every delivery** (rooted at the target lane) and once more after update -- only where the
  delivery can change send's outcome: the connection's receive writes a node attr send reads
  (`ReadMemberFinder`). PD14_neuron: no per-delivery send. With one owner a neuron (OW = 1), once per neuron and
  time, after all its inputs at that time -- across batches too (SPIKES.md).
- **D-3 any number of spikes per neuron and run** (n2.spike() in receive, in the per-delivery send, at several send
  sites): inside delivery each spike goes straight into the run's history (one masked atomic per firing lane:
  fused.py `_emit_delivered`), on queues and the slotted ring alike. The history's cap per population
  (`Population.history_cap`, default one spike per neuron and run); a run beyond it loses the rest and check()
  raises.
- **D-4 bare n2.spike() emits at the window's start, t_start** -- inside delivery at exactly the delivery time.
- **D-5 `uniform_emission`** (every n2.spike() of the population bare, none inside delivery): its run's regions are
  in node order already, so its last program concatenates them; any other run is merged by (e, node) (SPIKES.md).
  The pull takes any sources.
- **D-6 per-connection receive code, selected per link** (test_receive_variants.py): connections share a VARIANT
  where their receive hook, per-link attrs, edge constants and fabric map agree; the plan numbers the connections
  grouped by variant (FusedKernel.conn_order), and each variant's code runs masked to the lanes whose link's
  connection id -- the record's source word (fused.py SRC) -- is in its range. A step's lanes hold different links,
  so every variant present runs. Variants of one hook that differ in float constants alone are one code, the
  constants picked by connection; two ports are never merged. The costs: code size, registers (every attr any
  variant touches stays live), the source words; one variant costs nothing. A per-delivery send runs after the
  variants whose receive writes what it reads. Forward hooks (still a gap) will be the first part of
  their variants' receive.
- **D-7 per-link attrs as one block per link** (test_per_link_attrs.py, test_pd14_split.py): a kernel reads NA attrs
  a link -- the most any variant's receive reads --, slot a its connection's a-th (in name order; receive gets w, or
  w[a]). A link's attrs are contiguous ([n_links, stride]: NA, padded to a multiple of 4 past two, 16-byte aligned),
  read in vector loads (fused.py _slots_at). Staged in the inbox by default; only where that program would need more
  shared memory than the device gives one, each entry's reference instead, the slots loaded at receive --
  PopulationRuntime._direct_slots, Population.attr_direct to choose. References are always slower (4090, 2026-12-06,
  PD14 split in 2 / 4 / 10 attrs: staged 20.3 / 22.4 / 49.0 us a round, referenced 35.7 / 41.5 / 55.4): each walk
  step waits out its entry's loads, which neither a prefetch nor vector loads change.
- **D-8 one link twice in one batch** (its source spiking in two runs taken in together): both deliveries are the same
  neuron's, so its lane makes them in order -- exact as long as an attr forward assigns is read at its step, not
  staged before (the reference path; what that costs: to be measured, D-7).
- **D-9 forward's `destination.x`** is receive's `self.x`: forward runs just before receive, on the target's lane, its
  state in scope (a gap until forward is integrated).
- **D-10 `source.x` unsupported for now**: read at delivery it is a later value than at emission in the pull model; a
  real solution (e.g. carried with the spike) later. Edge hooks writing `source.x` / `destination.x` stay
  unsupported.
- **D-11 edge backward out of scope for now** (needs a reverse topology).
- **D-12 one slot width per consumer: the finest resolution its incoming connections require**; the
  coarser-resolution case may be optimized later.

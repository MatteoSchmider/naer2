# naer2 — where it stands before refactor B (2026-12-30)

A snapshot: performance, bottlenecks, what is open, what is worst about the code, and what refactor B should take
from it. The open work itself is in TODO.md, its order in PLAN.md.

## Performance

GPU time per round. Measured 2026-12-25; x real time: below 1 is faster than real time.

| | 4090 | x real time | 780M |
|---|---|---|---|
| PD14 (0.1 ms rounds) | 20.2 us | 0.20 | 410-430 us |
| Brunel 10k (1.5 ms rounds) | 221 us | 0.15 | ~660 us |
| Brunel 50k | 378 us (timed once) | 0.25 | ~2750 us |
| Brunel 100k | ~480 us | 0.32 | not measured |

- The register retry (`compile_options`) was rewritten for every device after these runs and hasn't run on an
  NVIDIA card since.
- PD14 sometimes crashes the 780M (launch failure or hang, a GPU reset): 2 of 5 short runs on d55666f, 1 of 5 on
  the version after it.

## Bottlenecks

1. **Building the network.** Brunel 100k took ~75 s to its first window, mostly patterns called once per source from
   Python. On the 27 GiB instance 120k was the largest that built. (Both 2026-12-02, with per-link weights; scalar
   weights need less memory. Not measured again.)
2. **Waiting inside delivery.** Chains of shared memory reads and barriers, not memory bandwidth.
3. **Uneven receive steps.** ~45% of the lanes do useful work in Brunel's receive steps.
4. **Compile time.** PD14's first window takes ~10 s.

## Open features

- **Edge hooks:** forward, forward reading the target neuron, source attributes, backward. STDP depends on them.
- **Scalar edge values a hook changes:** one shared value, updated atomically.
- **Batched patterns:** with refactor B.
- **Later:** Brunel with STDP, Brunel model B, comparisons with NEST, GeNN and Spice, tuning per device, the README and the test suite.

## What is worst about the code, worst first

1. **`Population` does everything:** neuron state, user settings, delay analysis, clock and slot width rules, ring
   sizing, kernel cache, runtime setup. Other modules reach into its private `_runtime` in ~20 places.
   (`naer2/population.py`)
2. **Edge values have no clear home.** A weight can be an edge default, a scalar, a tensor in `state` or a column of
   the simulation topology, and moves when the runtime is built. `Fabric` works out the case from overlapping sets;
   STDP would add more. (`naer2/fabric.py`)
3. **`Connection` is a thin shell around its builder.** `conn.weight = w` works, reading it back raises;
   `conn.delay` reads as a method, not the delay. (`naer2/connection.py`)
4. **Settings can fail silently.** A misspelled `pop.timestpe = 0.1` is accepted; `group_size` changed after the
   first step does nothing.
5. **The kernel template passes everything by hand:** `_walk_batch` takes 51 parameters, `_deliver` 40, so a new
   feature touches every layer. The generator reads private fields of the live population.
   (`naer2/transpiler/templates/fused.py`, `fused_template.py`)
6. **`SimulationTopology` is built in one 145-line constructor:** bucketing, sorting, packing and attributes
   together. (`naer2/topology.py`)

## For refactor B

Decided: edge values, edge forward and the batched patterns are designed on paper first, and the refactor is built
around that; the hooks' implementation comes after it. Proposed:

- **Split the model from the runtime.** `Population` and `Connection` only describe the network. A build step turns
  that into a fixed plan (delays, clocks, slot widths, variants); the generator, scheduler and runtime read only the
  plan.
- **One edge value type** with three kinds: constant, one shared value, per link. One owner each, read back as it
  was set.
- **Batched patterns and a topology build in stages**, which the build-time work needs.
- **Checked settings:** unknown names rejected, changes on a running network raise.
- **The kernel's internals left alone**, so a speed regression can be traced.

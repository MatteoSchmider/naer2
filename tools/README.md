# tools

Benchmarks and diagnostics for the fused kernel (`naer2/transpiler/templates/fused.py`, run by
`naer2/sim/runtime.py`). The table names the main ones; each script's docstring says what it does.
All run on the default GPU; `--rdna2` (where offered) loads the shim for the RX 6600 eGPU, run with
`HSA_OVERRIDE_GFX_VERSION_2=10.3.0 HIP_VISIBLE_DEVICES=1`.

| tool | what it does |
|---|---|
| `pd14_bench.py` | PD14's steady state through `Network.step`: wall and GPU time per round |
| `brunel_run.py`, `trace_brunel.py` | Brunel's speed and activity, the programs resident at once; its kernel's phases, traced |
| `brunel_reference.py` | an independent time-driven Brunel, to validate against |
| `kernel_regs.py`, `kernel_smem.py` | the fused kernel's live registers by source line (NVIDIA); its shared memory |
| `baseline.py` | time and memory per phase, from the build to the steady state |
| `pd14_setup.py` | the shared PD14 benchmark: PD14's populations as `PopulationRuntime`s (`naer2/sim/runtime.py`) running kernels generated from their hooks, with their `SimulationTopology` connections (0.1 ms buckets); `model="standin"`: the 8 cortical populations as `PD14_commanded` (PD14 firing on command at PD14-like rates), `"pd14"`: the real network with the thalamus; one round = one fused kernel per population, each on its own stream (pre-made events through a hub) |
| `pd14_roundtrip.py G` | wall clock per round, populations on their own streams (`--sequential`: on one); `--breakdown`: host issue time (queue filling, GPU idle) and the round alone |
| `trace_round.py G` | every program of every population's kernel on one wall-clock axis, from the kernels' own stamps (`naer2/trace.py`): the round's span and GPU busy time (concurrent) and per population its span, programs alive and phases (isolated); `--level 2/3` split the pull intake further, `--heat N` keeps the clock up |
| `kernel_isa.py G` | compiles the fused kernel and summarizes its ISA: VGPRs, spills, LDS, per loop the instruction mix and the highest VGPR touched |
| `rdna2.py` | lets Triton 3.9 compile for RDNA2 (lowers as gfx1100, codegen as gfx1030) |

## Measuring on these GPUs

- **Clocks.** Short or sync-heavy runs keep the 780M at its lowest DPM level
  (800 MHz) and send the eGPU into its low power states; sustained load runs
  the 780M at ~2.0-2.7 GHz. Compare configurations only within one run
  (interleaved, as the sweeps do); absolute numbers need `--heat`.
- **CUDA events** are unreliable here (even negative); use the kernels' own
  stamps or wall clock over many rounds.
- **Topology builds** occasionally die with `unspecified launch failure`
  inside torch's `argsort` / `unique` (ROCm, both GPUs); retry.
- **The PD14 network isn't seeded**: separate runs build different instances
  (±10-15% between runs).

## experiments/

One-off investigations, kept for what they established:

| script | finding |
|---|---|
| `atomic_bench.py` | returning `atomic_add` is fast on shared addresses (~2,300/us on 860 addresses, they stay in L2) and slow only when spread over ~1M addresses (~370/us): intake was never atomic-bound |
| `store_bench.py` | intake's appends are bound by write locality: 4 field arrays ~76-95 us per 512-append tile, 16-byte records ~66, records interleaved by cache line across cells ~21 (capacity-independent); delivery reads stay within noise across layouts -- hence the ring's record layout and `_rec` |
| `occupancy_lds.py` | LDS is 128 KB per WGP on both GPUs, at most 16 programs of 4 warps per WGP; up to 8 KB per program never limits occupancy |
| `latency_chase.py` | one dependent load on the 780M (pointer chase, clock kept up): ~40 ns within 16 KB, ~70 ns at 256 KB, 207-222 ns at 2-16 MB, ~285 ns from DRAM; an LDS gather step ~33 ns |
| `launch_cost.py` | Gluon and Triton launch alike; the JIT's dispatch costs ~2.5-3 us per tensor argument (the AMD backend specializes each one every launch): ~52 us for the fused kernel's signature against ~5 us for the launcher alone -- hence `PopulationRuntime`'s cached direct launch (~8 us) |
| `stream_sync_cost.py` | an event record or wait ~0.6 us with events made once, torch's `wait_stream` ~5 us (a new event per call), `with torch.cuda.stream` ~5 us: a round's fan-out/fan-in over 8 streams ~15 us through pre-made events against ~83 us with `wait_stream` |
| `wave_segments.py` | splitting segments per wave (each wave walks only its own neurons' links) would cost PD14 x1.5 ring entries and chunks, +663 MB of segment metadata, to save part of the walk -- a net loss while per-entry costs dominate |

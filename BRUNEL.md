# Brunel (2000) in naer2, and the delivery times it needs

Planning notes (2026-11-22): the model, the decisions behind it, and the work it takes -- phase 1 of PLAN.md,
before the refactors.

## The model (A first, B later)

- **Brunel (2000), model A**: a sparse balanced network of N_E = 4 N_I identical LIF neurons with delta synapses
  (a PSP J = 0.1 mV, inhibitory -g J), one homogeneous delay D (1.5 ms), tau = 20 ms, theta = 20 mV, V_r = 10 mV,
  a 2 ms refractory period; gamma = C_I / C_E = 0.25 fixed. Next to PD14: `test/networks/Brunel/`, its own neuron
  class (code from `lif_ed` and PD14, no reuse).
- **Event-driven, precise**: the potential only changes at an input's arrival, so receive integrates to it (decay
  since the last arrival, + J) and fires right there -- a spike at the exact arrival time, not on a grid. Not to
  match NEST: the event-driven result is the more precise one, NEST's grid-based one approaches it as its
  timestep goes to 0. Precise spike times make the sources non-uniform: Brunel's deliveries go through the
  general pull -- the weakest path, covered by an established model next to PD14 on the uniform pull.
- **External drive**: a Poisson population (the standard way): N_P = N_E sources, excitatory, p = epsilon into E
  and I (C_ext = C_E exactly), weight J, the rate eta nu_thr (decided 2026-11-22; naer1's N_P = N_E + N_I with
  p = 0.1 not taken). The source has only update(), emitting
  its next spike (precise, n2.spike(next_spike)); naer2 derives its timestep itself: the minimum delay of its
  outgoing connections (D) -- no explicit timestep. D on its connections too: one homogeneous delay everywhere.
- **build(N, K=None, eta=2.0, g=5.0, ...)**: strong scaling by default (epsilon = 0.1 constant: C_E = epsilon
  N_E, growing with N); K given: a fixed in-degree (K synapses per neuron), overriding epsilon. The parameters in
  a description dict like PD14's. Model B (different parameters per population, a delay distribution) later, as
  its own function in the same file.
- **What it tests**: event-driven populations and gated launches at scale (planned and captured windows; not
  clock-only: no periodic windows), the general pull, receive with time math (an exp per delivered link), spikes
  inside delivery, one delay class (one segment per source and group), a size to turn up (rings, arenas). Its STDP variant (Morrison et al. 2007, NEST's hpc_benchmark; naer1's main benchmark) after
  refactor B, with the edge hooks.

## Delivery times (D-1, decided 2026-11-22)

Receive's time, by the population's incoming delays -- always non-decreasing per target (never stepping into the
past), in emission order:

- **Only homogeneous delays** (every incoming connection one delay value): exact. Within a connection arrival is
  emission + a constant, so emission order is arrival order; the time is e + D_c.
  - **One delay value** (Brunel: D everywhere): nothing more -- the ring as it is, its records in emission order.
  - **Several values**: a delay-class dimension in the ring -- a cell per (group, class, slot), each class's
    records in emission order (= its arrival order); delivery merges a slot's classes by arrival (each class
    sorted: a record's place is its rank in its class + a binary search into the others) -- exact arrival order.
    Inversely proportional to the slots: a class is a ring of its own, its delay added on top.
- **Any per-link delays**: the ring of slots as now, in emission order, and every link of a slot delivered at the
  slot's time -- its center by default (statistically unbiased), its end by a flag on the population
  (`slot_time`: causal, concentrating deliveries and the update at one time).
- **The records keep the emission time** (sorting, side runs, the merge unchanged); delivery computes the time.
- **A bare n2.spike() in receive** fires at exactly the delivery time.

## The steps

Order (2026-11-22): 1, 3, 2, 4, 5 -- the user's turn between every step.

1. **Delivery times, one class** (done 2026-11-22: the constexprs T_A, T_C, T_B from `Population._delivery_time`;
   tests in test_fused_generated_gpu.py, `test_receive_time*`): the records back to the emission time; the population decides its mode (one
   homogeneous delay: e + D; any per-link delay: the slot's center or end, `Population.slot_time`; several
   homogeneous values: the slot time until step 3); the kernel computes receive's time (a constexpr mode, the
   delay and slot geometry as arguments). Tests: the D-1 gap test (one delay: exact), a per-link-delay case at the
   slot's center and end, monotone times per target.
2. **D-3, spikes inside delivery** (done 2026-11-22, differently: each spike straight into the run's history,
   fused.py `_emit_delivered`; `Population.history_cap`; tests `test_spikes_inside_delivery*`, the coverage
   network's B): n2.spike() in receive into a per-program emission buffer, flushed into the history with the
   run's own spikes. Tests: the D-3 gap test, an event-driven relay firing on arrivals.
3. **Several homogeneous delays** (done 2026-11-22: `Population._delay_classes`, `Ring.n_classes`, the constexpr
   NC; delivery `_stage_merged` -- a block merge, every class's next STREAM records ranked by binary search in
   LDS -- and `_merge_classes` for slots with side runs, one link at a time; tests `test_several_homogeneous_*`):
   the class dimension (pull: a link's cell by its connection's class; delivery: a
   slot's classes merged by arrival). Tests: two connections with different delays, exact arrival order per
   target against a host reference.
4. **A source's derived timestep** (done 2026-11-22: `Population._own_timestep`; tests in test_network_step.py
   with test/nodes/periodic_source.py): an update() population without inputs runs every min outgoing delay.
   Tests: a Poisson source with no timestep set. Three gaps it exposed, closed with it (they hit any clocked
   source with precise spike times): the ring now covers a source's run (one intake can take in a whole run:
   `_ring_window`), an idle event-driven consumer starts from its own run, not its last one's end (stepped:
   `Ring.first_pending`; gated: fused.py `_run_from`), and a gated run skips only with nothing due in its window
   -- else it starts at the due time (fused.py `_gate_skip`: a launch planned at the earliest possible time,
   a precise source's arrival a little later, skipped before).
5. **Brunel A**: the neuron, the Poisson source, a fixed in-degree pattern, build(); tests at small N (exact
   deliveries, rates in the asynchronous irregular regime); a run at scale on the 4090.
   Done 2026-11-22 (test/networks/Brunel; test_brunel_gpu.py at N = 5000, K = 1000; tools/brunel_run.py,
   tools/brunel_reference.py). At Brunel's N = 12500, 400 ms (780M): E 37.7 Hz, I 37.9 Hz, CV(ISI) 0.44,
   activity std/mean 0.59 (fast oscillations ~100-140 Hz); an independent time-driven reference (dt 0.05 ms)
   37.6 / 37.8 Hz, CV 0.42, 0.51 -- the model's own state at this size (small N, C_E 160: mean-driven, regular,
   ~80 Hz, as its theory says). Speed: ~135 ms wall per simulated ms (780M, N = 5000): the general pull,
   sequential per spike (phase 2). What it found, fixed with it:
   - **Horizons of slot-end runs**: an event-driven population with records pending in its ring runs at the
     slot's end, but with exact delivery times (D-1) fires anywhere in the slot -- its horizon was the run time,
     so consumers ran past spikes still to come (~1e-4 of the inputs stepped back in time). Now a run time's
     earliest spike, `Population._floors` (the slot's start), bounds the horizon, stepped and planned.
   - **random.* at a second call site** didn't compile (its salt past int32): XORed in 64 bits.
   - **Arenas from the start**: the general pull can't stop a run whose arena runs out -- the start's burst lost
     links; Brunel's build sizes them (`ring_in_flight` 0.25).
   - **while loops** (the Poisson source: every spike of a run in one loop): lowered by IfTransformer to a masked
     loop while any lane's condition holds; its spike sites emit where they stand, random.* inside keys on the
     iteration (test_while_lowering.py).

## Brunel at scale (2026-12-02, the 4090)

`tools/brunel_run.py --N=... --graph`: 450 ms in captured windows of 100 rounds after a 450 ms warm-up, nothing
read back; then 150 ms sampled for each population's activity (every run's spike count, untimed). The instance's
container holds 27 GiB of host memory: 120k (2.59 G links: GPU peak 13.2 GiB, host peak 25.8 GiB) is the largest
that builds; 130k was killed in construction. Memory per link has halved since 11-22 (GPU ~5 B, host ~10 B).

| N | links | ms wall per sim. ms | us a round | E rate (largest run) | E + I programs (384 fit) |
|---|---|---|---|---|---|
| 10k | 0.02 G | 0.26 | 388 | 45.0 Hz (13.7%) | 40 |
| 20k | 0.07 G | 0.30 | 456 | 27.8 Hz | 79 |
| 30k | 0.16 G | 0.32 | 479 | 20.9 Hz | 118 |
| 40k | 0.29 G | 0.35 | 522 | 17.5 Hz | 157 |
| 50k | 0.45 G | 0.36 | 539 | 14.8 Hz | 197 |
| 55k | 0.55 G | 0.42 | 626 | 13.5 Hz | 215 |
| 60k | 0.65 G | 0.37 | 553 | 13.3 Hz (6.7%) | 235 |
| 65k | 0.76 G | 0.43 | 644 | 12.1 Hz | 255 |
| 70k | 0.88 G | 0.38 | 573 | 11.0 Hz | 274 |
| 80k | 1.15 G | 0.45 | 669 | 10.9 Hz | 313 |
| 90k | 1.46 G | 0.46 | 690 | 8.9 Hz | 353 |
| 95k | 1.63 G | 0.46 | 695 | 9.0 Hz | 372 |
| 100k | 1.80 G | 0.81 | 1208 | 8.1 Hz | 392: two waves |
| 105k | 1.98 G | 0.75 | 1120 | 8.2 Hz | 412 |
| 110k | 2.18 G | 0.82 | 1237 | 7.7 Hz | 430 |
| 120k | 2.59 G | 0.86 | 1294 | 7.8 Hz (4.5%) | 469 |

Against 11-22 (2.8-3.7 ms wall per ms at every size) and 11-30 (0.32 / 0.49 / 1.14 at 10k / 50k / 100k):
faster than real time up to 95k. Strong scaling (epsilon 0.1) lowers the rates as C_E grows: a round's work
grows slower than its links. What the curve showed, fixed:
- **The step is the round's waves**: every E and I program lasts the whole round (P's end within ~10 us), so
  once they outnumber the programs resident at once, the rest run as a second wave and the round doubles.
  Resident: 2 a multiprocessor at 32.7 KiB of shared memory -- the driver reserves 1 KiB per program, so three
  need 101 KiB of the 100 (a quotient of the sizes alone said 3) --, the step between 65k (255) and 70k (274).
  The merge's candidate arrivals and the walk's rank counts now share one buffer (never live at once: fused.py
  `b_shared`), 28.7 KiB, 3 a multiprocessor: the step at 95k (372) -> 100k (392). 4 a multiprocessor would take
  <= 24 KiB (registers allow it: 128).
- **60k ran away** (seed 0, ~555 ms: from 12 Hz to every neuron firing every 3 ms, ~200 ms a round): a tied
  volley past a delivery batch ran the per-time send between its E and I records -- the exact-ties problem
  above, at a batch boundary. Fixed in the walk (SPIKES.md: a time's inputs across batches); the time-driven
  reference with naer2's shared drive (`tools/brunel_reference.py --N=60000 --T=1500 --dt=0.1 --shared`) stays
  at 12.0 Hz, CV(ISI) 0.96, as naer2 now does.

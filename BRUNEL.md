# Brunel (2000) in naer2

The event-driven test and benchmark model next to PD14: `test/networks/Brunel/`, `test/test_brunel_gpu.py`,
`tools/brunel_run.py`, `tools/brunel_reference.py`. Its speed: STATUS.md; to be measured against NEST, GeNN and Spice
(TODO.md).

## The model (A today, B planned)

- **Model A**: a sparse balanced network of N_E = 4 N_I identical LIF neurons with delta synapses (a PSP J = 0.1 mV,
  inhibitory -g J), one homogeneous delay D = 1.5 ms, tau = 20 ms, theta = 20 mV, V_r = 10 mV, a 2 ms refractory
  period, gamma = C_I / C_E = 0.25.
- **Event-driven, precise**: the potential only changes at an input's arrival, so receive integrates to it and fires
  right there, not on a grid. This isn't meant to match NEST: its grid-based result approaches the event-driven one
  as its timestep goes to 0.
- **External drive**: a Poisson population of N_P = N_E sources, p = epsilon into E and I (C_ext = C_E exactly),
  weight J, rate eta nu_thr. It has only update(), emitting its next spike, and no explicit timestep.
- **build(N, K=None, eta=2.0, g=5.0, ...)**: strong scaling by default (epsilon = 0.1, so C_E grows with N); K given:
  a fixed in-degree.
- **Model B** (different parameters per population, a delay distribution): planned, as its own function in the same file.

## A source's derived timestep

An update() population without inputs and without a timestep runs every smallest delay of its outgoing connections
(`Population._own_timestep`): a run [t, t + D) emits nothing a consumer receives before t + D, so no consumer waits on
it. The ring covers a source's whole run ahead (`_ring_window`), since one intake can take in all of it.

## Delivery times (D-1)

Receive's time never steps back for a target:

- **Every incoming connection one delay value**: exact, e + D_c, a queue per connection merged by arrival (SPIKES.md).
- **Any per-link delays**: every link of a slot at the slot's time -- its center by default (statistically unbiased),
  its end with `slot_time = "end"` (causal: never before an actual arrival).

The records keep the emission time; delivery computes the time. A bare n2.spike() in receive fires at exactly the
delivery time.

## Validation

- **N = 12500, 400 ms**: E 37.7 Hz, I 37.9 Hz, CV(ISI) 0.44. An independent time-driven reference (dt 0.05 ms): 37.6 /
  37.8 Hz, CV 0.42. At this size the network is mean-driven and regular, as its theory says.
- **N = 60000, seed 0**: stays at 10-14 Hz, the reference with the same drive (`--shared`, dt 0.1) at 12.0 Hz,
  CV 0.96. It once ran away (SPIKES.md: a time's inputs across batches).
- **E rates under strong scaling** (2026-12-02): 45.0 Hz at 10k, 27.8 at 20k, 17.5 at 40k, 14.8 at 50k, 10.9 at 80k,
  8.1 at 100k, 7.8 at 120k. The rates fall as C_E grows, so a round's work grows slower than its links.

## At scale

Every E and I program lasts the whole round. Once they outnumber the programs resident at once, the rest run as a
second wave and the round takes about twice as long. On the 4090 there are 392 of them at 100k and 469 at 120k; 512
fit (4 a multiprocessor, at up to 128 registers), so the next step comes at ~130k.

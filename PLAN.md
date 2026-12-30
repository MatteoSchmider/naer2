# naer2 — the order of the open work

TODO.md lists what is open, STATUS.md where things stand; this is the order. Refactor A (the host side: `naer2/sim/`)
is done; refactor B is the front end and the model structures (`Population`, `Fabric`, `Connection`, `Topology`,
the packaging of the files).

1. **Design on paper, before any of refactor B** (decided 2026-12-30): how edge values are handled in general, edge
   forward with them, and the batched pattern interface.
2. **Refactor B**, built around that design.
3. **On the new structure:** build time; edge hooks (forward and its destination, source attrs, backward) and scalar
   edge values a hook changes; then Brunel model B and Brunel with STDP. The kernel path refactored once more.
4. **After both:** README, showcases and test suite; tuning per device; the comparisons: Brunel against NEST, GeNN and
   Spice, PD14 with a Poisson background against NEST and GeNN (accuracy, speed, definition and build time).

## Build and compile time: the baseline to cut

`tools/baseline.py` on the 4090, 2026-11-28 (Brunel then with per-link weights):

| | PD14 | Brunel 10k | Brunel 50k |
|---|---|---|---|
| neurons, links (a neuron) | 78k, 302M (3867) | 18k, 18M (1000) | 90k, 450M (5000) |
| build (host: model, canonical topologies) | 16.7 s | 1.1 s | 15.1 s |
| first step (device topologies, runtimes, compile) | 12.5 s | 3.8 s | 5.8 s |
| first captured window (capture, fused compile) | 10.3 s | 0.07 s | 0.09 s |

PD14's memory on the device: 8.0 B a link steady (topologies 7.0, rings 1.0), 13.2 at its peak (2026-11-29).

"""
Hybrid scheduling showcase — one network, three populations of 2,000
neurons each, mixing clock-driven and event-driven dynamics, deliberately
outside the SNN domain to show the scheduling mechanism is generic (see
TODO.md).

  generator     -- only a send(): fires every call it's due for, on its
                    own explicit Population.timestep. No state.
  integrator    -- clock-driven via its own explicit Population.timestep
                    (coarser than the generator's), sums the arrival time
                    of every delivery.
  differentiator -- event-driven: no update(), no explicit timestep -- its
                    cadence comes entirely from its incoming connection's
                    delay (a small integer, 3). Tracks the difference
                    between consecutive arrival times.

Both hold more than one generator tick's worth of deliveries in their
rings before they're due to consume them (2 and 3 respectively), at
2,000-wide populations.

Nodes read `time` rather than a `source.<attr>` on purpose: a receive
hook's `source.attr` (unsupported for now: TODO.md, D-10) would reflect the source's CURRENT state, not a snapshot
pinned to that delivery -- while a delivery waits to be scheduled it would reflect the source's
latest value by the time it's finally read, not its value as of that
delivery. `time` is fixed forever once recorded. See TODO.md.

The first step compiles several Triton kernels at this population size;
cost varies with whether Triton's on-disk kernel cache is already warm
from a previous run (can be a few seconds, or close to a minute cold).
Steady state (reported below) is what actually answers "how fast is this."

Run from the project root:
    python -m showcases.hybrid_scheduling
    PYTHONPATH=. python showcases/hybrid_scheduling.py
"""
import os
import sys
import time as time_mod

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

import naer2 as n2
from naer2.types import Region
from naer2.types.points import IndexPoints
from naer2.types.position import Position

N = 2000
GROUP_SIZE = 256  # power of 2; keeps the spike-management kernels' compile time reasonable at this N


@n2.pattern
def one_to_one(pos: Position, src: Region, tgt=None) -> Region:
    """N independent parallel lanes -- every lane runs the same computation."""
    return IndexPoints(pos.coords.to(torch.int64).unsqueeze(0))


@n2.node(receive=None)
class clock_generator:
    def update(self, time: n2.time):
        pass

    def send(self, time: n2.time):
        n2.spike()


@n2.node
class integrator:
    def __init__(self):
        self.total: float = 0.0

    def update(self, time: n2.time):
        pass

    def send(self, time: n2.time):
        pass

    def receive(self, time: n2.receives.time, edge: n2.receives.edge, source: n2.receives.source):
        self.total += time


@n2.node
class differentiator:
    def __init__(self):
        self.last_time: float = 0.0
        self.diff: float = 0.0
        self.arrivals: float = 0.0

    def update(self, time: n2.time):
        pass

    def send(self, time: n2.time):
        pass

    def receive(self, time: n2.receives.time, edge: n2.receives.edge, source: n2.receives.source):
        self.diff = time - self.last_time
        self.last_time = time
        self.arrivals += 1.0


if not torch.cuda.is_available():
    print("No CUDA/ROCm device visible -- this showcase needs real hardware.")
    sys.exit(0)

torch.cuda.set_device(0)

gen = clock_generator() * N
gen.group_size = GROUP_SIZE
gen.timestep = 1.0

integ = integrator() * N
integ.total = torch.zeros(N)
integ.group_size = GROUP_SIZE
integ.timestep = 2.0

diff = differentiator() * N
diff.last_time = torch.zeros(N)
diff.diff = torch.zeros(N)
diff.arrivals = torch.zeros(N)
diff.group_size = GROUP_SIZE

gen >> one_to_one >> integ
conn_diff = gen >> one_to_one >> diff
conn_diff.delay = 3

network = gen.network

print(f"{'='*70}")
print(f"Hybrid scheduling: {N}-wide generator -> integrator (timestep=2.0) / "
      f"differentiator (delay=3)")

t0 = time_mod.time()
network.step(1.0)
torch.cuda.synchronize()
compile_s = time_mod.time() - t0

iters = 14
t0 = time_mod.time()
for _ in range(iters):
    network.step(1.0)
torch.cuda.synchronize()
steady_ms = (time_mod.time() - t0) / iters * 1e3

print(f"first step (incl. kernel compile): {compile_s:.1f}s")
print(f"steady state: {steady_ms:.2f} ms/step ({1000/steady_ms:.0f} steps/s)")
print()

assert bool((integ.total == integ.total[0]).all())
assert bool((diff.arrivals == diff.arrivals[0]).all())
assert bool((diff.diff == diff.diff[0]).all())
print(f"all {N} lanes agree                      ✓")

# every population runs first at t=0; a run reads its sources' runs of earlier rounds only. The generator
# ticks at 0, 1, ..., 15 (its spikes at each run's start).
# integrator: every 2.0 (t=0,2,...,14), taking in the ticks before its round -- its run at 14 has 0..13:
# total = sum(0..13) = 91.
assert integ.last_update == 14.0
assert integ.total[0].item() == float(sum(range(14)))
print(f"integrator.total[0] = {integ.total[0].item():.0f}  (= sum(0..13), the ticks before its last run) ✓")

# differentiator: event-driven, tick e arriving at e + 3 -- due at t=0,3,...,15, every run after the first
# delivering 3 arrivals: a constant 1.0 between consecutive ones, 15 in all (none dropped), the last at 17.
assert diff.last_update == 15.0
assert diff.diff[0].item() == 1.0 and diff.last_time[0].item() == 17.0
assert diff.arrivals[0].item() == 15.0
print(f"differentiator.diff[0] = {diff.diff[0].item():.1f}  (constant, derivative of a unit ramp) ✓")
print(f"differentiator.arrivals[0] = {diff.arrivals[0].item():.0f}  (5 runs x 3 arrivals, none dropped) ✓")
print(f"{'='*70}")

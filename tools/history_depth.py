"""The history depth K (Network.history_depth) against what a slow consumer's intake costs: a few large intakes
(high K) or many small ones (low K). An event-driven consumer reads its sources only when it runs; where a
source's history would clear a run it hasn't read, it gets an intake run (naer2/sim/scheduler.py:
Scheduler.take) -- one every K - 2 of its sources' runs, taking in all of them.

    python tools/history_depth.py [--K=3,4,6,8,12,16,24,32] [--rounds=400]

The network: four Poisson sources at PD14-like rates (2-8 Hz, 5000 neurons each, a run every 0.1 ms) into one
event-driven population of 10000 (PD14's group size, 256), 1000 links a source neuron (20M links), one delay of
50 ms -- nothing arrives while measured (rounds 50 to 50 + --rounds, at most ~45 ms): the consumer runs intake
runs only, every K - 2 rounds. Its ring is sized for every link from the start and never shrinks (no resize in
the measurement). Per K: captured windows of 100 rounds -- the replays' GPU time a round, the wall time a round of
the windows replayed only (an intake every K - 2 rounds gives a window of 100 up to (K - 2) / gcd(100, K - 2)
shapes, each captured once: K - 2 dividing the window, one), the captures, the consumer's runs, the sources'
histories' memory.
"""

import os
import sys
import time

sys.path[:0] = [os.getcwd()]
import torch

import naer2.graph as GR
from test.networks.PD14.connection import PD14_connection
from test.networks.PD14.poisson import PD14_poisson
from test.nodes import commanded

opts = {a.split("=")[0][2:]: a.split("=")[1] for a in sys.argv[1:] if a.startswith("--") and "=" in a}
DEPTHS = [int(k) for k in opts.get("K", "3,4,6,8,12,16,24,32").split(",")]
ROUNDS = int(opts.get("rounds", 400))
RATES = (0.002, 0.004, 0.006, 0.008)  # spikes a ms (2-8 Hz)
N_SRC, N_DST, FAN, DELAY = 5000, 10000, 1000, 50.0


def build(depth: int):
    torch.manual_seed(0)
    dst = commanded() * N_DST
    dst.group_size = 256
    dst.ring_in_flight = 4.0  # (4x every segment once: the arena never grows)
    srcs = []
    for rate in RATES:
        src = PD14_poisson(rate=rate, t_start=0.0, t_stop=1e9) * N_SRC
        src.timestep = 0.1
        src.group_size = 256  # (PD14's everywhere: one fused round, one block size)
        conn = src >> PD14_connection(FAN / N_DST) >> dst
        conn.weight = torch.full(conn.shape, 0.1)
        conn.delay = DELAY
        srcs.append(src)
    net = dst.network
    net.history_depth = depth
    return net, dst, srcs


_replays = []  # (start, end) events around every graph replay: the GPU time, captures apart
_replay = GR.WindowGraph.replay


def _timed_replay(self, schedule):
    g = self.graphs[self._turn]
    real = g.replay

    def timed():
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        real()
        e.record()
        _replays.append((s, e))

    g.replay = timed
    try:
        _replay(self, schedule)
    finally:
        g.replay = real


GR.WindowGraph.replay = _timed_replay


def measure(depth: int) -> dict:
    net, dst, srcs = build(depth)
    net.step(0.1)  # (every runtime built)
    dst.runtime.sizer.shrink_window = 1 << 30
    for _ in range(4):  # warm-up: the windows' captures, the compiles (rounds 1 .. ~40)
        net.run_graph(max_launches=10)
    torch.cuda.synchronize()
    runs0, rounds0, captures0 = dst.runtime.run_id, net.round_id, net.executor.captures
    walls = []  # (wall, captured anew) a window
    _replays.clear()
    while net.round_id - rounds0 < ROUNDS:
        torch.cuda.synchronize()
        t0, c0 = time.perf_counter(), net.executor.captures
        net.run_graph(max_launches=100)
        torch.cuda.synchronize()
        walls.append((time.perf_counter() - t0, net.executor.captures > c0))
    n = net.round_id - rounds0
    gpu = sum(s.elapsed_time(e) for s, e in _replays) / 1e3
    quiet = [w for w, c in walls if not c]  # (the windows replayed only)
    for p in (dst, *srcs):
        p.check()
    assert net.t < DELAY, "an arrival came due in the measurement: more rounds than the delay allows"
    hist = sum(p.runtime.history.buf.numel() * 4 for p in srcs)
    return dict(K=depth, rounds=n, wall=sum(quiet) / (len(quiet) * 100) * 1e6 if quiet else float("nan"),
                gpu=gpu / n * 1e6, dst_runs=dst.runtime.run_id - runs0, hist=hist / 2**20,
                captures=net.executor.captures - captures0, sizes=len(dst.runtime.sizer.resizes))


print(f"{torch.cuda.get_device_name(0)}: {len(RATES)} x {N_SRC} Poisson sources ({', '.join(f'{r * 1e3:.0f}' for r in RATES)}"
      f" Hz) -> {N_DST} event-driven, {len(RATES) * N_SRC * FAN / 1e6:.0f}M links, delay {DELAY} ms")
print(f"{'K':>3} {'rounds':>6} {'wall us/round':>14} {'GPU us/round':>13} {'consumer runs':>14} {'histories MiB':>14}"
      f" {'captures':>9}   (wall: the windows replayed only; GPU: every replay)")
for depth in DEPTHS:
    r = measure(depth)
    print(f"{r['K']:>3} {r['rounds']:>6} {r['wall']:>14.1f} {r['gpu']:>13.1f} {r['dst_runs']:>14} {r['hist']:>14.1f}"
          f" {r['captures']:>9}"
          + (f"  ({r['sizes']} resizes)" if r["sizes"] else ""), flush=True)

"""PD14 or Brunel stepped by a duration -- network.step(D): every round starting in [T, T + D), T where the
simulation resumes -- steadily, per window size (Network.step_window: the captured windows on a fixed grid, run in
pieces as far as each step reaches; periodic extrapolation on a clock-only network: PD14).

    python tools/step_bench.py pd14|brunel [--N=50000] [--D=5] [--steps=20] [--warm=5] [--window=128,32]

Per window size, a fresh network: 1 s simulated first (PD14; Brunel 450 ms: past its transient), then --warm steps
of D (their captures and the periodic learning), then --steps steps of D timed: wall per simulated ms and per
round, captures and periodic windows on the way, and a fingerprint of the state at the end (every population's
attrs summed: the same rounds whatever the window -- with reproducible runs, the same bits).
"""

import os
import sys
import time

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "tools")]
import torch

NET = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "pd14"
opts = {a.split("=")[0][2:]: a.split("=")[1] for a in sys.argv if a.startswith("--") and "=" in a}
D, STEPS, WARM = float(opts.get("D", 5)), int(opts.get("steps", 20)), int(opts.get("warm", 5))
WINDOWS = [int(w) for w in opts.get("window", "128,32").split(",")]


def build():
    if NET == "pd14":
        from pd14_network import _network
        net, pops = _network(256)
        return net, dict(pops), 1000.0
    from test.networks.Brunel import build as brunel
    net, pops = brunel(int(opts.get("N", 50000)))
    return net, pops, 450.0


extrapolated = [0]  # (periodic windows used: Periodic.next's non-None results)


def count_periodic(periodic):
    nxt = periodic.next

    def counted(*a, **k):
        r = nxt(*a, **k)
        extrapolated[0] += r is not None
        return r
    periodic.next = counted


def fingerprint(pops) -> float:
    return sum(float(getattr(p, a).double().sum()) for p in pops.values() for a in p.dynamic_attrs)


for W in WINDOWS:
    torch.manual_seed(0)
    import itertools
    import naer2.population
    naer2.population._SEEDS = itertools.count(1)  # (every build the same random streams: Population.seed)
    net, pops, warm_ms = build()
    net.step_window = W
    ex = net.executor
    count_periodic(ex.periodic)
    net.step(warm_ms)  # (past the start: its captures, its transient)
    torch.cuda.synchronize()
    f_start, t_start = fingerprint(pops), net.time
    t_first = time.perf_counter()
    net.step(D)  # (the first step of this length: its windows' captures)
    torch.cuda.synchronize()
    t_first = time.perf_counter() - t_first
    for _ in range(WARM - 1):
        net.step(D)
    torch.cuda.synchronize()
    f_warm = fingerprint(pops)
    c0, r0, k0 = ex.captures, net.round_id, extrapolated[0]
    t_sim0, t0 = net.time, time.perf_counter()
    rounds = 0
    for _ in range(STEPS):
        rounds += net.step(D)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    sim = net.time - t_sim0
    for p in pops.values():
        p.check()
    print(f"{NET} D={D:g} window {W:4d}: first step {t_first:6.2f} s; {1e3 * wall / sim:7.3f} ms wall per simulated ms, "
          f"{1e6 * wall / max(rounds, 1):7.1f} us a round ({rounds} rounds, {sim:.1f} ms), "
          f"{ex.captures - c0} captures, {extrapolated[0] - k0} windows extrapolated; "
          f"fingerprint {fingerprint(pops):.9e} (at {t_start:.1f} ms {f_start:.9e}, after the warm steps {f_warm:.9e})",
          flush=True)

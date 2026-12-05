"""How to step a network by a duration -- network.step(D): every round starting in [T, T + D), T where the
simulation resumes (the next round's time) -- measured by strategy, PD14 or Brunel:

  one       one window of all the step's rounds (run_graph, no round limit, until T + D): captured once per
            shape, replayed when a step of the same length comes again
  windows   windows of --window rounds, the last one shorter (until): each shape captured once, replayed
  planned   windows of --window rounds captured, the last shorter one launched from its plan, not captured
  resume    windows of --window rounds on a grid, each run in pieces as far as each step reaches (Network.step)

Periodic extrapolation (a clock-only network: PD14) wherever a window ends before T + D (Executor.captured).

    python tools/step_bench.py pd14|brunel [--N=50000] [--D=5] [--steps=20] [--warm=5] [--window=100]
                                [--strategy=one,windows,planned]

Per strategy, a fresh network: 1 s simulated first (PD14; Brunel 450 ms: past its transient), then --warm steps
of D (their captures and the periodic learning), then --steps steps of D timed: wall per simulated ms and per
round, captures and periodic windows on the way, and a fingerprint of the state at the end (every population's
attrs summed: the strategies run the same rounds -- with reproducible runs, the same bits).
"""

import os
import sys
import time

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "tools")]
import torch

NET = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "pd14"
opts = {a.split("=")[0][2:]: a.split("=")[1] for a in sys.argv if a.startswith("--") and "=" in a}
D, STEPS, WARM, W = float(opts.get("D", 5)), int(opts.get("steps", 20)), int(opts.get("warm", 5)), int(
    opts.get("window", 100))
STRATEGIES = opts.get("strategy", "one,windows,planned").split(",")


def build():
    if NET == "pd14":
        from pd14_network import _network
        net, pops = _network(256)
        return net, dict(pops), 1000.0
    from test.networks.Brunel import build as brunel
    net, pops = brunel(int(opts.get("N", 50000)))
    return net, pops, 450.0


def resume_time(net) -> float:
    """Where the simulation resumes: the next round's time (a fresh network: 0; a window run in part: its next
    round, Executor.resume_time)."""
    return net.executor.resume_time()


def step(net, d: float, strategy: str) -> int:
    """Every round starting in [T, T + d); returns the rounds made."""
    if strategy == "resume":  # (windows on a grid, run in pieces: Network.step)
        net.step_window = W
        return net.step(d)
    until = resume_time(net) + d - 1e-9
    made = 0
    if strategy == "one":
        return net.run_graph(max_launches=10 ** 9, until=until)
    while True:
        if strategy == "planned":
            ahead = len(net.plan(W, until, commit=False))  # (how many rounds the next window has: a dry plan)
            if ahead == 0:
                return made
            if ahead < W:  # (the tail: from its plan, not captured)
                return made + net.run_planned(W, until)
        n = net.run_graph(max_launches=W, until=until)
        made += n
        if n < W:
            return made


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


for strategy in STRATEGIES:
    torch.manual_seed(0)
    import itertools
    import naer2.population
    naer2.population._SEEDS = itertools.count(1)  # (every build the same random streams: Population.seed)
    net, pops, warm_ms = build()
    ex = net.executor
    count_periodic(ex.periodic)
    while resume_time(net) < warm_ms - 1e-6:  # (past the start: its captures, its transient)
        net.run_graph(max_launches=W, until=warm_ms - 1e-9)
    torch.cuda.synchronize()
    f_start, t_start = fingerprint(pops), resume_time(net)
    t_first = time.perf_counter()
    step(net, D, strategy)  # (the first step of this length: its windows' captures)
    torch.cuda.synchronize()
    t_first = time.perf_counter() - t_first
    for _ in range(WARM - 1):
        step(net, D, strategy)
    torch.cuda.synchronize()
    f_warm = fingerprint(pops)
    c0, r0, k0 = ex.captures, net.round_id, extrapolated[0]
    t_sim0, t0 = resume_time(net), time.perf_counter()
    rounds = 0
    for _ in range(STEPS):
        rounds += step(net, D, strategy)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    sim = resume_time(net) - t_sim0
    for p in pops.values():
        p.check()
    print(f"{NET} D={D:g} {strategy:8s}: first step {t_first:6.2f} s; {1e3 * wall / sim:7.3f} ms wall per simulated ms, "
          f"{1e6 * wall / max(rounds, 1):7.1f} us a round ({rounds} rounds, {sim:.1f} ms), "
          f"{ex.captures - c0} captures, {extrapolated[0] - k0} windows extrapolated; "
          f"fingerprint {fingerprint(pops):.9e} (at {t_start:.1f} ms {f_start:.9e}, after the warm steps {f_warm:.9e})",
          flush=True)

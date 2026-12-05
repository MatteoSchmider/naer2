"""A user's script on PD14, timed: what network.step(D) costs when D varies the way scripts use it --
every round starting in [T, T + D), T where the simulation resumes (the next round's time).

  init       a few small steps of varying size (setting up, probing)
  warmup     one large step
  loop       a for loop of medium steps (an epoch of a learning rule, a recording interval)
  analysis   steps of varying size again

Score: the total wall time of the four phases (the fused kernel compiled before, untimed); the loop's own time
apart. Per phase: wall, rounds, us a round, captures, windows extrapolated (naer2/periodic.py). The state's
fingerprint at the end (every population's attrs summed: the same rounds, the same bits -- whatever the window).

    python tools/step_script.py [--window=128] [--G=256] [--loop=25x40]

--window: Network.step_window. --loop=DxN: the loop's N steps of D ms. The init steps each timed on its own too
(synced after each). Per phase also the blocks the windows run in pieces captured (naer2/graph.py: each the first
time a piece needs it) and their capture time. (2026-12-05: windows per step 1.90 s, one window per step 2.15,
step's windows run in pieces 0.70 -- the strategies compared before step() was the last.)
"""

import itertools
import os
import sys
import time

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "tools")]
import torch

import naer2.population

opts = {a.split("=")[0][2:]: a.split("=")[1] for a in sys.argv if a.startswith("--") and "=" in a}
W = int(opts.get("window", 128))
LOOP_D, LOOP_N = (float(x) for x in opts.get("loop", "25x40").split("x"))  # (the loop's step, its steps)
SCRIPT = [("init", [0.5, 1.2, 3.3, 0.1]), ("warmup", [1000.0]), ("loop", [LOOP_D] * int(LOOP_N)),
          ("analysis", [7.3, 2.0, 13.7, 50.0, 0.4])]


def step(net, d: float) -> int:
    """Every round starting in [T, T + d); returns the rounds made."""
    return net.step(d)


extrapolated = [0]
blocks = [0, 0.0]  # (aligned blocks captured -- naer2/graph.py WindowGraph._block -- and their time)


def count_blocks():
    import naer2.graph as GR
    orig = GR.WindowGraph._block

    def counted(self, turn, a, s):
        n, t = self.blocks_captured, time.perf_counter()
        g = orig(self, turn, a, s)
        if self.blocks_captured > n:
            blocks[0] += 1
            blocks[1] += time.perf_counter() - t
        return g
    GR.WindowGraph._block = counted


def count_periodic(periodic):
    nxt = periodic.next

    def counted(*a, **k):
        r = nxt(*a, **k)
        extrapolated[0] += r is not None
        return r
    periodic.next = counted


from pd14_network import _network  # noqa: E402

torch.manual_seed(0)
naer2.population._SEEDS = itertools.count(1)
net, pops = _network(int(opts.get("G", 256)))
pops = dict(pops)
net.step_window = 1  # (a one-round window: every runtime built, the fused kernel compiled -- untimed)
net.step(rounds=1)
net.step_window = W
torch.cuda.synchronize()
ex = net.executor
count_periodic(ex.periodic)
count_blocks()
total, rows, init_steps = 0.0, [], []
for phase, sizes in SCRIPT:
    c0, k0, b0, t0 = ex.captures, extrapolated[0], list(blocks), time.perf_counter()
    if phase == "init":  # (each step on its own: synced after each, its GPU work in it)
        rounds = 0
        for d in sizes:
            c1, b1, t1 = ex.captures, list(blocks), time.perf_counter()
            r = step(net, d)
            torch.cuda.synchronize()
            rounds += r
            init_steps.append((d, time.perf_counter() - t1, r, ex.captures - c1, blocks[0] - b1[0],
                               blocks[1] - b1[1]))
    else:
        rounds = sum(step(net, d) for d in sizes)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    total += wall
    rows.append((phase, len(sizes), sum(sizes), wall, rounds, ex.captures - c0, extrapolated[0] - k0,
                 blocks[0] - b0[0], blocks[1] - b0[1]))
for p in pops.values():
    p.check()
fp = sum(float(getattr(p, a).double().sum()) for p in pops.values() for a in p.dynamic_attrs)
print(f"PD14, window {W}: total {total:.3f} s, loop "
      f"{next(r[3] for r in rows if r[0] == 'loop'):.3f} s; fingerprint {fp:.9e}")
for phase, n, sim, wall, rounds, caps, ext, nb, tb in rows:
    print(f"  {phase:9s} {n:3d} steps, {sim:7.1f} ms: {wall:7.3f} s, {rounds:6d} rounds, "
          f"{1e6 * wall / max(rounds, 1):7.1f} us a round, {caps} captures, {ext} windows extrapolated, "
          f"{nb} blocks captured ({1e3 * tb:.1f} ms)")
    if phase == "init":
        for d, wall_s, r, caps_s, nb_s, tb_s in init_steps:
            print(f"    step({d:g}): {1e3 * wall_s:7.2f} ms, {r:3d} rounds, {caps_s} captures, {nb_s} blocks captured "
                  f"({1e3 * tb_s:.1f} ms)")

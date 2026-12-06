"""PD14's steady state, as simply as possible: --warm ms simulated first (its kernels compiled, its rings grown,
its activity settled), then --T ms more in captured windows of --window rounds, each window's wall and GPU time
recorded -- their distributions per round, the host's gap (wall - GPU) among them.

    python tools/pd14_bench.py [--warm=1000] [--T=10000] [--window=100] [--G=256] [--hist=0.25] [--split[=2|10]] [--attr-direct=N]

Per window:
  wall   host time from the previous window's return to this one's (step pipelines: the next window is
         planned and filled while one is in flight, so this is the cadence the host keeps -- no extra syncs; a
         window's wall can be below its GPU time, the GPU still on it when the host moves on)
  GPU    the window's graph replays, CUDA events around each (the GPU's own time, idle between replays not in it)
  MHz    the SM clock after the window (NVML, when the driver's library is there)
The totals: the --T ms's wall (one sync at its end) against the sum of the GPU times -- how busy the GPU is.
Windows with a resize or a capture are counted and left out of the distributions.
"""

import ctypes
import os
import statistics as st
import sys
import time

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "tools")]
import torch

import naer2.graph as GR
import naer2.sim.recovery as RC

opts = {a.split("=")[0][2:]: a.split("=")[1] for a in sys.argv if a.startswith("--") and "=" in a}
WARM, T = float(opts.get("warm", 1000.0)), float(opts.get("T", 10000.0))
WINDOW, G, HIST = int(opts.get("window", 100)), int(opts.get("G", 256)), float(opts.get("hist", 0.25))
DT = 0.1  # (PD14's round: ms)


def _nvml_clock():
    """The SM clock in MHz now, through the driver's NVML library (None: not there)."""
    try:
        lib = ctypes.CDLL("libnvidia-ml.so.1")
        assert lib.nvmlInit_v2() == 0
        h = ctypes.c_void_p()
        assert lib.nvmlDeviceGetHandleByIndex_v2(torch.cuda.current_device(), ctypes.byref(h)) == 0
    except (OSError, AssertionError, AttributeError):
        return None
    mhz = ctypes.c_uint()

    def clock():
        return mhz.value if lib.nvmlDeviceGetClockInfo(h, 1, ctypes.byref(mhz)) == 0 else 0  # (1: NVML_CLOCK_SM)

    return clock


# resizes and captures counted where they happen; every graph replay timed by events around it
events = {"resize": 0, "capture": 0}


def _counted(cls, name, kind):
    orig = getattr(cls, name)

    def f(*a, **k):
        events[kind] += 1
        return orig(*a, **k)

    setattr(cls, name, f)


_counted(RC.Recovery, "resize", "resize")
_counted(RC.Recovery, "recover", "resize")
_counted(GR.WindowGraph, "__init__", "capture")
gpu = []
_replay = GR.WindowGraph.replay


def replay(self, schedule, rounds=None):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()  # (the replay's entry copy too: one copy a window, a few us of its ~2 ms)
    _replay(self, schedule, rounds)
    e.record()
    gpu.append((s, e))


GR.WindowGraph.replay = replay

from pd14_network import _network  # noqa: E402

# (--split=N: every weight in N per-link attrs, 2 to 10 -- D-7; --split alone: 2)
net, pops = _network(G, split=int(opts.get("split", 2 if "--split" in sys.argv else 1)))
for p in pops.values():  # (--attr-direct=N: the attr slots staged, 0 .. N -- D-7)
    p.attr_direct = int(opts["attr-direct"]) if "attr-direct" in opts else None
net.step_window = WINDOW
net.step(WARM)  # (the warm-up: compiles, captures, ring growths, the thalamic volley if before WARM)
net.finish_window()  # (the timed windows whole: from a window's start)
torch.cuda.synchronize()
clock = _nvml_clock()
gpu.clear()
events.update(resize=0, capture=0)

windows = []
t_end, r0 = net.time + T, net.round_id
t_start = tw = time.perf_counter()
while net.time < t_end - 1e-9:
    n_gpu, rs, cap, r = len(gpu), events["resize"], events["capture"], net.round_id
    if not net.step(rounds=WINDOW):
        break
    now = time.perf_counter()
    windows.append(dict(t=net.time, rounds=net.round_id - r, wall=now - tw, gpu=gpu[n_gpu:], mhz=clock() if clock else 0,
                        quiet=events["resize"] == rs and events["capture"] == cap))
    tw = now
torch.cuda.synchronize()
total_wall = time.perf_counter() - t_start
for p in net.populations:
    p.check()
for w in windows:
    w["gpu"] = sum(s.elapsed_time(e) for s, e in w["gpu"]) / 1e3
rounds = net.round_id - r0
quiet = [w for w in windows if w["quiet"]]


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def dist(name, xs):
    print(f"  {name:10s} median {st.median(xs):6.2f}   p10 {q(xs, 0.1):6.2f}   p90 {q(xs, 0.9):6.2f}   "
          f"p99 {q(xs, 0.99):6.2f}   min {min(xs):6.2f}   max {max(xs):7.2f}")


print(f"{torch.cuda.get_device_name(0)}, PD14 G={G}: warm-up to {WARM:.0f} ms, then {T:.0f} ms in {len(windows)} "
      f"windows of {WINDOW} rounds ({rounds} rounds)")
print(f"total: wall {total_wall:.3f} s ({total_wall / rounds * 1e6:.2f} us a round), GPU "
      f"{sum(w['gpu'] for w in windows):.3f} s ({sum(w['gpu'] for w in windows) / rounds * 1e6:.2f} us a round, "
      f"busy {sum(w['gpu'] for w in windows) / total_wall:.0%}); {len(windows) - len(quiet)} windows with a resize "
      f"or capture ({events['resize']} resizes, {events['capture']} captures), left out below")
print(f"per round, us, over {len(quiet)} windows:")
wall = [w["wall"] / w["rounds"] * 1e6 for w in quiet]
gp = [w["gpu"] / w["rounds"] * 1e6 for w in quiet]
dist("wall", wall)
dist("GPU", gp)
dist("wall - GPU", [a - b for a, b in zip(wall, gp)])
if clock:
    dist("SM MHz", [w["mhz"] for w in quiet])
# per simulated second: does the GPU time follow the network's activity?
print("per simulated second: median GPU, wall per round (us)")
secs = {}
for w in quiet:
    secs.setdefault(int((w["t"] - 1e-6) // 1000), []).append(w)  # (a window by the second it ends in)
for s_, ws in sorted(secs.items()):
    print(f"  {s_:3d}-{s_ + 1:<3d} s  GPU {st.median(w['gpu'] / w['rounds'] * 1e6 for w in ws):6.2f}  "
          f"wall {st.median(w['wall'] / w['rounds'] * 1e6 for w in ws):6.2f}")
# the GPU time's histogram (modes), and the clock and wall in each bin
lo = HIST * int(min(gp) / HIST)
bins = {}
for w, g in zip(quiet, gp):
    bins.setdefault(int((g - lo) / HIST), []).append(w)
print(f"GPU per round, histogram ({HIST} us bins): count, median wall, median MHz")
for b in range(max(bins) + 1):
    ws = bins.get(b, [])
    if not ws:
        continue
    bar = "#" * max(1, round(60 * len(ws) / len(quiet)))
    print(f"  {lo + b * HIST:6.2f} {len(ws):5d}  wall {st.median(w['wall'] / w['rounds'] * 1e6 for w in ws):6.2f}  "
          f"{st.median(w['mhz'] for w in ws):5.0f} MHz  {bar}")

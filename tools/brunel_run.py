"""Brunel (2000) model A (test/networks/Brunel): a run's rates, ISI irregularity and synchrony, and its speed.

    python tools/brunel_run.py [--N=12500] [--K=...] [--T=400] [--flight=0.25] [--graph [--window=100] [--owner=OW] [--maxnreg=R]]
                               [--unfused]

--owner: delivery's owner width for the queue populations (PopulationRuntime.owner_width). --graph: captured
windows of --window rounds (Network.step) after the first step, nothing read back -- the speed alone: T in windows twice, the first a warm-up, so the timed pass replays its windows' graphs (a window's
shape captured anew costs ~6 ms a round -- a 532-round window ~3.4 s, Brunel 10k on the 4090: timed, it hid a
~300 us round, 2026-11-30); the timed pass's captures reported; --unfused: a round's populations each its own kernel (build's default: fused,
Network.fuse_rounds).

Steps of D (1.5 ms), every population's spikes collected from its history after each; after a 50 ms transient:
rates
(E, I, the Poisson sources against eta nu_thr), the mean CV of 2000 neurons' ISIs, the population activity's
std / mean in 1 ms bins and its strongest frequencies. Compare: tools/brunel_reference.py (time-driven).
"""

import os
import sys
import time

sys.path[:0] = [os.getcwd()]
import torch

from test.networks.Brunel import build, theory

opts = {a.split("=")[0][2:]: a.split("=")[1] for a in sys.argv if a.startswith("--") and "=" in a}
N, T = int(opts.get("N", 12500)), float(opts.get("T", 400.0))
K = int(opts["K"]) if "K" in opts else None
FLIGHT = float(opts["flight"]) if "flight" in opts else None  # (the arenas' start, ring_in_flight)
GRAPH, UNFUSED = "--graph" in sys.argv, "--unfused" in sys.argv
WINDOW = int(opts.get("window", 100))
D, T0 = 1.5, 50.0

t_build = time.time()
from test.networks.Brunel import description
network, pops = build(N, K=K, desc=description)
network.step_window = WINDOW
if FLIGHT is not None:  # (a population's setting, read when its runtime connects: before the first run)
    for p in pops.values():
        p.ring_in_flight = FLIGHT
if UNFUSED:
    network.fuse_rounds = False
t_build = time.time() - t_build
print("theory", theory(N, K=K), {k: len(p.shape) for k, p in pops.items()})
spikes, read = {k: [] for k in pops}, {k: 0 for k in pops}
t_first = time.time()
if GRAPH:  # (straight into a window: every runtime built, the fused kernel compiled -- its rounds aligned from t = 0)
    network.step(rounds=WINDOW)
else:
    network.step(D)  # (every runtime built, every kernel compiled)
torch.cuda.synchronize()
t_first = time.time() - t_first
links = sum(len(c.fabric.topology) for p in pops.values() for c in p.incoming)
# recurrent: between populations that receive input themselves -- not the Poisson drive's (P -> E, I: explicit
# links here, C_ext = C_E a neuron; other simulators' Brunel drives each neuron from a device, no synapses)
recurrent = sum(len(c.fabric.topology) for p in pops.values() for c in p.incoming if c._source.incoming)
print(f"build {t_build:.1f} s (topologies), first {'window' if GRAPH else 'step'} {t_first:.1f} s (simulation "
      f"topologies, runtimes, compile); "
      f"{links / 1e9:.3f} G links ({recurrent / 1e9:.3f} G recurrent); "
      f"GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
if GRAPH and ("owner" in opts or "maxnreg" in opts):  # (compiled in the warm-up)
    for p in pops.values():
        if "owner" in opts and p.runtime.queues:  # (delivery's owner width for the queue populations)
            p.runtime.owner_width = int(opts["owner"])
        if "maxnreg" in opts:  # (a probe only: NVIDIA's registers a thread at most -- what an occupancy would give)
            p.runtime.maxnreg = int(opts["maxnreg"])
    network.executor.fused, network.executor.graphs = None, {}
if GRAPH:
    def windows(t_end):
        while network.time < t_end - 1e-6 and network.step(rounds=WINDOW):
            pass

    windows(network.time + T)  # (warm-up: the windows' shapes captured, compiled)
    torch.cuda.synchronize()
    sz0 = {k: (len(p.runtime.sizer.resizes), len(p.runtime.sizer.stops)) for k, p in pops.items()}
    t0, ts, r0, c0 = time.time(), network.time, network.round_id, network.executor.captures
    windows(ts + T)
    torch.cuda.synchronize()
    wall = time.time() - t0
    captures = network.executor.captures - c0
    resized = sum(len(p.runtime.sizer.resizes) - sz0[k][0] for k, p in pops.items())
    stopped = sum(len(p.runtime.sizer.stops) - sz0[k][1] for k, p in pops.items())
    for p in pops.values():
        p.check()
    sim = network.time - ts
    print(f"graph: simulated {sim:.1f} ms in {wall:.2f} s ({1000 * wall / sim:.2f} ms wall per ms, "
          f"{1e6 * wall / max(network.round_id - r0, 1):.0f} us per round, {network.round_id - r0} rounds, "
          f"{captures} captures, {resized} resizes, {stopped} runs stopped); runs",
          {k: p.runtime.runs_made() for k, p in pops.items()})
    import resource
    print(f"memory: GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, host peak "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB")
    # the fused kernel: what fits on the GPU at once against the round's programs (waves)
    fused = network.executor.fused_round()
    if fused is not None:
        import ctypes
        c, props = fused.compiled, torch.cuda.get_device_properties(0)
        warps = c.metadata.num_warps
        # the driver's own count (shared memory as the launch's dynamic size; its per-block reservation, 1 KiB on
        # sm_80+, counted -- a quotient of the sizes alone misses it: 3 x 32.7 KiB "fit" 100 KiB, 3 x 33.7 don't)
        per_sm = ctypes.c_int(0)
        ctypes.CDLL("libcuda.so.1").cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(per_sm), ctypes.c_void_p(c.function), 32 * warps, ctypes.c_size_t(c.metadata.shared))
        fit = per_sm.value * props.multi_processor_count
        progs = {next(k for k, p in pops.items() if p.runtime is rt): rt.n_groups for rt in fused.runtimes}  # (grid order)
        print(f"kernel: {c.n_regs} registers ({c.n_spills} spills), {c.metadata.shared / 1024:.1f} KiB shared -> "
              f"{per_sm.value} a multiprocessor, {fit} programs at once; programs {progs} (E + I {progs['E'] + progs['I']})")
    # the activity right after the timed pass (untimed): --sample ms in windows short enough that every run's
    # history header is still there when the window ends (a run's slot readable for K - 2 further runs:
    # naer2/history.py) -- each run's spike count, the header's word 2
    SAMPLE = float(opts.get("sample", 150.0))
    depth = min(p.runtime.history.K for p in pops.values())
    counts, seen = {k: [] for k in pops}, {k: set() for k in pops}
    for k, p in pops.items():  # (the runs before the sample)
        seen[k] = {r for r, _ in p.runtime.history.header[:, [0, 2]].tolist()}
    t_end = network.time + SAMPLE
    while network.time < t_end - 1e-6:
        if not network.step(rounds=max(depth - 2, 1)):
            break
        torch.cuda.synchronize()
        for k, p in pops.items():
            for r, n in p.runtime.history.header[:, [0, 2]].tolist():
                if r > 0 and r not in seen[k]:  # (0: a slot cleared ahead for its next run)
                    seen[k].add(r)
                    counts[k].append(n)
    rates = {k: sum(v) / len(pops[k].shape) / (SAMPLE / 1000) for k, v in counts.items()}
    print(f"activity over the next {SAMPLE:.0f} ms: " + ", ".join(
        f"{k} {rates[k]:.1f} Hz (most in a run: {max(v, default=0) / len(pops[k].shape):.1%} of its neurons, "
        f"{len(v)} runs)" for k, v in counts.items()))
    sys.exit(0)
t0, t = time.time(), D
while t < T - 1e-9:
    network.step(D)
    t += D
    for k, p in pops.items():
        rt = p.runtime
        rt.settle()
        last = network.position(p).run_id  # (the device's last run: the window's plan is committed further)
        for run in range(read[k] + 1, last + 1):
            spikes[k] += rt.history.spikes(run)
        read[k] = last
torch.cuda.synchronize()
wall = time.time() - t0
for p in pops.values():
    p.check()
print(f"simulated {t - D:.1f} ms in {wall:.1f} s ({1000 * wall / (t - D):.1f} ms wall per ms); runs",
      {k: network.position(p).run_id for k, p in pops.items()})
for k in ("E", "I", "P") if t > T0 + 10 else ():  # (statistics only past the transient)
    n = len(pops[k].shape)
    times = torch.tensor([e for e, _ in spikes[k]])
    nodes = torch.tensor([j for _, j in spikes[k]])
    m = times >= T0
    print(f"{k}: rate {float(m.sum()) / n / ((t - T0) / 1000):.2f} Hz", end="")
    if k == "P":
        print()
        continue
    cvs = []
    for j in range(min(n, 2000)):
        tj = torch.sort(times[m & (nodes == j)]).values
        if len(tj) >= 4:
            isi = tj.diff()
            cvs.append(float(isi.std() / isi.mean()))
    act = torch.histc(times[m], bins=int(t - T0), min=T0, max=t)
    spec = torch.fft.rfft(act - act.mean()).abs()
    f = torch.fft.rfftfreq(len(act), d=1e-3)
    top = torch.argsort(spec, descending=True)[:3]
    print(f", CV(ISI) {sum(cvs) / max(len(cvs), 1):.2f}, activity std/mean {float(act.std() / act.mean()):.2f}, "
          f"peaks {[round(float(f[i])) for i in top]} Hz")

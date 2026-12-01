"""Brunel (2000) model A (test/networks/Brunel): a run's rates, ISI irregularity and synchrony, and its speed.

    python tools/brunel_run.py [--N=12500] [--K=...] [--T=400] [--flight=0.25] [--graph [--window=100] [--owner=OW]]
                               [--unfused]

--owner: delivery's owner width for the queue populations (PopulationRuntime.owner_width). --graph: captured
windows of --window rounds (Network.run_graph) after the first step, nothing read back -- the speed alone: T in windows twice, the first a warm-up, so the timed pass replays its windows' graphs (a window's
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
desc = dict(description, **({"ring_in_flight": FLIGHT} if FLIGHT is not None else {}))
network, pops = build(N, K=K, desc=desc)
if UNFUSED:
    network.fuse_rounds = False
t_build = time.time() - t_build
print("theory", theory(N, K=K), {k: len(p.shape) for k, p in pops.items()})
spikes, read = {k: [] for k in pops}, {k: 0 for k in pops}
t_first = time.time()
if GRAPH:  # (straight into a window: every runtime built, the fused kernel compiled -- its rounds aligned from t = 0)
    network.run_graph(max_launches=WINDOW)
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
if GRAPH and "owner" in opts:  # (delivery's owner width for the queue populations: compiled in the warm-up)
    for p in pops.values():
        if p.runtime.queues:
            p.runtime.owner_width = int(opts["owner"])
    network.executor.fused, network.executor.graphs = None, {}
if GRAPH:
    def windows(t_end):
        while network.t < t_end - 1e-6 and network.run_graph(max_launches=WINDOW):
            pass

    windows(network.t + T)  # (warm-up: the windows' shapes captured, compiled)
    torch.cuda.synchronize()
    t0, ts, r0, c0 = time.time(), network.t, network.round_id, network.executor.captures
    windows(ts + T)
    torch.cuda.synchronize()
    wall = time.time() - t0
    captures = network.executor.captures - c0
    for p in pops.values():
        p.check()
    sim = network.t - ts
    print(f"graph: simulated {sim:.1f} ms in {wall:.2f} s ({1000 * wall / sim:.2f} ms wall per ms, "
          f"{1e6 * wall / max(network.round_id - r0, 1):.0f} us per round, {network.round_id - r0} rounds, "
          f"{captures} captures); runs",
          {k: p.runtime.runs_made() for k, p in pops.items()})
    import resource
    print(f"memory: GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, host peak "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB")
    sys.exit(0)
t0, t = time.time(), D
while t < T - 1e-9:
    network.step(D)
    t += D
    for k, p in pops.items():
        rt = p.runtime
        rt.settle()
        for run in range(read[k] + 1, rt.run_id + 1):
            spikes[k] += rt.history.spikes(run)
        read[k] = rt.run_id
torch.cuda.synchronize()
wall = time.time() - t0
for p in pops.values():
    p.check()
print(f"simulated {t - D:.1f} ms in {wall:.1f} s ({1000 * wall / (t - D):.1f} ms wall per ms); runs",
      {k: p.runtime.run_id for k, p in pops.items()})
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

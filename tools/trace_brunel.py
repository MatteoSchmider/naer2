"""Where a fused Brunel round's GPU time goes, from the kernels' own stamps (naer2/trace.py): every program of
the round's fused kernel -- each population's share -- on one wall-clock axis, and each program's phases.

    python tools/trace_brunel.py [--N=12500] [--rounds=60] [--warm=100] [--level=1|2|3] [--cap=4096] [--G=256] [--maxnreg=R] [--owner=OW]
                                 [--intervals]

Brunel (test/networks/Brunel) runs in captured windows from its start (Network.run_graph: one fused kernel a
round), --warm rounds untraced past the transient; then traced, one round a window (a 1-round window's graph:
the same fused kernel, replayed), --rounds of them, each read back after its window. Brunel's activity
oscillates (a round's span ~10x from quiet to burst): what throughput sees is the mean, so reported are means over
the rounds, with the span's spread:
  the round        its span (first program's start -> last's end), how busy the GPU is (the union of all
                   programs), the most programs alive at once against what fits (the compiled kernel's
                   registers, shared memory)
  per population   programs, when they start and end in the round (p50 / p90 / max, from the round's start:
                   the spread across programs), a program's duration, its spikes pulled, merge batches,
                   segments merged
  phases           the round's last-finishing program's, and every program's share of all cycles
                   (--level 2 also splits the pull: per source run its histogram, ranking, append)
  intervals        (--intervals) every pair of consecutive stamps: how often a program passes it, how long
                   each time, the second stamp's value -- --level 3 stamps inside the append, the merge, the walk
"""

import os
import statistics as st
import sys
from collections import defaultdict

sys.path[:0] = [os.getcwd()]
import torch

from test.networks.Brunel import build, description

opts = {a.split("=")[0][2:]: a.split("=")[1] for a in sys.argv if a.startswith("--") and "=" in a}
N, ROUNDS, WARM = int(opts.get("N", 12500)), int(opts.get("rounds", 60)), int(opts.get("warm", 100))
LEVEL, CAP = int(opts.get("level", 1)), int(opts.get("cap", 4096))
G = int(opts["G"]) if "G" in opts else None
MAXNREG = int(opts["maxnreg"]) if "maxnreg" in opts else None  # (NVIDIA: registers a thread at most)
OWNER = int(opts["owner"]) if "owner" in opts else None  # (the queue populations' delivery owner width)
US = 0.01  # the wall-clock stamps' tick: 10 ns
med = st.median

network, pops = build(N, desc=dict(description, **({"group_size": G} if G else {})))
network.run_graph(max_launches=WARM)  # (every runtime built, the fused kernel compiled: rounds aligned from t = 0)
torch.cuda.synchronize()
for p in pops.values():
    p.runtime.set_trace(CAP, level=LEVEL)
    if MAXNREG:
        p.runtime.maxnreg = MAXNREG
    if OWNER is not None and p.runtime.queues:
        p.runtime.owner_width = OWNER
if MAXNREG:
    network.executor.fused = None  # (the fused round rebuilt: it takes the runtimes' compile options)
network.executor.graphs = {}  # (the windows captured anew: the traced kernel)
for _ in range(3):  # (the traced kernel compiled, its 1-round window captured)
    network.run_graph(max_launches=1)
torch.cuda.synchronize()
fused = network.executor.fused_round()
if fused is None or not fused.covers([p.runtime for p in pops.values()]):
    sys.exit("no fused round over every population: nothing to trace as one kernel")
order = [next(k for k, p in pops.items() if p.runtime is rt) for rt in fused.runtimes]  # (the grid's order)

rounds = []
for _ in range(ROUNDS):
    for p in pops.values():
        p.runtime.trace.buf.zero_()
    network.run_graph(max_launches=1)  # (a replay: fused.launches counts the capture only)
    torch.cuda.synchronize()
    rd = {k: [q for q in pops[k].runtime.traced() if q["end"] > 0] for k in order}
    if any(len(rd[k]) != pops[k].runtime.n_groups for k in order):
        sys.exit("a traced round: not every program of the fused kernel stamped its trace "
                 + str({k: (len(rd[k]), pops[k].runtime.n_groups) for k in order}))
    rounds.append(rd)
for p in pops.values():
    p.check()


def union(intervals):
    total, end = 0, None
    for s, e in sorted(intervals):
        if end is None or s > end:
            total, end = total + e - s, e
        elif e > end:
            total, end = total + e - end, e
    return total


def most_alive(intervals):
    a = m = 0
    for _, d in sorted([(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals]):
        a += d
        m = max(m, a)
    return m


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


# the queue path's stamps (naer2/transpiler/templates/fused.py: _pull, _deliver, _emit_close)
PHASES = {("start", "pulled"): "pull", ("pulled", "state"): "state loads",
          ("start", "runs"): "pull: first reads", ("runs", "spikes"): "pull: spike loads",
          ("appended", "spikes"): "pull: next block + append", ("spikes", "found"): "pull: directory",
          ("found", "appended"): "pull: decode", ("appended", "pulled"): "pull: append",
          ("runs", "pulled"): "pull: close",
          ("state", "streamed"): "merge", ("walked", "streamed"): "merge", ("streamed", "walked"): "walk",
          ("walked", "delivered"): "queue release", ("state", "slot"): "deliver (no input)",
          ("slot", "delivered"): "deliver (no input)", ("state", "delivered"): "deliver (nothing)",
          ("delivered", "sent"): "update + send", ("sent", "end"): "close"}


def phases(events):
    out = defaultdict(int)
    for (a, _, ca), (b, _, cb) in zip(events, events[1:]):
        out[PHASES.get((a, b), f"{a}->{b}")] += cb - ca
    return out


props = torch.cuda.get_device_properties(0)
c = fused.compiled
threads = 32 * fused.num_warps
regs, smem = getattr(c, "n_regs", 0), c.metadata.shared
smem_sm = getattr(props, "shared_memory_per_multiprocessor", 0)
fit = min(props.max_threads_per_multi_processor // threads,
          props.regs_per_multiprocessor // max(regs * threads, 1) if regs else 99,
          smem_sm // smem if smem else 99)
print(f"{props.name}: Brunel N={N} G={pops[order[0]].runtime.group_size}, fused kernel {fused.n_programs} programs ("
      + ", ".join(f"{k} {pops[k].runtime.n_groups}" for k in order)
      + f"), {fused.num_warps} warps, {regs} registers ({getattr(c, 'n_spills', 0)} spills), {smem / 1024:.1f} KiB shared -> {fit} a multiprocessor, "
        f"{fit * props.multi_processor_count} at once on {props.multi_processor_count}; trace level {LEVEL}, "
        f"{ROUNDS} rounds\n")

span, busy, alive = [], [], []
for rd in rounds:
    iv = [(q["start"], q["end"]) for ps in rd.values() for q in ps]
    span.append((max(e for _, e in iv) - min(s for s, _ in iv)) * US)
    busy.append(union(iv) * US)
    alive.append(most_alive(iv))
print(f"ROUND (us): span mean {st.mean(span):.1f} (min {min(span):.1f}, median {med(span):.1f}, max {max(span):.1f}), "
      f"GPU busy {st.mean(busy):.1f}, "
      f"programs alive at most {max(alive)}")

print(f"\nPER POPULATION, us from the round's start (mean over rounds)")
print(f"  {'pop':4s} {'progs':>5s} {'start p50/p90/max':>19s} {'end p50/p90/max':>19s} {'dur p50/max':>13s} "
      f"{'MHz':>5s} {'spikes':>7s} {'batches':>7s} {'segments':>8s}")
totals = {k: defaultdict(int) for k in order}
crit, clock, ends = defaultdict(lambda: defaultdict(list)), {}, defaultdict(int)
for k in order:
    cols, mhz = defaultdict(list), []
    for rd in rounds:
        t0 = min(q["start"] for ps in rd.values() for q in ps)
        ps = rd[k]
        if not ps:
            continue
        s_ = [(q["start"] - t0) * US for q in ps]
        e_ = [(q["end"] - t0) * US for q in ps]
        d_ = [(q["end"] - q["start"]) * US for q in ps]
        for name, v in (("s50", pct(s_, .5)), ("s90", pct(s_, .9)), ("smax", max(s_)), ("e50", pct(e_, .5)),
                        ("e90", pct(e_, .9)), ("emax", max(e_)), ("d50", pct(d_, .5)), ("dmax", max(d_))):
            cols[name].append(v)
        ev = [q["events"] for q in ps]
        cols["spikes"].append(sum(x for e in ev for t, x, _ in e if t == "pulled") / len(ps))
        cols["batches"].append(sum(1 for e in ev for t, _, _ in e if t == "streamed") / len(ps))
        cols["segments"].append(sum(x for e in ev for t, x, _ in e if t == "streamed") / len(ps))
        for q in ps:
            if q["end"] > q["start"] and q["events"]:
                mhz.append(q["events"][-1][2] / ((q["end"] - q["start"]) * US))
            for key, cyc in phases(q["events"]).items():
                totals[k][key] += cyc
        last = max(ps, key=lambda q: q["end"])
        for key, cyc in phases(last["events"]).items():
            crit[k][key].append(cyc)
    if not cols:
        print(f"  {k:4s} (no traced programs)")
        continue
    f = med(mhz) if mhz else 1
    m = {n: st.mean(v) for n, v in cols.items()}
    print(f"  {k:4s} {len(rounds[0][k]):5d} {m['s50']:6.1f}/{m['s90']:5.1f}/{m['smax']:6.1f} "
          f"{m['e50']:6.1f}/{m['e90']:5.1f}/{m['emax']:6.1f} {m['d50']:6.1f}/{m['dmax']:6.1f} {f:5.0f} "
          f"{m['spikes']:7.1f} {m['batches']:7.1f} {m['segments']:8.1f}")
    clock[k] = f

for rd in rounds:  # which population's program ends the round
    last = max(order, key=lambda k: max((q["end"] for q in rd[k]), default=0))
    ends[last] += 1
print("  the round's last program: " + ", ".join(f"{k} {ends[k]}/{ROUNDS}" for k in order))

print("\nPHASES, us a round (mean; cycles at the programs' median clock)")
for k in order:
    if not crit[k]:
        continue
    f = clock[k]
    top = sorted(((key, sum(v) / ROUNDS / f) for key, v in crit[k].items()), key=lambda kv: -kv[1])
    print(f"  {k:4s} last-finishing program: " + ", ".join(f"{a} {v:.1f}" for a, v in top if v >= 0.05))
    tot = sum(totals[k].values()) or 1
    print(f"  {'':4s} all programs' cycles:   " + ", ".join(
        f"{a} {v / tot:.0%}" for a, v in sorted(totals[k].items(), key=lambda kv: -kv[1]) if v / tot >= 0.01))
dropped = sum(q["dropped"] for rd in rounds for ps in rd.values() for q in ps)
if dropped:
    print(f"\n({dropped} events past --cap={CAP} dropped: raise it)")

if "--intervals" in sys.argv:  # (every consecutive pair of stamps: how often, how long, the second's value)
    print("\nINTERVALS between consecutive stamps, per program and round (mean over programs and rounds): "
          "occurrences, us each, us in all, the second stamp's value (mean)")
    for k in order:
        if not crit[k]:
            continue
        f = clock[k]
        agg = defaultdict(lambda: [0, 0, 0])  # (a, b) -> [count, cycles, value]
        n_prog = 0
        for rd in rounds:
            for q in rd[k]:
                n_prog += 1
                ev = q["events"]
                for (a, _, ca), (b, vb, cb) in zip(ev, ev[1:]):
                    e = agg[(a, b)]
                    e[0] += 1
                    e[1] += cb - ca
                    e[2] += vb
        print(f"  {k}")
        for (a, b), (n, cyc, v) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
            if cyc / n_prog / f < 0.05:
                continue
            print(f"    {a:>11s} -> {b:<11s} {n / n_prog:7.2f} x {cyc / n / f:7.3f} us = {cyc / n_prog / f:7.2f} us"
                  f"   value {v / n:9.1f}")

"""An independent time-driven reference for Brunel (2000) model A: plain torch, a fixed step dt -- the
grid-based simulation that approaches the exact event-driven one (test/networks/Brunel) as dt -> 0.

    python tools/brunel_reference.py [--N=12500] [--T=400] [--dt=0.05] [--shared] [--seed=1]

N neurons (80% E), fixed in-degree C_E = 0.1 N_E from E, C_I = C_E / 4 from I (with replacement), delay D for
every link; g 5, eta 2 (the AI state). The external drive: independent Poisson counts per neuron and step
(default), or --shared: naer2's -- a population P of N_E Poisson sources at eta nu_thr, each neuron C_E links
from it (fixed in-degree, delay D like every link): neurons share drive the way naer2's Brunel does.
Inputs are gathered per target (a [N, C] index matrix, in row chunks), so N up to ~100k fits a 24 GiB GPU.
Reports the rates in 100 ms bins (a runaway's onset), then rates, CV(ISI), activity std/mean past 50 ms.

dt 0.05, 400 ms, N 12500 (780M): E 37.60 Hz, I 37.78 Hz, CV(ISI) 0.42, activity std/mean 0.51-0.53; naer2
(tools/brunel_run.py, the same model): 37.67 / 37.92 Hz, CV 0.44, 0.59-0.60.
"""
import math
import sys
import time

import torch

opts = {a.split("=")[0][2:]: a.split("=")[1] for a in sys.argv if a.startswith("--") and "=" in a}
N, T, dt = int(opts.get("N", 12500)), float(opts.get("T", 400.0)), float(opts.get("dt", 0.05))
SHARED, seed = "--shared" in sys.argv, int(opts.get("seed", 1))
dev = "cuda"
g, eta, J, D, tau, theta, Vr, tref = 5.0, 2.0, 0.1, 1.5, 20.0, 20.0, 10.0, 2.0
NE = round(0.8 * N)
NI = N - NE
CE = round(0.1 * NE)
CI = max(round(0.25 * CE), 1)
gen = torch.Generator(device=dev).manual_seed(seed)
CH = max(1, (1 << 27) // (CE + CI + (CE if SHARED else 0)))  # (rows a chunk: ~128M gathered links)
# per target its sources: E then I (recurrent), P (shared drive) -- int32, on the device
src_rec = torch.cat([torch.randint(0, NE, (N, CE), generator=gen, device=dev, dtype=torch.int32),
                     torch.randint(NE, N, (N, CI), generator=gen, device=dev, dtype=torch.int32)], 1)
src_ext = torch.randint(0, NE, (N, CE), generator=gen, device=dev, dtype=torch.int32) if SHARED else None
nu_ext = eta * theta / (J * CE * tau)  # per ms, per external source
V = torch.rand(N, generator=gen, device=dev) * theta
ref_until = torch.zeros(N, device=dev)
dsteps = round(D / dt)
buf = torch.zeros(dsteps, N, device=dev)  # recurrent (and shared external) input arriving per step
decay = math.exp(-dt / tau)
w_rec = torch.cat([torch.full((CE,), J), torch.full((CI,), -g * J)]).to(dev)


def gather(s_rec, s_ext):
    """Every target's input from the spikes s (0/1 floats over the sources): its sources' weights summed."""
    out = torch.empty(N, device=dev)
    for r0 in range(0, N, CH):
        r1 = min(N, r0 + CH)
        x = (s_rec[src_rec[r0:r1].long()] * w_rec).sum(1)
        if s_ext is not None:
            x += J * s_ext[src_ext[r0:r1].long()].sum(1)
        out[r0:r1] = x
    return out


spk_t, spk_i = [], []
bins = [0, 0]  # (E, I spikes in the current 100 ms)
t0 = time.time()
n_steps = round(T / dt)
lam_ext = nu_ext * dt  # (a P source's spikes a step, shared; independent: CE of them per neuron)
for n in range(n_steps):
    t = (n + 1) * dt
    inp = buf[n % dsteps].clone()
    buf[n % dsteps] = 0
    if not SHARED:
        inp += J * torch.poisson(torch.full((N,), CE * lam_ext, device=dev), generator=gen)
    active = t > ref_until
    V = torch.where(active, V * decay + inp, V)
    fired = active & (V >= theta)
    V = torch.where(fired, torch.full_like(V, Vr), V)
    ref_until = torch.where(fired, t + tref, ref_until)
    p_fired = (torch.rand(NE, generator=gen, device=dev) < lam_ext).float() if SHARED else None
    if bool(fired.any()) or SHARED:
        buf[(n + dsteps) % dsteps] += gather(fired.float(), p_fired)  # arrives D later
        idx = fired.nonzero().flatten()
        spk_t.append(torch.full((len(idx),), t, device=dev))
        spk_i.append(idx)
    if (n + 1) % round(100 / dt) == 0:
        f = torch.cat(spk_i[-round(100 / dt):]) if spk_i else torch.zeros(0, device=dev)
        times = torch.cat(spk_t[-round(100 / dt):]) if spk_t else torch.zeros(0, device=dev)
        m = times > t - 100
        print(f"  t {t:7.1f} ms: E {int(((f < NE) & m).sum()) / NE / 0.1:7.1f} Hz, "
              f"I {int(((f >= NE) & m).sum()) / NI / 0.1:7.1f} Hz   ({time.time() - t0:.0f} s)", flush=True)
torch.cuda.synchronize()
times = torch.cat(spk_t).cpu()
nodes = torch.cat(spk_i).cpu()
print(f"N {N} (C_E {CE}, C_I {CI}), {'shared' if SHARED else 'independent'} drive, dt {dt}: {T:.0f} ms simulated "
      f"in {time.time() - t0:.1f} s")
for name, lo, hi in (("E", 0, NE), ("I", NE, N)):
    m = (nodes >= lo) & (nodes < hi) & (times >= 50.0)
    rate = int(m.sum()) / (hi - lo) / ((T - 50.0) / 1000)
    cvs = []
    tt, nn = times[m], nodes[m]
    for j in range(lo, lo + 2000):
        tj = tt[nn == j]
        if len(tj) >= 4:
            isi = tj.diff()
            cvs.append(float(isi.std() / isi.mean()))
    act = torch.histc(tt, bins=int(T - 50), min=50.0, max=T)
    print(f"{name}: rate {rate:.2f} Hz, CV(ISI) {sum(cvs) / max(len(cvs), 1):.2f}, "
          f"activity std/mean {float(act.std() / act.mean()):.2f}")

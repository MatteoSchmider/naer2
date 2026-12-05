"""
Event-driven populations without a clock, behind homogeneous delays that share no grid -- the launches PD14 (every
population clocked at 0.1 ms) and Brunel (one delay, 1.5 ms) never make:

    S  --0.37-->  R1  --0.29-->
    S  --0.61-->  R2  --0.53-->  R3

S: periodic sources (test/nodes/periodic_source.py) with no timestep -- its clock derived, the smallest outgoing
delay (0.37): runs [0, 0.37), [0.37, 0.74), ..., every neuron spiking at its own phase, then every 1 ms. R1, R2,
R3: echoes (below) -- event-driven, no clock: their runs planned at every time an arrival could be due
(naer2/sim/scheduler.py: intake), gated (fused.py _gate_skip). One delay a connection: a queue each, exact
arrivals (fp32 e + D); R3 has two, merged by arrival. Connections one to one: R3's neuron i hears S's neuron i
twice a period, 0.66 and 1.14 ms after it spikes.

An echo spikes at every input, at its arrival (n2.spike(time) in receive), so every spike time downstream is the
source's plus the delays on its path -- a host reference in fp32 as the kernels add (_reference). Each
consumer's inputs are checked against it up to its last run's end (Network.position): their count, the last
one's time (exact), their times' sum, never a step back.

    python -m test.test_off_grid      the plan's first rounds: who runs when, how far, gated or not
"""

import math

import pytest
import torch

import naer2 as n2
from naer2.types import Region
from naer2.types.points import Points
from naer2.types.position import Position
from test.nodes import periodic_source

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a real GPU (CUDA/ROCm) to launch the kernels"
)

N, PERIOD = 64, 1.0
DELAYS = {("S", "R1"): 0.37, ("S", "R2"): 0.61, ("R1", "R3"): 0.29, ("R2", "R3"): 0.53}


@n2.pattern
def one_to_one(position: Position, source_region: Region, target_region=None) -> Region:
    """Source neuron i to target neuron i."""
    return Points(position.coords.reshape(1, -1).to(torch.int64))


@n2.node
class echo:
    """Event-driven (update() assigns nothing): every input echoed as a spike at its arrival; its inputs
    counted (n), their times summed (sum_t), the last one's kept (last), any arriving before the one before
    counted (back)."""

    def __init__(self):
        self.n: float = 0.0
        self.sum_t: float = 0.0
        self.last: float = -1.0
        self.back: float = 0.0

    def update(self, time: n2.time):
        pass

    def send(self, time: n2.time):
        pass

    def receive(self, time: n2.time, edge: n2.receives.edge, source: n2.receives.source):
        if time < self.last:
            self.back += 1.0
        self.last = time
        self.sum_t += time
        self.n += 1.0
        n2.spike(time)


def _phases(seed=0) -> torch.Tensor:
    return 0.05 + 0.9 * torch.rand(N, generator=torch.Generator().manual_seed(seed))


def _network(seed=0):
    torch.manual_seed(seed)
    pops = {"S": periodic_source(period=PERIOD) * N}
    pops["S"].next_spike = _phases(seed)
    for name in ("R1", "R2", "R3"):
        pops[name] = echo() * N
        pops[name].history_cap = 4 * N  # (R3: both inputs of a period in one run, now and then)
    for (a, b), d in DELAYS.items():
        (pops[a] >> one_to_one >> pops[b]).delay = d
    return pops["S"].network, pops


def _reference(until: float) -> dict:
    """Per consumer and neuron, its inputs' arrival times (fp32, as the kernels compute them) of every source
    spike before `until` -- S's: its phase, then every period (its state adding the period in fp32)."""
    f32 = lambda x: torch.tensor(x, dtype=torch.float32)  # noqa: E731
    spikes = {"S": []}
    for i, phase in enumerate(_phases().tolist()):
        e = f32(phase)
        while float(e) < until:
            spikes["S"].append((float(e), i))
            e = e + f32(PERIOD)
    arrivals = {}
    for (a, b), d in DELAYS.items():  # (in path order: R1, R2 before R3)
        got = [(float(f32(e) + f32(d)), i) for e, i in spikes[a]]
        arrivals.setdefault(b, []).extend(got)
        spikes[b] = spikes.get(b, []) + got  # (an echo: a spike at every arrival)
    return arrivals


def _state(pops) -> dict:
    for pop in pops.values():
        pop.check()
        pop.runtime.settle()
    return {(n, a): t.detach().cpu().clone() for n, p in pops.items() for a, t in p.runtime.state.items()}


def test_every_input_arrives_when_it_is_due():
    network, pops = _network()
    network.step(20.0)
    state = _state(pops)
    arrivals = _reference(25.0)
    assert pops["S"]._own_timestep() == pytest.approx(0.37) and pops["S"].timestep is None
    assert all(pops[n].runtime.queues for n in ("R1", "R2", "R3"))
    for name in ("R1", "R2", "R3"):
        end = network.position(pops[name]).t_end  # (its last run's: every arrival before it delivered)
        assert end is not None and end > 15.0, (name, end)
        due = [(t, i) for t, i in arrivals[name] if t < end - 1e-6]
        n, last, total = torch.zeros(N), torch.full((N,), -1.0), torch.zeros(N, dtype=torch.float64)
        for t, i in due:
            n[i] += 1
            last[i] = max(last[i], t)
            total[i] += t
        assert torch.equal(state[(name, "n")], n), name
        assert torch.equal(state[(name, "last")], last), name
        assert torch.allclose(state[(name, "sum_t")].double(), total, rtol=1e-5), name
        assert float(state[(name, "back")].sum()) == 0.0, name
        assert float(n.sum()) >= (15 if name != "R3" else 28) * N  # (most periods' inputs, so far)


def test_launches_are_off_any_grid():
    """The plan's rounds: S on its own 0.37 grid, the echoes wherever an arrival could be due -- S's run
    starts plus 0.37 (R1: S's grid again, its delay S's clock) or 0.61 (R2: off it), R3's from R1's and R2's
    (off it) -- every echo run gated, S's never."""
    network, pops = _network()
    names = {pop: name for name, pop in pops.items()}
    launches = network.plan(until=5.0)
    starts = {name: [] for name in pops}
    for launch in launches:
        for pop, t_start, t_end, gated in launch:
            starts[names[pop]].append(t_start)
            assert bool(gated) == (names[pop] != "S")
    assert starts["S"] == pytest.approx([0.37 * k for k in range(len(starts["S"]))])
    times = sorted({round(t, 9) for s in starts.values() for t in s})
    steps = {round(b - a, 9) for a, b in zip(times, times[1:])}
    assert len(steps) > 3 and min(steps) < 0.37  # (no common grid: rounds closer than S's and unevenly apart)
    off = lambda t: abs(t / 0.37 - round(t / 0.37)) > 1e-6  # noqa: E731
    assert not any(off(t) for t in starts["R1"])
    for name in ("R2", "R3"):
        assert sum(off(t) for t in starts[name]) >= len(starts[name]) - 1, name  # (all but the first, at 0)


@pytest.mark.parametrize("how", ["pieces", "short windows"])
def test_any_stepping_makes_the_same_rounds(how):
    """The same 20 ms in one step, in steps to uneven cut points (each step(cut - network.time): a step runs
    from where the simulation stands, its next round), or in windows of 7 rounds: the same rounds (every one
    starting before 20 ms, wherever the windows end), the same state -- bit for bit."""
    def run(cuts, window=128):
        network, pops = _network()
        network.step_window = window
        for cut in cuts:
            if cut > network.time:
                network.step(cut - network.time)
        assert network.time >= 20.0 - 1e-9
        return _state(pops)
    whole = run([20.0])
    if how == "pieces":
        other = run([0.05, 1.3, 1.67, 4.6, 5.21, 5.22, 9.6, 12.93, 20.0])
    else:
        other = run([20.0], window=7)
    for key in whole:
        assert torch.equal(whole[key], other[key]), key


def _print_plan(until: float = 3.0) -> None:
    network, pops = _network()
    names = {pop: name for name, pop in pops.items()}
    print(f"S's clock {pops['S']._own_timestep():g} ms (derived); delays {DELAYS}")
    for launch, t in zip(network.plan(until=until), network.last_plan_times):
        runs = ", ".join(f"{names[p]} [{a:.4f}, {b:.4f}){' gated' if g else ''}" for p, a, b, g in launch)
        print(f"  {t:8.4f}: {runs}")


if __name__ == "__main__":
    _print_plan()

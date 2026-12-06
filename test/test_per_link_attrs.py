"""
Several per-link attrs (D-7): a receive reading two edge attrs, each link's own -- next to variants reading one
(D-6), its slot the same one the two-attr variant's first uses:

    A  --a (weight, gain: per link)-------->
    C  --a (weight 0.5 constant, gain per link)-->  P
    B  --b (gain: per link)---------------->

Port a sums weight, gain and weight - gain apart (weight in [0, 1), gain in [2, 3): a mix-up of the two shows),
port b gain; each port counts its inputs. A's links stage two attrs, C's and B's one (gain -- C's weight is in
its code). At the end every target's sums against its own sources' fired links, each link once.

Through queues (one delay a connection) and the slotted ring (per-link delays); every source fires twice. The
slots staged in the inbox (they fit), or only each entry's reference, the slots loaded through it at receive
(attr_direct 0).
"""

import pytest
import torch

import naer2 as n2
from test.edges import static_synapse
from test.networks.PD14.connection import PD14_connection
from test.nodes import commanded

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a real GPU (CUDA/ROCm) to launch the kernels"
)

SIZES = {"A": 200, "B": 150, "C": 120}
N = 300


@n2.node(receive={"a": "recv_a", "b": "recv_b"})
class ab_ports:
    """Port a: its inputs' weight, gain and weight - gain summed apart; port b: its inputs' gain."""

    def __init__(self):
        self.n_a: float = 0.0
        self.w_a: float = 0.0
        self.g_a: float = 0.0
        self.d_a: float = 0.0
        self.n_b: float = 0.0
        self.g_b: float = 0.0

    def update(self, time: n2.time):
        pass

    def send(self, time: n2.time):
        pass

    def recv_a(self, time: n2.time, edge: n2.receives.edge, source: n2.receives.source):
        self.n_a += 1.0
        self.w_a += edge.weight
        self.g_a += edge.gain
        self.d_a += edge.weight - edge.gain

    def recv_b(self, time: n2.time, edge: n2.receives.edge, source: n2.receives.source):
        self.n_b += 1.0
        self.g_b += edge.gain


def _network(ring: str, seed=0):
    torch.manual_seed(seed)
    sources = {name: commanded() * n for name, n in SIZES.items()}
    P = ab_ports() * N
    conns = {
        "A": sources["A"] >> static_synapse(1.0) @ "a" @ PD14_connection(0.1) >> P,  # (its weight per link below)
        "B": sources["B"] >> static_synapse(1.0) @ "b" @ PD14_connection(0.1) >> P,
        "C": sources["C"] >> static_synapse(0.5) @ "a" @ PD14_connection(0.1) >> P,
    }
    conns["A"].weight = torch.rand(conns["A"].shape)
    for conn in conns.values():
        conn.gain = 2.0 + torch.rand(conn.shape)
    delays = {"A": 0.3, "B": 0.5, "C": 0.4}
    for name, conn in conns.items():
        if ring == "queues":
            conn.delay = delays[name]
        else:  # (per-link delays: 0.2 to 0.6 at 0.1 slots)
            g = torch.Generator().manual_seed(seed + ord(name))
            conn.delay = 0.2 + 0.1 * torch.randint(0, 5, conn.shape, generator=g).float()
    if ring == "slotted":
        P.resolution = 0.1
    for pop in sources.values():
        pop.timestep = 0.1
    return P.network, sources, P, conns


def _sum(conn, fired, values):
    """Per target: the sum of values (per link, canonical order) over the fired sources' links."""
    offs, tgt = conn.fabric.topology.source_offsets.cpu(), conn.fabric.topology.target_indices.long().cpu()
    out = torch.zeros(N, dtype=torch.float64)
    for i in fired.nonzero().flatten().tolist():
        out.index_add_(0, tgt[offs[i]:offs[i + 1]], values[offs[i]:offs[i + 1]].double())
    return out


@pytest.mark.parametrize("direct", [None, 0], ids=["staged", "referenced"])
@pytest.mark.parametrize("ring", ["queues", "slotted"])
def test_every_link_brings_its_own_attrs(ring, direct):
    network, sources, P, conns = _network(ring)
    P.attr_direct = direct
    # (the reference's values before the run: the canonical per-link tensors)
    n_links = {name: len(conn.fabric.topology) for name, conn in conns.items()}
    weight = {"A": conns["A"].fabric.weight.cpu(), "C": torch.full((n_links["C"],), 0.5)}
    gain = {name: conn.fabric.gain.cpu() for name, conn in conns.items()}
    g = torch.Generator().manual_seed(7)
    fired = {name: [torch.rand(n, generator=g) < 0.3, torch.rand(n, generator=g) < 0.2] for name, n in SIZES.items()}
    for burst in range(2):  # (each a command: consumed by the source's next run)
        for name, pop in sources.items():
            pop.fire_now = fired[name][burst].float()
        network.step(2.0)  # (every arrival in: at most 0.6 after its burst)
    for pop in [*sources.values(), P]:
        pop.check()
    kernel = P.runtime.kernel  # (three variants: A's two attrs, C's and B's one -- every link gain first)
    assert P.runtime.queues == (ring == "queues") and kernel.n_variants == 3
    assert P.runtime._nd == (2 if direct is None else direct)  # (staged by default)
    want = {key: torch.zeros(N, dtype=torch.float64) for key in ("n_a", "w_a", "g_a", "d_a", "n_b", "g_b")}
    for name in SIZES:
        for f in fired[name]:
            ones = torch.ones(n_links[name])
            if name == "B":
                want["n_b"] += _sum(conns[name], f, ones)
                want["g_b"] += _sum(conns[name], f, gain[name])
            else:
                want["n_a"] += _sum(conns[name], f, ones)
                want["w_a"] += _sum(conns[name], f, weight[name])
                want["g_a"] += _sum(conns[name], f, gain[name])
                want["d_a"] += _sum(conns[name], f, weight[name] - gain[name])
    assert float(want["n_a"].sum()) > 500 and float(want["n_b"].sum()) > 500
    for key, value in want.items():
        got = getattr(P, key).cpu().double()
        if key.startswith("n_"):
            assert torch.equal(got, value), key
        else:
            assert torch.allclose(got, value, rtol=1e-5, atol=1e-3), key

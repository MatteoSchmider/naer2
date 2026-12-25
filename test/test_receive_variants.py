"""
Receive variants (D-6): one consumer whose incoming connections run different receive code -- two ports, each its
own hook, and per port its own edge attr (a per-link tensor on one, a constant baked into the code on the other):

    A  --left  (per-link weight)-->
    B  --right (constant 2.0)----->  P
    C  --left  (per-link weight)-->

P counts each port's inputs apart and sums their weights; at the end every target's counts and sums are checked
against its own sources' links (the ones that fired, each link once). The connections are made A, B, C -- the
kernel numbers them grouped by variant (A, C | B), each link's code chosen by its connection.

Through queues (one delay a connection: 0.3, 0.5, 0.4) and through the slotted ring (per-link delays): every
source fires twice, at the start and halfway.

And variants of one port that differ in their constants alone (scalar weights): one code, the constant picked by the
link's connection -- two ports' never, however alike their code.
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


@n2.node(receive={"left": "recv_left", "right": "recv_right"})
class two_ports:
    """Two ports, each its own receive: inputs counted apart, their weights summed apart."""

    def __init__(self):
        self.n_left: float = 0.0
        self.w_left: float = 0.0
        self.n_right: float = 0.0
        self.w_right: float = 0.0

    def update(self, time: n2.time):
        pass

    def send(self, time: n2.time):
        pass

    def recv_left(self, time: n2.time, edge: n2.receives.edge, source: n2.receives.source):
        self.n_left += 1.0
        self.w_left += edge.weight

    def recv_right(self, time: n2.time, edge: n2.receives.edge, source: n2.receives.source):
        self.n_right += 1.0
        self.w_right += edge.weight


@n2.node(receive={"left": "recv_left", "right": "recv_right"})
class twin_ports:
    """Two ports, their code the same."""

    def __init__(self):
        self.total: float = 0.0

    def update(self, time: n2.time):
        pass

    def send(self, time: n2.time):
        pass

    def recv_left(self, time: n2.time, edge: n2.receives.edge, source: n2.receives.source):
        self.total += edge.weight

    def recv_right(self, time: n2.time, edge: n2.receives.edge, source: n2.receives.source):
        self.total += edge.weight


def _network(ring: str, seed=0):
    torch.manual_seed(seed)
    sources = {name: commanded() * n for name, n in SIZES.items()}
    P = two_ports() * N
    conns = {
        "A": sources["A"] >> static_synapse(1.0) @ "left" @ PD14_connection(0.1) >> P,
        "B": sources["B"] >> static_synapse(2.0) @ "right" @ PD14_connection(0.1) >> P,
        "C": sources["C"] >> static_synapse(1.0) @ "left" @ PD14_connection(0.1) >> P,
    }
    conns["A"].weight = torch.rand(conns["A"].shape)
    conns["C"].weight = 1.0 + torch.rand(conns["C"].shape)
    delays = {"A": 0.3, "B": 0.5, "C": 0.4}
    for name, conn in conns.items():
        if ring == "queues":
            conn.delay = delays[name]
        else:  # (per-link delays: 0.2 to 0.6 at 0.1 slots)
            g = torch.Generator().manual_seed(seed + len(name) + ord(name))
            conn.delay = 0.2 + 0.1 * torch.randint(0, 5, conn.shape, generator=g).float()
    if ring == "slotted":
        P.resolution = 0.1
    for pop in sources.values():
        pop.timestep = 0.1
    return P.network, sources, P, conns


def _links(conn, fired, values=None):
    """Per target: the links of the fired sources (and the sum of their values, per link)."""
    offs, tgt = conn.fabric.topology.source_offsets.cpu(), conn.fabric.topology.target_indices.long().cpu()
    n, s = torch.zeros(N, dtype=torch.float64), torch.zeros(N, dtype=torch.float64)
    for i in fired.nonzero().flatten().tolist():
        n.index_add_(0, tgt[offs[i]:offs[i + 1]], torch.ones(int(offs[i + 1] - offs[i]), dtype=torch.float64))
        if values is not None:
            s.index_add_(0, tgt[offs[i]:offs[i + 1]], values[offs[i]:offs[i + 1]].double())
    return n, s


@pytest.mark.parametrize("ring", ["queues", "slotted"])
def test_each_port_receives_its_own_connections(ring):
    network, sources, P, conns = _network(ring)
    g = torch.Generator().manual_seed(7)
    fired = {name: [torch.rand(n, generator=g) < 0.3, torch.rand(n, generator=g) < 0.2] for name, n in SIZES.items()}
    for burst in range(2):  # (each a command: consumed by the source's next run)
        for name, pop in sources.items():
            pop.fire_now = fired[name][burst].float()
        network.step(2.0)  # (every arrival in: at most 0.6 after its burst)
    for pop in [*sources.values(), P]:
        pop.check()
    assert P.runtime.queues == (ring == "queues")
    kernel = P.runtime.kernel  # (two variants -- left, right -- its plan's connections A, C | B)
    assert kernel.n_variants == 2 and kernel.conn_order == [0, 2, 1]
    assert kernel.edge_attrs == [("weight",), ("weight",), ()]
    want = {}
    for port, names in (("left", "AC"), ("right", "B")):
        n, w = torch.zeros(N, dtype=torch.float64), torch.zeros(N, dtype=torch.float64)
        for name in names:
            values = conns[name].fabric.weight.cpu() if port == "left" else \
                torch.full((len(conns[name].fabric.topology),), 2.0)
            for f in fired[name]:
                dn, dw = _links(conns[name], f, values)
                n, w = n + dn, w + dw
        want[port] = (n, w)
    for port in ("left", "right"):
        n, w = want[port]
        assert float(n.sum()) > 500, port
        assert torch.equal(getattr(P, f"n_{port}").cpu().double(), n), port
        assert torch.allclose(getattr(P, f"w_{port}").cpu().double(), w, rtol=1e-5, atol=1e-4), port


@pytest.mark.parametrize("delay", [0.3, None], ids=["queues", "slotted"])
def test_one_port_s_constants_share_its_code_two_ports_never(delay):
    torch.manual_seed(0)
    weights = {"A": 1.0, "B": 2.0, "C": 4.0}  # (exact sums in any order)
    sources = {name: commanded() * n for name, n in SIZES.items()}
    P = twin_ports() * N
    conns = {name: sources[name] >> static_synapse(weights[name]) @ port @ PD14_connection(0.1) >> P
             for name, port in (("A", "left"), ("B", "right"), ("C", "left"))}
    for conn in conns.values():
        conn.delay = delay if delay else 0.2 + 0.1 * torch.randint(0, 5, conn.shape).float()
    if not delay:
        P.resolution = 0.1
    fired = {name: torch.rand(n) < 0.4 for name, n in SIZES.items()}
    for name, pop in sources.items():
        pop.timestep = 0.1
        pop.fire_now = fired[name].float()
    P.network.step(2.0)
    for pop in [*sources.values(), P]:
        pop.check()
    kernel = P.runtime.kernel
    assert kernel.n_variants == 3 and kernel.conn_order == [0, 1, 2]
    for name in ("_receive", "_receive1"):  # (left: A and C, its body once, their weights picked; right: its own)
        code = kernel.source.split(f"def {name}(")[1].split("@gluon.jit")[0]
        assert code.count("is_target = ") == 2 and code.count("_c0 = ") == 1 and "_c1" not in code
        assert "1.0, 4.0)" in code and "+ 2.0" in code
    want = sum(weights[name] * _links(conns[name], fired[name])[0] for name in SIZES)
    assert float(want.sum()) > 1000
    assert torch.equal(P.total.cpu().double(), want)

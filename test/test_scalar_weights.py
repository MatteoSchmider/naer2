"""
Scalar edge attrs: a connection's weight one value for every link (conn.weight = 0.1) -- inlined into the receive
code as a literal (Fabric.constant_attrs), no per-link array; connections of different values are receive
variants (D-6): their code one, each one's literal picked by the link's connection. Brunel's (test/networks/Brunel/net.py: J, -g J) against the same network
with per-link tensors of those values: bit for bit (the literal is the float32 the tensor held). A scalar given to
an attr the edge's hooks assign would be shared by every link, updated atomically in memory -- not supported yet,
it raises.
"""

import itertools

import pytest
import torch

import naer2.population

from test.edges import plastic_synapse
from test.networks.Brunel import build
from test.networks.PD14.connection import PD14_connection
from test.networks.PD14.neuron import PD14_neuron

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a real GPU (CUDA/ROCm) to launch the kernels"
)


def _brunel(per_link: bool, ms: float = 60.0):
    naer2.population._SEEDS = itertools.count(1)  # (every build the same random streams: Population.seed)
    network, pops = build(2000)
    if per_link:  # (the same values, a tensor a connection: one staged per link)
        for pop in pops.values():
            for conn in pop.incoming:
                conn.weight = torch.full(conn.shape, conn.fabric.weight)
    network.step(ms)
    state = {}
    for name, pop in pops.items():
        pop.check()
        pop.runtime.settle()
        state.update({(name, a): t.detach().cpu().clone() for a, t in pop.runtime.state.items()})
    return state, pops


def test_scalar_weights_run_as_per_link_ones_bit_for_bit():
    scalar, pops = _brunel(per_link=False)
    tensor, pops_t = _brunel(per_link=True)
    for name in ("E", "I"):
        kernel = pops[name].runtime.kernel  # (J and -g J: two variants, one code; nothing per link)
        assert kernel.n_variants == 2 and kernel.edge_attr is None and kernel.edge_attrs == [(), (), ()]
        assert "_c0 = gl.where((v_conn >= 0) & (v_conn < 2), 0.1, -0.5)" in kernel.source
        receive1 = kernel.source.split("def _receive1(")[1].split("@gluon.jit")[0]
        assert receive1.count("gl.exp(") == 1  # (receive's code once)
        assert all(conn.fabric.sim.attr_stride == 0 and not conn.fabric.sim.attrs for conn in pops[name].incoming)
        assert pops_t[name].runtime.kernel.edge_attr == "weight"  # (the comparison's: a weight a link)
    assert float(scalar[("E", "V")].abs().sum()) > 0 and bool((scalar[("E", "t_ref_end")] > 0).any())  # (it fired)
    for key in scalar:
        assert torch.equal(scalar[key], tensor[key]), key


def test_a_scalar_on_an_attr_the_edge_updates_raises():
    """plastic_synapse's forward assigns its weight: one value for every link would be shared, read and written
    atomically -- not supported yet."""
    src, dst = PD14_neuron(K_cortical=2000) * 20, PD14_neuron(K_cortical=2000) * 30
    conn = src >> plastic_synapse(1.0, 0.5) @ PD14_connection(0.1) >> dst
    conn.weight = 0.2
    assert conn.fabric.dynamic_scalars == {"weight"} and "weight" not in conn.fabric.constant_attrs
    with pytest.raises(NotImplementedError, match="atomically"):
        dst.fused_kernel()

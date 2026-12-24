"""Fabric.simulation(): a connection's SimulationTopology for its consumer,
and the per-link attrs living there once it's built (naer2/fabric.py;
TODO.md, runtime integration step 2). On the CPU, through the DSL."""

import pytest
import torch

from test.edges import plastic_synapse
from test.networks.PD14.connection import PD14_connection
from test.networks.PD14.neuron import PD14_neuron


def _connection(edge=None, n_src=60, n_tgt=90):
    torch.manual_seed(0)
    src, dst = PD14_neuron(K_cortical=2000) * n_src, PD14_neuron(K_cortical=2000) * n_tgt
    conn = (src >> edge @ PD14_connection(0.2) >> dst) if edge is not None else (src >> PD14_connection(0.2) >> dst)
    return conn


def test_attrs_move_into_the_simulation_topology_and_read_back_canonical():
    conn = _connection()
    weight = torch.rand(conn.shape)
    conn.weight = weight
    sim = conn.fabric.simulation(90, 16, "cpu", attrs=["weight"])
    assert "weight" not in conn.fabric.state  # one home: the simulation topology
    assert list(sim.attrs) == ["weight"]
    assert torch.equal(conn.fabric.weight, weight)  # canonical order (one bucket: the topology's)
    assert sorted(sim.attrs["weight"].tolist()) == sorted(weight.tolist())  # simulation order inside
    assert "weight" in conn.fabric.tensor_attrs


def test_the_simulation_form_replaces_the_canonical_topology():
    """Built, the connection's topology is the simulation form (the canonical one not kept), answering
    the same: its links, their sources and targets."""
    conn = _connection()
    canonical = conn.fabric.topology
    offsets, targets = canonical.source_offsets.clone(), canonical.target_indices.clone()
    sim = conn.fabric.simulation(90, 16, "cpu")
    del canonical
    assert conn.fabric.topology is sim and conn.shape == (len(targets),)
    assert torch.equal(conn.fabric.topology.source_offsets, offsets)
    assert torch.equal(conn.fabric.topology.target_indices, targets)


def test_the_connection_keeps_no_pattern():
    """The pattern is the topology build's input only: nothing keeps it once the connection exists (a
    pattern holding a whole draw: freed with it)."""
    import gc
    import weakref
    torch.manual_seed(0)
    src, dst = PD14_neuron(K_cortical=2000) * 20, PD14_neuron(K_cortical=2000) * 30
    pattern = PD14_connection(0.2)
    ref = weakref.ref(pattern)
    conn = src >> pattern >> dst
    del pattern
    gc.collect()
    assert ref() is None and len(conn.fabric.topology) > 0


def test_assigning_writes_through_and_checks_the_shape():
    conn = _connection()
    conn.weight = torch.rand(conn.shape)
    conn.fabric.simulation(90, 16, "cpu", attrs=["weight"])
    new = torch.rand(conn.shape)
    conn.weight = new
    assert torch.equal(conn.fabric.weight, new)
    with pytest.raises(ValueError, match="one per link"):
        conn.fabric.weight = torch.rand(3)


def test_a_scalar_edge_attr_is_broadcast_to_every_link():
    conn = _connection(plastic_synapse(0.75, 0.1))
    conn.fabric.simulation(90, 16, "cpu", attrs=["weight"])
    assert torch.all(conn.fabric.weight == 0.75) and len(conn.fabric.weight) == len(conn.fabric.topology)


def test_no_attr_gets_no_block_and_the_staged_attr_comes_first():
    conn = _connection()
    sim = conn.fabric.simulation(90, 16, "cpu")
    assert not sim.attrs and sim.attr_stride == 0 and sim.link_addresses()[1] == 0  # (the kernel loads nothing)
    other = _connection()
    other.fabric.gain = torch.rand(other.shape)
    other.fabric.weight = torch.rand(other.shape)
    assert list(other.fabric.simulation(90, 16, "cpu", attrs=["weight", "gain"]).attrs) == ["weight", "gain"]


def test_the_delay_becomes_buckets_and_is_fixed_afterwards():
    conn = _connection()
    conn.delay = torch.rand(conn.shape) * 0.5 + 0.1
    with pytest.raises(ValueError, match="resolution"):
        conn.fabric.simulation(90, 16, "cpu")
    sim = conn.fabric.simulation(90, 16, "cpu", resolution=0.1)
    assert sim.n_buckets > 1 and sim.resolution == pytest.approx(0.1)
    with pytest.raises(ValueError, match="fixed"):
        conn.delay = 0.3
    scalar = _connection()
    scalar.delay = 0.2
    assert scalar.fabric.simulation(90, 16, "cpu").n_buckets == 1


def test_built_once_for_one_consumer():
    conn = _connection()
    conn.weight = torch.rand(conn.shape)
    sim = conn.fabric.simulation(90, 16, "cpu", attrs=["weight"])
    assert conn.fabric.simulation(90, 16, "cpu", attrs=["weight"]) is sim
    with pytest.raises(ValueError, match="already built"):
        conn.fabric.simulation(90, 32, "cpu", attrs=["weight"])


def test_a_scalar_attr_is_a_constant_not_a_per_link_tensor():
    """conn.weight = 0.1: one value for every link -- a constant (inlined into the receive code), no per-link
    array; a tensor of one value (0-d) alike. On an attr the edge's hooks assign: a dynamic scalar (shared by every
    link -- not supported yet, the kernel build raises)."""
    conn = _connection()
    conn.weight = 0.1
    assert conn.fabric.constant_attrs == {"weight": 0.1} and "weight" not in conn.fabric.tensor_attrs
    conn.weight = torch.tensor(-0.5)
    assert conn.fabric.constant_attrs == {"weight": -0.5}
    conn.weight = torch.full(conn.shape, 0.1)
    assert "weight" in conn.fabric.tensor_attrs and "weight" not in conn.fabric.constant_attrs
    plastic = _connection(plastic_synapse(1.0, 0.5))
    plastic.weight = 0.2
    assert plastic.fabric.dynamic_scalars == {"weight"} and "weight" not in plastic.fabric.constant_attrs

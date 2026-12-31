"""The network's description: its syntax, and what can stay as it was given.  python -m pytest toys/typed_network/test_network.py"""

import math
import random
from typing import Any

import pytest
import torch

import brunel_stdp
import network as n2
import pd14
from connect import EdgeValue, Neurons, Pattern
from draws import normal
from evaluator import Evaluator
from hook import Hook
from naer2.receives import edge, source, time
from typed_tensor import (ALL, ANY, LINK, NODE, PAIR, ImplicitTypedTensor, as_typed_tensor, link, node, sources, target,
                          targets)


@n2.node
class neuron:
    def __init__(self, threshold=-50.0):
        self.threshold = threshold
        self.potential = -65.0

    def update(self, t: time):
        pass

    def send(self, t: time):
        if self.potential > self.threshold:
            self.potential = -65.0

    def receive(self, t: time, e: edge):
        self.potential += e.weight


@n2.node
class spiking(neuron):
    """What stdp asks of its target: last, trace."""

    def __init__(self, tau_minus=20.0):
        super().__init__()
        self.tau_minus, self.last, self.trace = tau_minus, 0.0, 0.0

    def send(self, t: time):
        if self.potential > self.threshold:
            self.potential = -65.0
            self.trace = self.trace * math.exp((self.last - t) / self.tau_minus) + 1
            self.last = t


def ring(s: source, n: targets):
    return (s.index + 1) % len(n)


def fixed_indegree(t: target, n: sources):
    return random.choices(n, k=3)


def near(s: source, t: target):
    return math.exp(-abs(s.index - t.index))


def drawn(i: link):
    return random.random()


def uses(owner):
    return {u.name: u for u in owner.uses()}


def test_the_syntax():
    A, B = neuron() * 10, spiking() * 20
    s, t = torch.tensor([0, 1]), torch.tensor([3, 4])
    for c in (A >> ring >> B, A >> n2.stdp(0.1) @ ring >> B, A >> n2.stdp(0.1) >> ring >> B, A >> (s, t) >> B,
              A >> torch.ones(10, 20, dtype=torch.bool) >> B, A >> ring >> B | 1.5):
        assert (c.A, c.B) == (A, B)
    assert c.delay.data.item() == 1.5 and c.delay.type == ALL
    assert A.network is B.network and len(A.network.connections) == 6 and A.network.populations == [A, B]
    assert (A >> ring >> neuron()).B.size is None and (neuron() >> ring >> A).A.size == 1  # (None: what the links need)
    assert len(A.network.populations) == 4


@pytest.mark.parametrize("weight, type, plain, plastic", [
    (0.1, ALL, True, False), (near, PAIR, True, False), (drawn, LINK, False, False),
    (torch.ones(10), LINK, False, False)])
def test_what_stays(weight, type, plain, plastic):
    """The same value, read or assigned by a hook."""
    A = spiking() * 10
    c, d = A >> ring >> A, A >> n2.stdp(weight) @ ring >> A
    c.weight = weight
    c, d = uses(c)["weight"], uses(d)["weight"]
    assert c.tensor.type == d.tensor.type == type and (c.stays, d.stays) == (plain, plastic) and d.each == LINK


def test_what_stays_elsewhere():
    A = spiking() * 10
    given = lambda pattern: A >> n2.stdp(0.1) @ pattern >> A
    stays = lambda pattern: uses(given(pattern))["pattern"].stays
    assert stays(ring) and not stays(fixed_indegree) and not stays(near)
    c = A >> ring >> A
    c.weight, c.delay = 0.1, drawn
    assert uses(c)["delay"].stays  # (the build's alone)
    A.threshold = torch.linspace(-50, -40, 10)
    A.potential = -60.0
    assert A.threshold.type == NODE and uses(A)["threshold"].stays
    u = uses(A)["potential"]
    assert (u.assigned_by, u.each, u.stays) == (("send", "receive"), NODE, False)


def test_the_mistakes():
    A = neuron() * 10
    c = A >> ring >> A
    with pytest.raises(AttributeError, match="never given"):
        list(c.uses())
    with pytest.raises(AttributeError, match="has no wieght, only delay, weight"):
        c.wieght = 0.1
    with pytest.raises(AttributeError, match="has no treshold"):
        A.treshold = 1.0
    with pytest.raises(TypeError, match="a row for each link, not node"):
        A.potential = drawn
    with pytest.raises(TypeError, match="pattern"):
        A >> per_node >> A


def per_node(i: node):
    return random.gauss(-65.0, 5.0)


def per_row(i):
    return 2.0 * i.index


def explicit_any(i: Any):
    return 2.0 * i.index


def test_a_node_value():
    a, b = (Evaluator(Neurons(20000), seed=1)(as_typed_tensor(x, NODE)) for x in (per_node, normal(-65.0, 5.0)))
    assert a.shape == (20000, 1) and abs(float(a.mean()) + 65) < 0.2 and abs(float(a.std()) - 5) < 0.1
    assert torch.equal(a, b)  # (asked for a node, or for nothing)


@pytest.mark.parametrize("value", [normal(1.0, 0.1), per_row, explicit_any])
def test_any(value):
    """It has a row for each of whatever it is given to, the same function at every place."""
    A = neuron() * 10
    c = A >> ring >> A
    A.potential, c.weight, c.delay = value, value, value
    assert (A.potential.type, c.weight.type, c.delay.type) == (NODE, LINK, LINK)
    links = c.pattern.links(Neurons(10), Neurons(10))
    at_nodes, at_links = Evaluator(Neurons(10))(A.potential)[:, 0], EdgeValue(value).on(links)
    assert torch.equal(at_nodes, at_links) and len(at_links.unique()) == 10  # (ten of each: the same rows)
    assert ImplicitTypedTensor(value if value in (per_row, explicit_any) else normal.__call__, value).type == ANY


def test_any_as_a_pattern():  # (as a plain table there: targets a source)
    def outdegree(n: targets):
        return random.choices(n, k=3)

    def named(s: source, n: targets):
        return random.choices(n, k=3)

    a, b = (Pattern(f).links(Neurons(50), Neurons(40)) for f in (outdegree, named))
    assert a.n == 150 and torch.equal(a.target, b.target)

    def two(s, t):
        return s.index != t.index

    with pytest.raises(TypeError, match="unique type"):  # (which is which?)
        Pattern(two)


def test_normal_within_its_bounds():
    draw = lambda **bounds: Evaluator(Neurons(20000))(as_typed_tensor(normal(1.0, 1.0, **bounds), NODE))
    free = draw()
    assert free.isfinite().all() and free.min() < 0 and free.max() > 2
    assert torch.equal(draw(min=0.0), free.clamp(min=0)) and torch.equal(draw(min=0.0, max=2.0), free.clamp(0, 2))


def test_pd14():
    network = pd14.build()
    assert (len(network.populations), len(network.connections)) == (9, 59)
    stored = {p: {u.name for u in p.uses() if not u.stays} for p in network.populations}
    assert stored.pop(network.connections[-1].A) == {"next_spike"}
    assert all(s == {"potential", "current", "t_ref_end", "last_time"} for s in stored.values())
    for c in network.connections:
        assert {u.name: u.stays for u in c.uses()} == {"pattern": False, "weight": False, "delay": True}
    c = network.connections[0]
    links = c.pattern.links(Neurons(500), Neurons(400))
    w, d = EdgeValue(c.weight).on(links), EdgeValue(c.delay).on(links)
    assert links.n > 10000 and w.min() >= 0 and abs(float(w.mean()) / 0.08781 - 1) < 0.01
    assert float(d.min()) == pytest.approx(0.1) and 1.4 < float(d.mean()) < 1.6


def test_hooks_without_any_are_as_before():
    def unnamed(self, t: time, x):
        pass

    for allowed in ({time}, {time, edge}):
        with pytest.raises(TypeError, match="Required parameter 'x'"):
            Hook("hook", unnamed).verify(allowed)
    assert Hook("hook", unnamed).verify({time, Any}).parameter_type_to_name == {time: "t", Any: "x"}


# ------------------------------------------------------------ STDP


def test_stdp_described():
    A = spiking() * 10
    c = A >> n2.stdp(normal(0.3, 0.05, min=0.0)) @ ring >> A
    assert {u.name for u in c.uses() if u.assigned_by} == {"weight", "last", "trace"}
    assert all(u.stays == (not u.assigned_by) for u in c.uses())
    with pytest.raises(AttributeError, match="stdp's forward reads (last|trace) of neuron"):
        A >> n2.stdp(0.3) @ ring >> neuron() * 10


def test_brunel_with_stdp():
    """Every tensor the build converts, where."""
    network, P = brunel_stdp.build()
    converted = lambda owner: {u.name: (u.given, u.where) for u in owner.uses() if not u.stays}
    state = "the nodes' state"
    assert converted(P["E"]) == {
        "V": ("implicit node", state),
        **dict.fromkeys(("last_time", "t_ref_end", "last", "trace"), ("explicit all", state))}
    assert converted(P["P"]) == {"next_spike": ("explicit all", state)}
    plastic, *static = network.connections
    pattern = {"pattern": ("implicit target", "the topology")}
    block = "the links' block"
    assert converted(plastic) == {**pattern, "weight": ("implicit link", block), "last": ("explicit all", block),
                                  "trace": ("explicit all", block)}
    assert len(static) == 5 and all(converted(c) == pattern for c in static)

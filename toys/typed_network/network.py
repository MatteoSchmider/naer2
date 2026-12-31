"""A network of typed tensors, in naer2's syntax: described, nothing computed.

    E = neuron() * 100                 a population
    E.potential = normal(-65, 5)       a node attr: one for all, or one a node
    c = E >> stdp(0.1) @ ring >> E     a connection (no edge: E >> ring >> E)
    c.weight = strength                an edge attr: the edge's own, or one the target's receive reads
    c.delay = 1.5

Whatever is given -- a number, a tensor, a function -- is a typed tensor, and stays what it was given as while it can.
A tensor can where it is read if what it has a row for is known there, and no hook assigns it:

    read by                               known there      else it is stored, a row a
    a node's hooks                        NODE             NODE
    receive and forward, at a link        PAIR             LINK
    a spike, looking for its targets      SOURCE           LINK      (the pattern)
    the build, making the links' delays   PAIR and LINK              (the delay)
"""

import math
from typing import NamedTuple

from connect import Pattern
from hook import Hook
from naer2.receives import edge as edge_attrs
from naer2.receives import time
from naer2.transpiler.analyzers.used_members import UsedMemberFinder
from typed_tensor import LINK, NODE, PAIR, SOURCE, ImplicitTypedTensor, TypedTensor, as_typed_tensor, source, target


class Use(NamedTuple):
    """A tensor of the network: who reads it, who assigns it, and what the build does with it."""

    name: str
    tensor: TypedTensor
    read_by: tuple  # hooks, or steps of the build
    assigned_by: tuple
    known: frozenset  # where it is read
    each: frozenset  # what it has a row for where it is stored
    where: str  # the step of the build that stores it

    @property
    def stays(self):
        return not self.assigned_by and self.tensor.type <= self.known

    @property
    def given(self):
        kind = "implicit" if isinstance(self.tensor, ImplicitTypedTensor) else "explicit"
        return f"{kind} {names(self.tensor.type)}"

    @property
    def becomes(self):
        return "as given" if self.stays else f"explicit {names(self.each)}"

    @property
    def why(self):
        if self.assigned_by:
            return f"assigned by {', '.join(self.assigned_by)}"
        return "" if self.stays else f"{names(self.known)} known there, not {names(self.tensor.type)}"


class Attrs:
    """Typed tensors by name, set and read as attributes; no others can be."""

    def __init__(self, each, allowed, given, others=(), **own):
        """each: what a plain tensor, or Any, has a row for. allowed: what any may.
        given: the attrs with a value from the start; others: those without."""
        vars(self).update(own, each=each, allowed=allowed, tensors=dict.fromkeys([*given, *others]))
        for name, value in given.items():
            setattr(self, name, value)

    def __setattr__(self, name, value):
        if name in self.tensors:
            tensor = as_typed_tensor(value, self.each)
            if not tensor.type <= self.allowed:
                raise TypeError(f"{name} of {self}: a row for each {names(tensor.type)}, not {names(self.allowed)}")
            self.tensors[name] = tensor
        elif name in vars(self):
            vars(self)[name] = value
        else:
            raise AttributeError(f"{self} has no {name}, only {', '.join(self.tensors)}")

    def __getattr__(self, name):
        if vars(self).get("tensors", {}).get(name) is None:
            raise AttributeError(f"{name} was never given")
        return self.tensors[name]


class Population(Attrs):
    def __init__(self, instance, size=None):
        """size None: as many as its links need."""
        super().__init__(NODE, NODE, vars(instance), instance=instance, size=size, timestep=None, group_size=32,
                         network=None)
        self.network = Network([self], [])

    def __rshift__(self, x):
        return Open(self) >> x

    def uses(self):
        edges = {c.edge for c in self.network.connections if c.B is self and c.edge}
        for name in self.tensors:
            of_edges = [f"{type(e).__name__}.forward" for e in edges if name in _read(e, "forward", target)]
            yield Use(name, getattr(self, name), (*_readers(self.instance, name), *of_edges),
                      _assigning(self.instance, name), NODE, NODE, "the nodes' state")

    def __repr__(self):
        return f"{type(self.instance).__name__} * {self.size}"


class Connection(Attrs):
    def __init__(self, A, edge, pattern, B):
        if "receive" not in B.instance.hooks:
            raise TypeError(f"{B} receives nothing")
        read = _read(B.instance, "receive", edge_attrs)
        given = vars(edge) if edge else {}
        super().__init__(LINK, PAIR | LINK, {**given, "delay": 0.0}, sorted(read - given.keys()), A=A, B=B, edge=edge,
                         pattern=Pattern(pattern))
        over = self.pattern.tensor.type
        if not over or not (over <= PAIR or over == LINK):
            raise TypeError(f"the pattern of {self}: a row for each {names(over)}, not source, target, both, or link")
        for end, population in ((source, A), (target, B)):  # (what forward reads of the neurons, they have)
            for name in _read(edge, "forward", end) - population.tensors.keys():
                raise AttributeError(f"{type(edge).__name__}'s forward reads {name} of {population}, which has none")
        A.network.join(B.network).connections.append(self)

    def __or__(self, delay):
        self.delay = delay
        return self

    def uses(self):
        yield Use("pattern", self.pattern.tensor, ("a spike",), (), SOURCE, LINK, "the topology")
        yield Use("delay", self.delay, ("the topology",), (), PAIR | LINK, LINK, "the topology")
        received = _read(self.B.instance, "receive", edge_attrs)
        for name in [n for n in self.tensors if n != "delay"]:
            readers = _readers(self.edge, name) + ("receive",) * (name in received)
            yield Use(name, getattr(self, name), readers, _assigning(self.edge, name), PAIR, LINK, "the links' block")

    def __repr__(self):
        return f"{self.A} >> {self.B}"


class Open:
    """A connection without its target yet; edge @ pattern: without its source too."""

    def __init__(self, A=None, edge=None, pattern=None):
        self.A, self.edge, self.pattern = A, edge, pattern

    def __rshift__(self, x):
        if hasattr(x, "hooks") and hasattr(x, "__mul__"):  # (a node)
            x = Population(x)
        if isinstance(x, Population):
            return Connection(self.A, self.edge, self.pattern, x)
        if isinstance(x, Open):
            return Open(self.A, x.edge, x.pattern)
        return Open(self.A, x, self.pattern) if hasattr(x, "hooks") else Open(self.A, self.edge, x)


class Network:
    """What is connected."""

    def __init__(self, populations, connections):
        self.populations, self.connections = populations, connections

    def join(self, other):
        if other is not self:
            self.populations += other.populations
            self.connections += other.connections
            for p in other.populations:
                p.network = self
        return self


def node(cls):
    cls.hooks = _hooks(cls, "update", "send", "receive")
    cls.__mul__ = lambda self, size: Population(self, size)
    cls.__rshift__ = lambda self, x: Population(self, 1) >> x
    return cls


def edge(cls):
    cls.hooks = _hooks(cls, "forward")
    cls.__matmul__ = lambda self, pattern: Open(None, self, pattern)
    return cls


def _hooks(cls, *hooks):
    known = {time, edge_attrs, source, target}
    return {name: Hook(name, getattr(cls, name)).verify(known) for name in hooks if hasattr(cls, name)}


def _readers(instance, name):
    """Its hooks that use self.name."""
    hooks = instance.hooks if instance else {}
    return tuple(h for h, hook in hooks.items() if name in UsedMemberFinder(hook.ast, "self").run())


def _assigning(instance, name):
    return tuple(h for h, hook in instance.hooks.items() if name in hook.assigned_members) if instance else ()


def _read(instance, hook, parameter):
    """The attrs its hook uses of the parameter of this type."""
    hook = instance.hooks.get(hook) if instance else None
    return UsedMemberFinder(hook.ast, hook.parameter_type_to_name.get(parameter)).run() if hook else set()


def show(*owners):
    for owner in owners:
        print(f"\n{owner}\n    {'':11}{'read by':34}{'given':18}{'becomes':16}{'where':18}why")
        for u in owner.uses():
            where = "" if u.stays else u.where
            print(f"    {u.name:11}{', '.join(u.read_by):34}{u.given:18}{u.becomes:16}{where:18}{u.why}")


def names(type):
    return " and ".join(sorted("target" if t is target else t.__name__ for t in type)) or "all"


@edge
class stdp:
    """Pair-based STDP: a spike of the source before one of the target adds A_plus exp(-dt / tau_plus) to the weight,
    one after it takes A_minus exp(-dt / tau_minus), within 0 and w_max.

    All of it in forward, as the source's spike arrives: what the target did since the last one is caught up on then.
    The target keeps last, its last spike's time, and trace, 1 more at each spike and decaying with tau_minus, as of
    last. Its spikes since the source's last count as one, the latest: exact while there is at most one, else too
    little is added (about half at equal Poisson rates)."""

    def __init__(self, weight, A_plus=0.01, A_minus=0.012, tau_plus=20.0, tau_minus=20.0, w_max=1.0):
        self.weight, self.w_max = weight, w_max
        self.A_plus, self.A_minus, self.tau_plus, self.tau_minus = A_plus, A_minus, tau_plus, tau_minus
        self.last = 0.0  # the source's last spike, here
        self.trace = 0.0  # of the source's spikes, as of last

    def forward(self, t: time, post: target):
        if post.last >= self.last:  # (at the same time: fired by that very input)
            self.weight += self.A_plus * self.trace * math.exp((self.last - post.last) / self.tau_plus)
        if self.weight > self.w_max:
            self.weight = self.w_max
        self.weight -= self.A_minus * post.trace * math.exp((post.last - t) / self.tau_minus)
        if self.weight < 0:
            self.weight = 0.0
        self.trace = self.trace * math.exp((self.last - t) / self.tau_plus) + 1
        self.last = t

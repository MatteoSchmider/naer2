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

from typing import NamedTuple

from connect import Pattern
from hook import Hook
from naer2.receives import edge as edge_attrs
from naer2.receives import time
from naer2.transpiler.analyzers.used_members import UsedMemberFinder
from typed_tensor import LINK, NODE, PAIR, SOURCE, TypedTensor, as_typed_tensor, source, target


class Use(NamedTuple):
    name: str
    tensor: TypedTensor
    known: frozenset  # where it is read
    each: frozenset  # what it has a row for where it is stored
    assigned: bool = False

    @property
    def stays(self):
        return not self.assigned and self.tensor.type <= self.known


class Attrs:
    """Typed tensors by name, set and read as attributes; no others can be."""

    def __init__(self, each, allowed, known, assigned, given, others=(), **own):
        """each: what a plain tensor, or Any, has a row for. allowed: what any may.
        given: the attrs with a value from the start; others: those without."""
        vars(self).update(own, each=each, allowed=allowed, known=known, assigned=assigned,
                          tensors=dict.fromkeys([*given, *others]))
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

    def uses(self):
        return [Use(name, getattr(self, name), self.known, self.each, name in self.assigned) for name in self.tensors]


class Population(Attrs):
    def __init__(self, instance, size=None):
        """size None: as many as its links need."""
        super().__init__(NODE, NODE, NODE, _assigned(instance), vars(instance), instance=instance, size=size,
                         timestep=None, group_size=32, network=None)
        self.network = Network([self], [])

    def __rshift__(self, x):
        return Open(self) >> x

    def __repr__(self):
        return f"{type(self.instance).__name__} * {self.size}"


class Connection(Attrs):
    def __init__(self, A, edge, pattern, B):
        receive = B.instance.hooks.get("receive")
        if receive is None:
            raise TypeError(f"{B} receives nothing")
        read = UsedMemberFinder(receive.ast, receive.parameter_type_to_name.get(edge_attrs)).run()
        given = vars(edge) if edge else {}
        super().__init__(LINK, PAIR | LINK, PAIR, _assigned(edge), {**given, "delay": 0.0}, sorted(read - given.keys()),
                         A=A, B=B, edge=edge, pattern=Pattern(pattern))
        type = self.pattern.tensor.type
        if not type or not (type <= PAIR or type == LINK):
            raise TypeError(f"the pattern of {self}: a row for each {names(type)}, not source, target, both, or link")
        A.network.join(B.network).connections.append(self)

    def __or__(self, delay):
        self.delay = delay
        return self

    def uses(self):
        attrs = [u._replace(known=PAIR | LINK) if u.name == "delay" else u for u in super().uses()]
        return [Use("pattern", self.pattern.tensor, SOURCE, LINK), *attrs]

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


def _assigned(instance):
    return set().union(*(hook.assigned_members for hook in instance.hooks.values())) if instance else set()


def names(type):
    return " and ".join(sorted(t.__name__ for t in type)) or "all"

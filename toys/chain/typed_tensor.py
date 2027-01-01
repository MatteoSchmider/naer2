"""A tensor that knows what its rows stand for.

type: what a row is for, each: NODE, SOURCE, TARGET (a node, as an end of a link), PAIR (both ends), LINK, or ALL (one
row for all).
"""

from typing import Any

from naer2.receives import destination as target
from naer2.receives import source

type node = None
type link = None
type sources = None  # a whole population: len()
type targets = None

ALL, ANY, NODE, LINK = frozenset(), frozenset({Any}), frozenset({node}), frozenset({link})
SOURCE, TARGET, PAIR = frozenset({source}), frozenset({target}), frozenset({source, target})


class Scope:
    """Where a tensor is used. name: of what is here; tensors: by their names in here; rows: {type: its index};
    lines: the kernel's, one list for all scopes."""

    def __init__(self, name, tensors, rows, lines):
        self.name, self.tensors, self.rows, self.lines = name, tensors, rows, lines

    def inside(self, name, tensors=()):
        return Scope(f"{self.name}_{name.replace('.', '_')}", tensors, self.rows, self.lines)


class TypedTensor:
    """An empty one: what a hook asks for (Hook.signature), a name and no more. assigned: the hook writes it."""

    def __init__(self, type, assigned=False):
        self.type, self.assigned = type, assigned

    def name(self, scope):
        """What stands for it in a computation."""
        return scope.name

    def load(self, scope):
        """The lines that give the name its value."""

    def store(self, scope):
        """Those that keep it."""


class ExplicitTypedTensor(TypedTensor):
    """data None: not known yet, but it will be there."""

    def __init__(self, data, type, assigned=False):
        super().__init__(type, assigned)
        self.data = data

    def name(self, scope):
        return repr(self.data.item()) if self.type == ALL else scope.name

    def load(self, scope):
        if self.type != ALL:
            scope.lines.append(f"{scope.name} = tl.load(p_{scope.name} + {scope.rows[self.type]}, mask=mask)")

    def store(self, scope):
        scope.lines.append(f"tl.store(p_{scope.name} + {scope.rows[self.type]}, {scope.name}, mask=mask)")

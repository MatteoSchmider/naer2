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


class TypedTensor:
    """An empty one: what a hook asks for (Hook.signature). assigned: the hook writes it, so it has to be explicit."""

    def __init__(self, type, assigned=False):
        self.type, self.assigned = type, assigned

    def read(self, name):
        """(Its value on a kernel's lanes, an expression, the lines that takes): loaded, by this name."""
        return name, [f"{name} = tl.load(p_{name} + offs, mask=mask)"]


class ExplicitTypedTensor(TypedTensor):
    def __init__(self, data, type):
        super().__init__(type)
        self.data = data

    def read(self, name):
        return (repr(self.data.item()), []) if self.type == ALL else super().read(name)

"""A tensor that knows what its rows stand for.

type: what a row is for, each: NODE, SOURCE, TARGET (a node, as an end of a link), PAIR (both ends), LINK, or ALL (one
row for all).
"""

import re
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
    """Where a hook is transpiled. It only computes: what of its tensors has to be there before, and kept after, is put
    around it here. tensors: as given, by their names in the hook; rows: {type: index}; name: of the scope, in front of
    every name in it."""

    def __init__(self, hook, tensors, rows, name=""):
        self.hook, self.rows, self.name = hook, rows, name
        self.tensors = {x: asked if asked.assigned else tensors[x] for x, asked in hook.signature.items()}

    def path(self, x):
        return re.sub(r"\W", "_", f"{self.name}_{x}" if self.name else x)

    def lines(self):
        """Of the kernel."""
        loads = [line for x, tensor in self.tensors.items() for line in tensor.load(self, x)]
        stores = [line for x, tensor in self.tensors.items() if tensor.assigned for line in tensor.store(self, x)]
        return loads + self.hook.transpile(self) + stores


class TypedTensor:
    """An empty one: what a hook asks for (Hook.signature), a name and no more. assigned: the hook writes it."""

    def __init__(self, type, assigned=False):
        self.type, self.assigned = type, assigned

    def name(self, scope, x):
        """What stands for it in a computation, x in this scope."""
        return scope.path(x)

    def load(self, scope, x):
        """The lines that give the name its value."""
        return []

    def store(self, scope, x):
        """Those that keep it."""
        return []


class NumberTypedTensor(TypedTensor):
    """One for all: it stands for itself."""

    def __init__(self, value):
        super().__init__(ALL)
        self.value = value

    def name(self, scope, x):
        return repr(self.value)


class ExplicitTypedTensor(TypedTensor):
    """data None: not known yet, but it will be there."""

    def __init__(self, data, type, assigned=False):
        super().__init__(type, assigned)
        self.data = data

    def load(self, scope, x):
        name = scope.path(x)
        return [f"{name} = tl.load(p_{name} + {scope.rows[self.type]}, mask=mask)"]

    def store(self, scope, x):
        name = scope.path(x)
        return [f"tl.store(p_{name} + {scope.rows[self.type]}, {name}, mask=mask)"]

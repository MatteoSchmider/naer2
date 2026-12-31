"""A tensor that knows what its rows stand for, there or not.

    ImplicitTypedTensor    naer2's Hook: a function that gives any row
    ExplicitTypedTensor    its data

type: what a row is for, each: NODE, SOURCE, TARGET (a node, as an end of a link), PAIR (both ends), LINK, or ALL (one
row for all). A function's is what it asks for. One that asks for no row, or for Any (a parameter without annotation),
has one for each of whatever it is given to: ANY until then.
How an implicit one is computed is not its own business (evaluator.py), nor what the rows mean (connect.py).
"""

import functools
import numbers
import types
from typing import Any

import torch

from hook import Hook
from naer2.receives import destination as target
from naer2.receives import source

type node = None
type link = None
type sources = None  # a whole population: len()
type targets = None

ALL, ANY, NODE, LINK = frozenset(), frozenset({Any}), frozenset({node}), frozenset({link})
SOURCE, TARGET, PAIR = frozenset({source}), frozenset({target}), frozenset({source, target})


class TypedTensor:
    type: frozenset


class ImplicitTypedTensor(Hook, TypedTensor):
    def __init__(self, function, owner=None, any=ANY):
        """owner: the object whose method it is, the function's self. any: its type where it asks for none."""
        super().__init__(function.__qualname__, function)
        self.verify()  # (whoever uses it knows which types it has)
        self.owner, self.type = owner, frozenset(self.parameter_type_to_name) - {sources, targets, Any} or any


class ExplicitTypedTensor(TypedTensor):
    def __init__(self, data, type):
        self.data, self.type = data, type


@functools.singledispatch
def as_typed_tensor(x, type) -> TypedTensor:
    """x as one, as torch.as_tensor does. type: what a plain tensor, or Any, has a row for here. (An object: its
    __call__.)"""
    return ImplicitTypedTensor(x.__class__.__call__, x, type)


as_typed_tensor.register(TypedTensor, lambda x, type: x)
as_typed_tensor.register(types.FunctionType, lambda x, type: ImplicitTypedTensor(x, None, type))
as_typed_tensor.register(torch.Tensor, lambda x, type: ExplicitTypedTensor(x, type))
as_typed_tensor.register(numbers.Real, lambda x, type: ExplicitTypedTensor(torch.tensor([float(x)]), ALL))

"""A tensor that knows what its rows stand for, there or not.

    ImplicitTypedTensor    naer2's Hook: a function that gives any row
    ExplicitTypedTensor    its data

type: what a row is for, each: SOURCE, TARGET, PAIR (a source and a target), LINK, or ALL (one row for all).
How an implicit one is computed is not its own business (evaluator.py), nor what the rows mean (connect.py).
"""

import functools
import inspect
import numbers
import types

import torch

from hook import Hook
from naer2.receives import destination as target
from naer2.receives import source

type link = None
type sources = None  # a whole population: len()
type targets = None

ALL, SOURCE, TARGET, PAIR, LINK = map(frozenset, ((), (source,), (target,), (source, target), (link,)))


class TypedTensor:
    type: frozenset


class ImplicitTypedTensor(Hook, TypedTensor):
    def __init__(self, function, owner=None):
        """owner: the object whose method it is, the function's self."""
        super().__init__(function.__qualname__, function)
        self.verify(set(inspect.get_annotations(function).values()))  # (any types: whoever uses it knows which it has)
        self.owner = owner

    @property
    def type(self):
        return frozenset(self.parameter_type_to_name) - {sources, targets}


class ExplicitTypedTensor(TypedTensor):
    def __init__(self, data, type):
        self.data, self.type = data, type


@functools.singledispatch
def as_typed_tensor(x, type) -> TypedTensor:
    """x as one, as torch.as_tensor does. type: a plain tensor's, here. (An object: its __call__.)"""
    return ImplicitTypedTensor(x.__class__.__call__, x)


as_typed_tensor.register(TypedTensor, lambda x, type: x)
as_typed_tensor.register(types.FunctionType, lambda x, type: ImplicitTypedTensor(x))
as_typed_tensor.register(torch.Tensor, lambda x, type: ExplicitTypedTensor(x, type))
as_typed_tensor.register(numbers.Real, lambda x, type: ExplicitTypedTensor(torch.tensor([float(x)]), ALL))

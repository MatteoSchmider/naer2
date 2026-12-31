"""What a typed tensor's rows mean: to a Pattern the links, to an EdgeValue a number a link.

    type      a pattern's row                      an edge value's
    SOURCE    its targets                          for all its links
    TARGET    its sources                          for all its links
    PAIR      how likely they are linked           for their link
    LINK      its source and its target            for it
    ALL                                            for every link
"""

import random
from types import SimpleNamespace

import torch

from evaluator import DEVICE, Evaluator
from typed_tensor import (LINK, PAIR, SOURCE, TARGET, ExplicitTypedTensor, ImplicitTypedTensor, as_typed_tensor, source,
                          target)


class Neurons:
    """A population: a size, and attrs (a value a neuron)."""

    def __init__(self, n, **attrs):
        self.n, self.attrs = n, {k: torch.as_tensor(v, device=DEVICE) for k, v in attrs.items()}

    def __len__(self):
        return self.n

    def __getitem__(self, i):  # (Python's random.choice)
        return range(self.n)[i]

    def at(self, index):
        return SimpleNamespace(index=index, **{k: v[index] for k, v in self.attrs.items()})


class Links:
    """By source, then target. place: where each stands in the pattern's tensor, of this shape."""

    def __init__(self, s, t, place, shape, A, B):
        self.A, self.B = A or Neurons(int(s.max()) + 1), B or Neurons(int(t.max()) + 1)
        if int(s.max()) >= len(self.A) or int(t.max()) >= len(self.B):
            raise IndexError("a link to a neuron that doesn't exist")
        order = torch.argsort(s * len(self.B) + t, stable=True)
        self.source, self.target, self.place = s[order], t[order], place[order]
        self.n, self.shape = len(order), shape


class Pattern:
    def __init__(self, x):
        if isinstance(x, tuple):  # sources [n] and their targets [n] or [n, k]: a link each
            s, t = x
            t = t.reshape(len(s), -1)
            x = ExplicitTypedTensor(torch.stack([s[:, None].expand(t.shape), t], -1).view(-1, 2), LINK)
        self.tensor = as_typed_tensor(x, PAIR if getattr(x, "dtype", None) == torch.bool else SOURCE)

    def links(self, A=None, B=None, seed=0) -> Links:
        """A, B: the populations; None: as large as the links need them. A neuron -1: no link."""
        type, got = self.tensor.type, Evaluator(A, B, seed)(self.tensor, torch.int32)
        n, k = shape = got.shape
        if type == PAIR:
            place = (got if got.dtype == torch.bool else Evaluator(A, B, ~seed)(COIN) < got).flatten().nonzero()[:, 0]
            s, t = place // k, place % k
        elif type == LINK:
            place = (got >= 0).all(1).nonzero()[:, 0]
            s, t = got[place].long().unbind(1)
            shape = torch.Size((n, 1))  # (a link a row: both ends are one place)
        elif type in (SOURCE, TARGET):
            place = (got >= 0).flatten().nonzero()[:, 0]
            s, t = place // k, got.flatten()[place].long()
            if type == TARGET:
                s, t = t, s
        else:
            raise TypeError("a pattern asks for a source, a target, both, or a link")
        return Links(s, t, place, shape, A, B)


def coin(s: source, t: target):
    return random.random()


COIN = ImplicitTypedTensor(coin)


class EdgeValue:
    def __init__(self, x):
        self.tensor = as_typed_tensor(x, LINK)

    def on(self, links, seed=0):
        """A number a link."""
        got = Evaluator(links.A, links.B, seed, links)(self.tensor)[:, 0]
        return {SOURCE: lambda: got[links.source], TARGET: lambda: got[links.target]}.get(
            self.tensor.type, lambda: got.expand(links.n))()

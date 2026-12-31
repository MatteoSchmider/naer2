"""Patterns and edge values, both typed tensors: implicit or explicit.  python -m pytest toys/typed_network/test_typed_tensor.py"""

import math
import random
from types import SimpleNamespace

import pytest
import torch

from connect import EdgeValue, Neurons, Pattern
from evaluator import DEVICE, Evaluator
from typed_tensor import (LINK, PAIR, SOURCE, TARGET, ExplicitTypedTensor, ImplicitTypedTensor, link, source, sources,
                          target, targets)

# ------------------------------------------------------------ the patterns, a case each


def one_to_one(s: source):
    return s.index


def ring(s: source, n: targets):  # two targets a source
    return (s.index + 1) % len(n), (s.index - 1) % len(n)


def line(s: source, n: targets):  # up to two: none past the ends
    return s.index - 1, s.index + 1 if s.index + 1 < len(n) else -1


class fixed_outdegree:
    def __init__(self, k):
        self.k = k

    def __call__(self, s: source, n: targets):
        return random.choices(n, k=self.k)


class fixed_indegree:
    def __init__(self, k):
        self.k = k

    def __call__(self, t: target, n: sources):
        return random.choices(n, k=self.k)


def all_to_all(s: source, t: target):
    return True


def no_self(s: source, t: target):
    return s.index != t.index


class by_distance:
    """As a pattern the probability of a link, as an edge value its strength."""

    def __init__(self, width):
        self.width = width

    def __call__(self, s: source, t: target):
        return math.exp(-abs(s.x - t.x) / self.width)


class fixed_total:
    """PD14's: every link draws both its ends."""

    def __init__(self, probability):
        self.probability = probability

    def links(self, a: sources, b: targets):
        return round(math.log(1 - self.probability) / math.log1p(-1 / (len(a) * len(b))))

    def __call__(self, i: link, a: sources, b: targets):
        return random.choice(a), random.choice(b)


def line_of(n, seed):
    return Neurons(n, x=torch.rand(n, generator=torch.Generator().manual_seed(seed)))


A, B = line_of(300, 0), line_of(200, 1)
PATTERNS = {
    "one to one": one_to_one, "ring": ring, "line": line, "fixed out-degree": fixed_outdegree(7),
    "fixed in-degree": fixed_indegree(7), "all to all": all_to_all, "no self": no_self, "by distance": by_distance(0.1),
    "fixed total": fixed_total(0.05),
}


@pytest.mark.parametrize("name", PATTERNS)
def test_the_draws_belong_to_the_neuron(name):
    """The same seed, the same links; and a neuron's are its own, however many others there are."""
    pattern, to = Pattern(PATTERNS[name]), A if name in ("one to one", "line") else B
    ends = lambda links: torch.stack([links.source, links.target])
    all_ = ends(pattern.links(A, to, seed=3))
    assert all_.shape[1] > 0 and torch.equal(all_, ends(pattern.links(A, to, seed=3)))
    drawn = name.startswith("fixed") or name == "by distance"
    assert torch.equal(all_, ends(pattern.links(A, to, seed=4))) != drawn
    if name == "fixed total":
        return
    fewer = lambda population: Neurons(100, **{k: v[:100] for k, v in population.attrs.items()})
    if name == "fixed in-degree":
        assert torch.equal(all_[:, all_[1] < 100], ends(pattern.links(A, fewer(B), seed=3)))
    else:
        assert torch.equal(all_[:, all_[0] < 100], ends(pattern.links(fewer(A), to, seed=3)))


@pytest.mark.parametrize("name", ["one to one", "ring", "line", "all to all", "no self"])
def test_as_plain_python(name):
    """The hook called as it stands, a neuron or a pair at a time."""
    to, pattern, want = A if name in ("one to one", "line") else B, PATTERNS[name], []
    at = lambda i: SimpleNamespace(index=i)
    for s in range(len(A)):
        if name in ("all to all", "no self"):
            want += [(s, t) for t in range(len(to)) if pattern(at(s), at(t))]
        else:
            found = pattern(at(s)) if name == "one to one" else pattern(at(s), to)
            want += [(s, t) for t in (found if isinstance(found, tuple) else (found,)) if t >= 0]
    got = Pattern(pattern).links(A, to)
    assert sorted(want) == list(zip(got.source.tolist(), got.target.tolist()))


def test_the_degrees():
    count = lambda x, n: torch.bincount(x, minlength=n).float()
    out, into = Pattern(fixed_outdegree(7)).links(A, B), Pattern(fixed_indegree(7)).links(A, B)
    assert (count(out.source, 300) == 7).all() and count(out.target, 200).std() > 1
    assert (count(into.target, 200) == 7).all() and count(into.source, 300).std() > 1
    big = Neurons(2000)
    total = Pattern(fixed_total(0.1)).links(big, big)
    assert total.n == round(math.log(0.9) / math.log1p(-1 / 2000**2))
    spread = math.sqrt(total.n / 2000)  # both ends vary, as a multinomial's do
    assert all(abs(float(count(x, 2000).std()) / spread - 1) < 0.1 for x in (total.source, total.target))
    near = Pattern(by_distance(0.1)).links(A, B)
    p = torch.exp(-(A.attrs["x"][:, None] - B.attrs["x"]).abs() / 0.1)
    assert abs(near.n - float(p.sum())) < 4 * float((p * (1 - p)).sum()) ** 0.5


# ------------------------------------------------------------ given as tensors


def test_explicit_ones():
    same = lambda a, b: torch.equal(a.source, b.source) and torch.equal(a.target, b.target)
    hook = Pattern(fixed_outdegree(7)).links(A, B)
    table = hook.target.view(300, 7)
    s = torch.arange(300, device=DEVICE)
    assert same(Pattern(table).links(A, B), hook)  # targets a source, the sources implied
    assert same(Pattern((s, table)).links(A, B), hook)  # both given
    assert same(Pattern((hook.source, hook.target)).links(A, B), hook)  # a link each
    some = torch.tensor([5, 2], device=DEVICE)  # only some sources, not in order
    few = Pattern((some, table[some])).links(A, B)
    assert few.source.tolist() == [2] * 7 + [5] * 7 and few.target.tolist() == table[[2, 5]].flatten().tolist()
    matrix = torch.rand(300, 200, device=DEVICE) < 0.1
    got = Pattern(matrix).links(A, B)
    assert got.n == int(matrix.sum()) and matrix[got.source, got.target].all()
    ragged = torch.tensor([[1, 0], [2, -1], [-1, -1]], device=DEVICE)
    got = Pattern(ragged).links(Neurons(3), Neurons(3))
    assert (got.source.tolist(), got.target.tolist()) == ([0, 0, 1], [0, 1, 2])


def test_values_lie_as_their_pattern_does():
    table = torch.tensor([[2, 0], [1, -1], [0, 2]], device=DEVICE)
    weight = torch.tensor([[0.2, 0.0], [1.1, 9.9], [2.0, 2.2]], device=DEVICE)
    links = Pattern(table).links(Neurons(3), Neurons(3))
    assert torch.allclose(EdgeValue(weight).on(links), links.source + 0.1 * links.target)
    W = torch.randn(30, 20, device=DEVICE) * (torch.rand(30, 20, device=DEVICE) < 0.3)
    links = Pattern(W != 0).links(Neurons(30), Neurons(20))  # a weight matrix: the pattern and the values
    dense = torch.zeros_like(W)
    dense[links.source, links.target] = EdgeValue(W).on(links)
    assert torch.equal(dense, W)


# ------------------------------------------------------------ the size of a population


def test_a_population_from_its_links():
    def spread(s: source):
        return 2 * s.index, 2 * s.index + 1

    assert len(Pattern(spread).links(Neurons(5), None).B) == 10
    table = torch.tensor([[2, 0], [1, 6]], device=DEVICE)
    links = Pattern(table).links(None, None)
    assert (len(links.A), len(links.B)) == (2, 7)
    with pytest.raises(TypeError):  # it draws from its targets: they have to be there
        Pattern(fixed_outdegree(3)).links(Neurons(5), None)
    with pytest.raises(IndexError):
        Pattern(one_to_one).links(Neurons(5), Neurons(4))


# ------------------------------------------------------------ edge values: one hook, stored or computed in a kernel


def near(s: source, t: target):
    return 0.5 * abs(s.x - t.x) if s.x < t.x else 0.1


def steps(s: source, t: target):  # (as today's hooks are written: if blocks, early returns)
    d = abs(s.x - t.x)
    if d < 0.2:
        return 1.0
    if s.x < t.x:
        d *= 2
    else:
        return d
    return -d


class normal:
    def __init__(self, mean, std):
        self.mean, self.std = mean, std

    def __call__(self, i: link):
        w = random.gauss(self.mean, self.std)
        return w if w > 0 else 0.0


def uniform(i: link):
    return 1.0 + random.random() * random.random()


@pytest.mark.parametrize("value", [by_distance(0.2), near, steps, uniform, normal(0.1, 0.05)])
def test_a_value_a_link(value):
    links = Pattern(fixed_indegree(50)).links(A, B)
    w, x, y = EdgeValue(value).on(links, seed=5), A.attrs["x"][links.source], B.attrs["x"][links.target]
    if value is uniform:
        assert 1 <= w.min() and w.max() < 2 and abs(float(w.mean()) - 1.25) < 0.01
    elif isinstance(value, normal):
        assert w.min() == 0 and abs(float(w.median()) - 0.1) < 0.005
    else:
        want = [value(SimpleNamespace(x=a), SimpleNamespace(x=b)) for a, b in zip(x.tolist(), y.tolist())]
        assert torch.allclose(w.cpu(), torch.tensor(want), atol=1e-6)
    drawn = value is uniform or isinstance(value, normal)
    assert torch.equal(w, EdgeValue(value).on(links, seed=6)) != drawn


def test_a_value_a_neuron():
    def strength(s: source):
        return random.gauss(1.0, 0.1)

    links = Pattern(fixed_outdegree(7)).links(A, B)
    w = EdgeValue(strength).on(links).view(300, 7)
    assert (w == w[:, :1]).all() and len(w[:, 0].unique()) > 290
    each = torch.arange(200.0, device=DEVICE)
    assert torch.equal(EdgeValue(ExplicitTypedTensor(each, TARGET)).on(links), links.target.float())
    assert (EdgeValue(0.5).on(links) == 0.5).all()
    with pytest.raises(ValueError):
        EdgeValue(torch.ones(5)).on(links)


def test_an_implicit_one_kept_is_an_explicit_one():
    """The two are the same to whoever asks."""
    pattern, value = Pattern(fixed_indegree(7)), EdgeValue(by_distance(0.2))
    links = pattern.links(A, B, seed=3)
    kept = Pattern(ExplicitTypedTensor(Evaluator(A, B, seed=3)(pattern.tensor, torch.int32), TARGET)).links(A, B)
    assert torch.equal(kept.source, links.source) and torch.equal(kept.target, links.target)
    w = value.on(links)
    assert torch.equal(EdgeValue(w).on(kept), w)


def test_weights_of_a_link_list():
    s, t = torch.tensor([[2, 0, 1], [0, 1, 2]], device=DEVICE)  # (not sorted: the weights as the list)
    links = Pattern((s, t)).links(Neurons(3), Neurons(3))
    assert EdgeValue(torch.tensor([20.0, 1.0, 12.0])).on(links).tolist() == [1, 12, 20]


def test_the_types():
    """Any annotation makes a type, in any order; whether it fits is up to whoever uses it."""
    def swapped(t: target, s: source):
        return s.index != t.index

    def odd(s: source, x: int):
        return s.index

    of = lambda f: ImplicitTypedTensor(f).type
    assert (of(one_to_one), of(swapped), of(uniform)) == (SOURCE, PAIR, LINK)
    assert of(ring) == SOURCE and of(odd) == {source, int}  # (a population is there for every row)
    assert Pattern(swapped).links(A, B).n == Pattern(no_self).links(A, B).n
    links = Pattern(one_to_one).links(A, A)
    for use in (lambda: Pattern(odd).links(A, B), lambda: EdgeValue(odd).on(links), lambda: Pattern(0.5).links(A, B)):
        with pytest.raises(TypeError):
            use()

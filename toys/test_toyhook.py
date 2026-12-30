"""Patterns, edge values and an edge's forward, all as ToyHooks:  python -m pytest toys/test_toyhook.py

A pattern and an edge value ask for the same things, a pattern answers with what is missing:

    asks for         a pattern gives                an edge value gives
    source           its targets                    one number, for all its links
    target           its sources                    one number, for all its links
    source, target   yes / no, or a probability     a number a link
    link             its source and its target      a number a link

A tensor is an answer already there: targets [sources] or [sources, k] is what a hook asking for source gives for all of
them at once, a yes / no matrix [sources, targets] what one asking for both gives. No link: -1.
"""

import math
import random
from types import SimpleNamespace

import pytest
import torch

from toyhook import DEVICE, Draws, ToyHook, link, source, sources, target, targets, time


class Neurons:
    """A population: a size, and attrs (a value a neuron)."""

    def __init__(self, n, **attrs):
        self.n, self.attrs = n, {k: torch.as_tensor(v, device=DEVICE) for k, v in attrs.items()}

    def __len__(self):
        return self.n

    def __getitem__(self, i):  # (Python's random.choice)
        return i if i < self.n else [][i]

    def at(self, index):
        return SimpleNamespace(index=index, **{k: v[index] for k, v in self.attrs.items()})


# ------------------------------------------------------------ from a pattern to links

ANSWERS = {source, target, sources, targets, link}


def rows(ids, others):
    """Every id with its row of others: (ids, others) a link each, in the order given."""
    others = torch.stack(others, -1) if isinstance(others, tuple) else others
    others = others.reshape(len(ids), -1)
    return ids[:, None].expand(others.shape).flatten(), others.flatten()


def answers(pattern, A, B, key, batch):
    """(sources, targets) of the pattern's links, a batch at a time."""
    ids = lambda n: torch.arange(n, device=DEVICE).split(batch)
    if isinstance(pattern, tuple):
        yield rows(*pattern)
        return
    if isinstance(pattern, torch.Tensor):
        yield pattern.nonzero(as_tuple=True) if pattern.dtype == torch.bool else rows(
            torch.arange(len(pattern), device=DEVICE), pattern)
        return
    hook = ToyHook("pattern", pattern).verify(ANSWERS)
    whole = {sources: A, targets: B}
    case = hook.asks(source, target, link)
    if case == {source}:
        for s in ids(len(A)):
            yield rows(s, hook({source: A.at(s), **whole}, key, s))
    elif case == {target}:
        for t in ids(len(B)):
            yield rows(t, hook({target: B.at(t), **whole}, key, t))[::-1]
    elif case == {source, target}:
        t = torch.arange(len(B), device=DEVICE)
        for s in ids(len(A)):
            pair = s[:, None] * len(B) + t
            yes = hook({source: A.at(s[:, None]), target: B.at(t), **whole}, key, pair)
            yes = torch.as_tensor(yes, device=DEVICE).expand(pair.shape)
            if yes.dtype != torch.bool:
                yes = Draws(key + 1, pair).random() < yes
            i, j = yes.nonzero(as_tuple=True)
            yield s[i], t[j]
    elif case == {link}:
        for i in ids(ToyHook("links", pattern.links).verify({sources, targets})(whole)):
            yield hook({link: SimpleNamespace(index=i), **whole}, key, i)
    else:
        raise TypeError(f"a pattern asks for source, target, both, or link, not {[t.__name__ for t in case]}")


class Links:
    """The links by source, then target; given: where each was in the pattern's own order."""

    def __init__(self, pattern, A, B, key=0, batch=1 << 16):
        s, t = (torch.cat(x) for x in zip(*answers(pattern, A, B, key, batch)))
        real = ((s >= 0) & (t >= 0)).nonzero().flatten()
        s, t = s[real], t[real]
        # a population given as None: as large as the links need it
        self.A, self.B = A or Neurons(int(s.max()) + 1), B or Neurons(int(t.max()) + 1)
        if int(s.max()) >= len(self.A) or int(t.max()) >= len(self.B):
            raise IndexError("a link to a neuron that doesn't exist")
        order = torch.argsort(s * len(self.B) + t, stable=True)
        self.source, self.target, self.n = s[order], t[order], len(order)
        self.given = real[order]
        self.shape = pattern.shape if isinstance(pattern, torch.Tensor) else None
        self.matrix = self.shape is not None and pattern.dtype == torch.bool

    def value(self, x, key=0, kernel=False):
        """An edge value, a number a link."""
        if isinstance(x, (int, float)):
            return torch.full((self.n,), float(x), device=DEVICE)
        if isinstance(x, torch.Tensor):  # a tensor the shape of the pattern's: the same place, the same link
            if x.shape == self.shape:
                return x[self.source, self.target] if self.matrix else x.flatten()[self.given]
            return x.expand(self.n)
        hook = ToyHook("value", x).verify(ANSWERS)
        index = torch.arange(self.n, device=DEVICE)
        given = {source: self.A.at(self.source), target: self.B.at(self.target), link: SimpleNamespace(index=index)}
        case, lanes = hook.asks(source, target, link), index
        if case == {source}:
            lanes = self.source  # (one draw a source)
        elif case == {target}:
            lanes = self.target
        if kernel:
            assert lanes is index
            return hook.kernel(given, self.n, key)
        return hook(given, key, lanes)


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
def test_the_batches_do_not_matter(name):
    to = A if name in ("one to one", "line") else B
    whole, small = (Links(PATTERNS[name], A, to, key=3, batch=b) for b in (1 << 16, 17))
    assert whole.n > 0 and torch.equal(whole.source, small.source) and torch.equal(whole.target, small.target)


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
    got = Links(pattern, A, to)
    assert sorted(want) == list(zip(got.source.tolist(), got.target.tolist()))


def test_the_degrees():
    count = lambda x, n: torch.bincount(x, minlength=n).float()
    out, into = Links(fixed_outdegree(7), A, B), Links(fixed_indegree(7), A, B)
    assert (count(out.source, 300) == 7).all() and count(out.target, 200).std() > 1
    assert (count(into.target, 200) == 7).all() and count(into.source, 300).std() > 1
    big = Neurons(2000)
    total = Links(fixed_total(0.1), big, big)
    assert total.n == round(math.log(0.9) / math.log1p(-1 / 2000**2))
    spread = math.sqrt(total.n / 2000)  # both ends vary, as a multinomial's do
    assert all(abs(float(count(x, 2000).std()) / spread - 1) < 0.1 for x in (total.source, total.target))
    near = Links(by_distance(0.1), A, B)
    p = torch.exp(-(A.attrs["x"][:, None] - B.attrs["x"]).abs() / 0.1)
    assert abs(near.n - float(p.sum())) < 4 * float((p * (1 - p)).sum()) ** 0.5


# ------------------------------------------------------------ given as tensors


def test_tensors_are_answers_already_there():
    same = lambda a, b: torch.equal(a.source, b.source) and torch.equal(a.target, b.target)
    hook = Links(fixed_outdegree(7), A, B)
    table = hook.target.view(300, 7)
    s = torch.arange(300, device=DEVICE)
    assert same(Links(table, A, B), hook)  # targets a source, the sources implied
    assert same(Links((s, table), A, B), hook)  # both given
    assert same(Links((hook.source, hook.target), A, B), hook)  # a link each
    some = torch.tensor([5, 2], device=DEVICE)  # only some sources, not in order
    few = Links((some, table[some]), A, B)
    assert few.source.tolist() == [2] * 7 + [5] * 7 and few.target.tolist() == table[[2, 5]].flatten().tolist()
    matrix = torch.rand(300, 200, device=DEVICE) < 0.1
    got = Links(matrix, A, B)
    assert got.n == int(matrix.sum()) and matrix[got.source, got.target].all()
    ragged = torch.tensor([[1, 0], [2, -1], [-1, -1]], device=DEVICE)
    got = Links(ragged, Neurons(3), Neurons(3))
    assert (got.source.tolist(), got.target.tolist()) == ([0, 0, 1], [0, 1, 2])


def test_values_lie_as_their_pattern_does():
    table = torch.tensor([[2, 0], [1, -1], [0, 2]], device=DEVICE)
    weight = torch.tensor([[0.2, 0.0], [1.1, 9.9], [2.0, 2.2]], device=DEVICE)
    links = Links(table, Neurons(3), Neurons(3))
    assert torch.allclose(links.value(weight), links.source + 0.1 * links.target)
    W = torch.randn(30, 20, device=DEVICE) * (torch.rand(30, 20, device=DEVICE) < 0.3)
    links = Links(W != 0, Neurons(30), Neurons(20))  # a weight matrix: the pattern and the values
    dense = torch.zeros_like(W)
    dense[links.source, links.target] = links.value(W)
    assert torch.equal(dense, W)


# ------------------------------------------------------------ the size of a population


def test_a_population_from_its_links():
    def spread(s: source):
        return 2 * s.index, 2 * s.index + 1

    assert len(Links(spread, Neurons(5), None).B) == 10
    table = torch.tensor([[2, 0], [1, 6]], device=DEVICE)
    links = Links(table, None, None)
    assert (len(links.A), len(links.B)) == (2, 7)
    hook = ToyHook("pattern", fixed_outdegree(3))  # it asks for its targets: they have to be there
    assert hook.verify(ANSWERS).asks(targets) and not ToyHook("pattern", one_to_one).verify(ANSWERS).asks(targets)
    with pytest.raises(IndexError):
        Links(one_to_one, Neurons(5), Neurons(4))


# ------------------------------------------------------------ edge values: one hook, stored or computed in a kernel


def near(s: source, t: target):
    return 0.5 * abs(s.x - t.x) if s.x < t.x else 0.1


class normal:
    def __init__(self, mean, std):
        self.mean, self.std = mean, std

    def __call__(self, i: link):
        w = random.gauss(self.mean, self.std)
        return w if w > 0 else 0.0


def uniform(i: link):
    return 1.0 + random.random() * random.random()


@pytest.mark.parametrize("value", [by_distance(0.2), near, uniform, normal(0.1, 0.05)])
def test_the_same_in_torch_and_in_a_kernel(value):
    links = Links(fixed_indegree(50), A, B)
    stored, computed = links.value(value, key=5), links.value(value, key=5, kernel=True)
    assert torch.allclose(stored, computed, atol=1e-6) and stored.std() > 0
    drawn = value is uniform or isinstance(value, normal)
    assert torch.equal(stored, links.value(value, key=6)) != drawn


def test_a_value_a_source():
    def strength(s: source):
        return random.gauss(1.0, 0.1)

    links = Links(fixed_outdegree(7), A, B)
    w = links.value(strength).view(300, 7)
    assert (w == w[:, :1]).all() and len(w[:, 0].unique()) > 290


# ------------------------------------------------------------ an edge's forward


class stdp:
    def __init__(self):
        self.weight, self.last, self.rate = 0.3, 0.0, 0.01

    def forward(self, now: time, to: target):
        dt = now - to.fired
        self.weight = self.weight + self.rate * (math.exp(-dt / 20) if to.fired > self.last else -0.5)
        self.last = now


def test_forward_on_many_links():
    """Plain Python a link at a time, torch, and a kernel."""
    n, g = 3000, torch.Generator().manual_seed(0)
    fired, last = (torch.rand(n, generator=g).to(DEVICE) * 100 for _ in range(2))
    fresh = lambda: SimpleNamespace(weight=torch.full((n,), 0.3, device=DEVICE), last=last.clone(), rate=0.01)
    hook = ToyHook("forward", stdp().forward).verify({time, source, target})
    assert hook.assigned_members == {"weight", "last"} and hook.asks(source, target) == {target}
    given = {time: 100.0, target: SimpleNamespace(fired=fired)}
    in_torch, in_kernel, want = fresh(), fresh(), []
    hook(given, owner=in_torch)
    assert hook.kernel(given, n, owner=in_kernel) is None
    for f, l in zip(fired.tolist(), last.tolist()):
        one = stdp()
        one.last = l
        one.forward(100.0, SimpleNamespace(fired=f))
        want.append(one.weight)
    for got in (in_torch, in_kernel):
        assert torch.allclose(got.weight.cpu(), torch.tensor(want), atol=1e-6)
        assert (torch.as_tensor(got.last) == 100).all()

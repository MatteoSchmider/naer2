"""
Edge values by type, and edge forward: a greenfield toy, outside the library (EDGES.md is the note it simplifies).

VALUES. An edge attr is an EdgeValue. What was assigned picks its type (as_value), and the type is the only place that
knows what that means; the connection, the generated kernel and the hooks treat every value alike:

    assigned                                     type       on the device
    a number                                     Constant   a word a connection
    a tensor, one value a link                   PerLink    a slot of the link's block
    a function of the links, torch               Rule       drawn at the build -> PerLink
    a triton.jit function (Formula(fn, ...))     Formula    its parameters, a word each: computed where it is read

    build(links, written)   the value as it lives on the device -- itself, or PerLink where a hook writes it
    replace(new)            another value set on a running network
    kind                    the values a kernel reads with the same code (the type; a Formula's function too)
    group(values)           how a kernel reads all values of one kind: a jitted load function and its tables, a row a
                            connection
    read(links)             what the user gets back

FORWARD is the first part of receive. Where receive runs, a lane is a target neuron holding its next input: the time,
the target's state and the edge's attrs are all there. So an edge's forward(self, time, target) and the node's
receive(self, time, edge) are generated as one function, target.x the node's own x:

    receive(state, hit, time, edge, conn) -> state, edge

THE KERNEL is the fused kernel's receive step (naer2/transpiler/templates/fused.py, _walk_batch: OW = 1) and nothing
around it. One program a group of neurons, a neuron a lane; its inbox -- which record, which of its links -- comes
ready from the host, where the real one pulls, merges, counts and places. Then, a step an input:

    record (time, conn << 24 | source, first link, links)  ->  link  ->  the link's block, every attr at once
    receive (forward in it)
    the attrs forward assigned, back to the link

The neurons' state is apart from that: loaded once before the steps, stored once after them.

    python toys/edge_values.py
"""

import ast
import functools
import importlib.util
import inspect
import math
import numbers
import pathlib
import statistics
import tempfile
import textwrap
import time
import types
import zlib
from typing import Any, NamedTuple

import torch
import triton
import triton.language as tl

DEVICE = "cuda"
GROUP = 256  # neurons a program
NONE = 255


# ------------------------------------------------------------ what a kernel gets


class Group(NamedTuple):
    """The values of one kind: g.load(g.data, block, conn, link, source, target, mask)."""

    load: tl.constexpr
    data: Any


class Mixed(NamedTuple):
    """An attr over all connections: its groups, and which one each connection's value is in (NONE: it has none) --
    None where one group holds every connection: nothing to choose. slot: where a connection's block has it (None: no
    connection's has)."""

    which: Any
    groups: Any
    slot: Any


class Blocks(NamedTuple):
    """The connections' blocks: each one's address and its slots a link (0: no block)."""

    address: Any
    stride: Any


class Params(NamedTuple):
    """The data of a group of formulas: their function, and its parameters, a column each."""

    fn: tl.constexpr
    seed: Any
    columns: Any


@triton.jit
def _column(x, i):
    """Column i (a lane its own) of x [lanes, C]."""
    return tl.sum(tl.where(tl.arange(0, x.shape[1])[None, :] == i[:, None], x, 0), axis=1)


@triton.jit
def _record(records, r, mask):
    """Records r, whole: (time, source word, first link)."""
    x = tl.load(records + 4 * r[:, None] + tl.arange(0, 4)[None, :], mask=mask[:, None], other=0)
    zero = tl.zeros_like(r)
    return _column(x, zero).to(tl.float32, bitcast=True), _column(x, zero + 1), _column(x, zero + 2)


@triton.jit
def _slot_address(blocks, slot, conn, link, mask):
    base = tl.load(blocks.address + conn, mask=mask, other=0).to(tl.pointer_type(tl.float32))
    return base + link * tl.load(blocks.stride + conn, mask=mask, other=0) + slot


@triton.jit
def _load_block(blocks, conn, link, mask, SLOTS: tl.constexpr):
    """Every per-link attr of each lane's link, [lanes, SLOTS]: one load."""
    first = _slot_address(blocks, 0, conn, link, mask)
    stride = tl.load(blocks.stride + conn, mask=mask, other=0)
    cols = tl.arange(0, SLOTS)[None, :]
    return tl.load(first[:, None] + cols, mask=mask[:, None] & (cols < stride[:, None]), other=0.0)


@triton.jit
def _load_group(g, block, conn, link, source, target, mask):
    return g.load(g.data, block, conn, link, source, target, mask)


@triton.jit
def _load(v, block, conn, link, source, target, mask):
    """An attr's value on every lane, whatever its connection's kind."""
    if v.which is None:
        x = _load_group(v.groups[0], block, conn, link, source, target, mask)
    else:
        kind = tl.load(v.which + conn, mask=mask, other=255)
        x = tl.zeros_like(link).to(tl.float32)
        for k in tl.static_range(len(v.groups)):
            mine = mask & (kind == k)
            x = tl.where(mine, _load_group(v.groups[k], block, conn, link, source, target, mine), x)
    return x


@triton.jit
def _store(v, blocks, conn, link, x, mask):
    """An attr forward assigned, back to its links (stored a link there: EdgeValue.build)."""
    slot = tl.load(v.slot + conn, mask=mask, other=0)
    tl.store(_slot_address(blocks, slot, conn, link, mask), x, mask=mask)


@triton.jit
def _load_constant(data, block, conn, link, source, target, mask):
    return tl.load(data + conn, mask=mask, other=0.0)


@triton.jit
def _load_slot(data, block, conn, link, source, target, mask):
    return _column(block, tl.load(data + conn, mask=mask, other=0))


@triton.jit
def _load_formula(data, block, conn, link, source, target, mask):
    params = ()
    for i in tl.static_range(len(data.columns)):
        params = params + (tl.load(data.columns[i] + conn, mask=mask, other=0.0),)
    return data.fn(params, tl.load(data.seed + conn, mask=mask, other=0), link, source, target)


@triton.jit
def _store_all(out, v, source, target, n, BLOCK: tl.constexpr):
    link = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = link < n
    s, t = tl.load(source + link, mask=mask, other=0), tl.load(target + link, mask=mask, other=0)
    tl.store(out + link, _load(v, None, tl.zeros_like(link), link, s, t, mask), mask=mask)


# ------------------------------------------------------------ the values


def _row(values, of, dtype):
    """A table with a row a connection: of(value), 0 where it isn't of this group (None)."""
    return torch.tensor([0 if v is None else of(v) for v in values], dtype=dtype, device=DEVICE)


class EdgeValue:
    nbytes = 0

    def build(self, links, written: bool) -> "EdgeValue":
        return self.per_link(links) if written else self

    def replace(self, new: "EdgeValue") -> "EdgeValue":
        return new

    def per_link(self, links) -> "PerLink":
        """This value stored for every link: one kernel for every type, it only loads."""
        out = torch.empty(links.n, device=DEVICE)
        _store_all[(-(-links.n // 1024),)](out, mixed([self]), links.source, links.target, links.n, 1024)
        return PerLink(out)

    @property
    def kind(self):
        return type(self)

    def read(self, links):
        return self.per_link(links).data


class Constant(EdgeValue):
    def __init__(self, number):
        self.data = float(number)

    @staticmethod
    def group(values):
        return Group(_load_constant, _row(values, lambda v: v.data, torch.float32))

    def read(self, links):
        return self.data


class PerLink(EdgeValue):
    """data: a tensor of its own, or, its connection built, its slot of the links' blocks (a view)."""

    slot = None

    def __init__(self, tensor):
        self.data = tensor

    def per_link(self, links):
        if self.data.shape != (links.n,):
            raise ValueError(f"one value a link: {links.n}, not a tensor of {tuple(self.data.shape)}")
        return PerLink(self.data.to(DEVICE, torch.float32, copy=True))

    def build(self, links, written):
        return self.per_link(links)

    def replace(self, new):
        if not isinstance(new, PerLink):
            return new
        self.data.copy_(new.data)  # (in place: every address stays)
        return self

    def read(self, links):
        return self.data

    @staticmethod
    def group(values):
        return Group(_load_slot, _row(values, lambda v: v.slot, torch.int32))

    nbytes = property(lambda self: 4 * self.data.numel())


class Rule(EdgeValue):
    """fn(links) -> one value a link: torch, on the device, a chunk of links at a time. links has source, target, n,
    and a generator."""

    CHUNK = 1 << 22

    def __init__(self, fn):
        self.fn = fn

    def per_link(self, links):
        return PerLink(torch.cat([self.fn(chunk) for chunk in links.chunks(self.CHUNK)])).per_link(links)

    def build(self, links, written):
        return self.per_link(links)


class Formula(EdgeValue):
    """fn(params, seed, link, source, target), a triton.jit function: a value that needs no memory, computed where a
    kernel reads it. Stored like any other where a hook writes it. The seed is the connection's and the attr's."""

    def __init__(self, fn, *params, seed=None):
        self.fn, self.params, self.seed = fn, params, seed

    def _seeded(self, links):
        return Formula(self.fn, *self.params, seed=links.seed if self.seed is None else self.seed)

    def build(self, links, written):
        return self.per_link(links) if written else self._seeded(links)

    def per_link(self, links):
        return EdgeValue.per_link(self._seeded(links), links)

    @property
    def kind(self):
        return self.fn, len(self.params)

    @staticmethod
    def group(values):
        first = next(v for v in values if v is not None)
        columns = tuple(_row(values, lambda v: v.params[i], torch.float32) for i in range(len(first.params)))
        return Group(_load_formula, Params(first.fn, _row(values, lambda v: v.seed, torch.int32), columns))


@functools.singledispatch
def as_value(x) -> EdgeValue:
    if callable(x):
        return Rule(x)
    raise TypeError(f"an edge value is a number, a tensor or a function, not {type(x).__name__}")


as_value.register(EdgeValue, lambda x: x)
as_value.register(numbers.Real, Constant)
as_value.register(torch.Tensor, lambda x: PerLink(x) if x.dim() else Constant(x))


def mixed(values) -> Mixed:
    """One attr's values, a connection each (None: it has no such attr), for a kernel."""
    kinds = list(dict.fromkeys(v.kind for v in values if v is not None))
    groups = tuple(next(v for v in values if v is not None and v.kind == k)
                   .group([v if v is not None and v.kind == k else None for v in values]) for k in kinds)
    which = torch.tensor([NONE if v is None else kinds.index(v.kind) for v in values], dtype=torch.uint8,
                         device=DEVICE)
    slots = [getattr(v, "slot", None) for v in values]
    slot = None if slots == [None] * len(slots) else torch.tensor([s or 0 for s in slots], dtype=torch.int32,
                                                                  device=DEVICE)
    return Mixed(None if len(groups) == 1 and None not in values else which, groups, slot)


# ------------------------------------------------------------ connections


class Links:
    """The links of a connection, or a chunk of them: by source, targets ascending."""

    def __init__(self, source, target, seed=0):
        self.source, self.target, self.n, self.seed = source, target, len(source), seed

    @property
    def generator(self):
        return torch.Generator(DEVICE).manual_seed(self.seed)

    def seeded(self, *names):
        return Links(self.source, self.target, zlib.crc32(repr(names).encode()) >> 1)

    def chunks(self, size):
        for i in range(0, self.n, size):
            yield Links(self.source[i:i + size], self.target[i:i + size], self.seed + i)

    @functools.cached_property
    def segments(self):
        """(source, group, first link, links) of every segment: a source's links into one group, side by side."""
        key = self.source.long().cpu() * (1 << 32) + self.target.long().cpu() // GROUP
        first = torch.ones(self.n, dtype=torch.bool)
        first[1:] = key[1:] != key[:-1]
        first = first.nonzero().flatten()
        return key[first] >> 32, key[first] & 0xFFFFFFFF, first, torch.diff(first, append=torch.tensor([self.n]))


class Connection:
    """conn.x = value, conn.x: the same before and while it runs. The edge class's own attrs are the defaults."""

    def __init__(self, edge, links, target):
        self.__dict__.update(edge=edge, links=links, number=len(target.incoming), target=target, built=False,
                             hooks=Hooks(edge, target.node), values={}, block=None)
        for name in self.hooks.attrs:
            if hasattr(edge, name):
                self.values[name] = as_value(getattr(edge, name))
        target.incoming.append(self)

    def __setattr__(self, name, value):
        if name not in self.hooks.attrs:
            raise AttributeError(f"no hook reads edge.{name} (there is: {', '.join(self.hooks.attrs)})")
        value = as_value(value)
        if self.built:
            value = self.values[name].replace(self._built(name, value))
        if value is not self.values.get(name):
            self.values[name] = value
            if self.built:
                self._place()

    def __getattr__(self, name):
        if name not in self.values:
            raise AttributeError(name)
        return self.values[name].read(self.links.seeded(self.number, name))

    def _built(self, name, value):
        return value.build(self.links.seeded(self.number, name), name in self.hooks.written)

    def _place(self):
        """The per-link attrs side by side, a block a link."""
        stored = [v for _, v in sorted(self.values.items()) if isinstance(v, PerLink)]
        block = torch.stack([v.data for v in stored], dim=1) if stored else None
        for i, v in enumerate(stored):
            v.slot, v.data = i, block[:, i]
        self.__dict__["block"] = block
        self.target.args = None

    def build(self):
        for name in self.hooks.attrs:
            if name not in self.values:
                raise ValueError(f"edge.{name} is read, but has no value")
            self.values[name] = self._built(name, self.values[name])
        self.__dict__["built"] = True
        self._place()


# ------------------------------------------------------------ the hooks, generated


class Hooks:
    """An edge's forward and a node's receive as statements: edge attrs as edge_x, the neuron's as node_x whoever names
    them (receive's self, forward's target), a hook's time as time. Straight-line hooks, with `a if c else b`."""

    def __init__(self, edge, node):
        self.forward = self._body(getattr(edge, "forward", None), {"self": "edge_", "target": "node_"})
        self.receive = self._body(node.receive, {"self": "node_", "edge": "edge_"})
        names = lambda body, prefix, context: {
            n.id[5:] for s in body for n in ast.walk(s)
            if isinstance(n, ast.Name) and n.id.startswith(prefix) and isinstance(n.ctx, context)}
        both, written = self.forward + self.receive, ast.Store
        self.attrs = sorted(names(both, "edge_", ast.expr_context))
        self.written = names(self.forward, "edge_", written)
        if names(self.receive, "edge_", written) or names(self.forward, "node_", written):
            raise ValueError("a receive assigns the neuron's attrs, a forward the edge's: each only its own")

    @staticmethod
    def _body(hook, owners):
        if hook is None:
            return []

        class Lower(ast.NodeTransformer):
            def visit_Attribute(self, node):
                if isinstance(node.value, ast.Name) and node.value.id in owners:
                    return ast.copy_location(ast.Name(owners[node.value.id] + node.attr, node.ctx), node)
                if isinstance(node.value, ast.Name) and node.value.id == "math":
                    return ast.parse(f"tl.{node.attr}", mode="eval").body
                return self.generic_visit(node)

            def visit_IfExp(self, node):
                node = self.generic_visit(node)
                return ast.Call(ast.parse("tl.where", mode="eval").body, [node.test, node.body, node.orelse], [])

        tree = Lower().visit(ast.parse(textwrap.dedent(inspect.getsource(hook))))
        return [s for s in tree.body[0].body if not isinstance(s, ast.Pass)]


def _masked(body, mask):
    """A hook's statements on the lanes of mask: what it assigns to the edge or the neuron changes only there."""
    lines = []
    for s in body:
        target = s.target if isinstance(s, ast.AugAssign) else s.targets[0]
        value = ast.unparse(ast.BinOp(target, s.op, s.value) if isinstance(s, ast.AugAssign) else s.value)
        kept = target.id.startswith(("edge_", "node_"))
        lines.append(f"{target.id} = tl.where({mask}, {value}, {target.id})" if kept else f"{target.id} = {value}")
    return lines


def kernel_source(hooks, state, attrs) -> str:
    """The kernel of a node's receive and its connections' forwards (hooks: a connection each); state: the neuron's
    attrs. It never asks what kind of value an edge attr has."""
    written = [a for a in attrs if any(a in h.written for h in hooks)]
    tup = lambda names: "(" + "".join(f"{n}, " for n in names) + ")"
    states, edges = tup(f"node_{a}" for a in state), tup(f"edge_{a}" for a in attrs)
    lines = [f"{states} = state", f"{edges} = edge"]
    forwards: dict = {}  # code -> the connections with it
    for i, h in enumerate(hooks):
        if h.forward:
            forwards.setdefault("\n".join(ast.unparse(s) for s in h.forward), []).append(i)
    for conns in forwards.values():
        mine = "hit" if len(conns) == len(hooks) else f"hit & ({' | '.join(f'(conn == {c})' for c in conns)})"
        lines += [f"mine = {mine}", *_masked(hooks[conns[0]].forward, "mine")]
    lines += _masked(hooks[0].receive, "hit") + [f"return {states}, {edges}"]
    indent = lambda ls, n: textwrap.indent("\n".join(ls), " " * n)
    has = lambda a: f"hit & ({' | '.join(f'(conn == {i})' for i, h in enumerate(hooks) if a in h.written)})"
    stores = [f"_store(v_{a}, blocks, conn, link, edge_{a}, {has(a)})" for a in written]
    stores += ["tl.debug_barrier()  # (a link again in the next step: read as stored here)"] if stores else []
    return f'''\
import triton
import triton.language as tl
from {__name__} import _load, _load_block, _record, _store


@triton.jit
def receive(state, hit, time, edge, conn):
{indent(lines, 4)}


@triton.jit
def kernel(inbox, depth, width, records, blocks, n, {"".join(f"s_{a}, " for a in state)}{"".join(
        f"v_{a}, " for a in attrs)}GROUP: tl.constexpr, SLOTS: tl.constexpr):
    group = tl.program_id(0)
    node = group * GROUP + tl.arange(0, GROUP)
    alive = node < n
{indent([f"node_{a} = tl.load(s_{a} + node, mask=alive, other=0.0)" for a in state], 4)}
    for k in range(0, tl.load(depth + group)):
        # each neuron's k-th input: its record, and which of the record's links
        entry = tl.load(inbox + node * width + k, mask=alive, other=-1)
        hit = entry >= 0
        time, word, first = _record(records, (entry >> 32).to(tl.int32), hit)
        conn, source = (word >> 24) & 0xFF, word & 0xFFFFFF
        link = first + (entry & 0xFFFFFFFF).to(tl.int32)
        # the link's attrs
        block = _load_block(blocks, conn, link, hit, SLOTS) if SLOTS > 0 else None
{indent([f"edge_{a} = _load(v_{a}, block, conn, link, source, node, hit)" for a in attrs], 8)}
        {states}, {edges} = receive({states}, hit, time, {edges}, conn)
{indent(stores, 8)}
{indent([f"tl.store(s_{a} + node, node_{a}, mask=alive)" for a in state], 4)}
'''


def load_kernel(source: str):
    with tempfile.TemporaryDirectory() as folder:  # (Triton reads a kernel's source from its file, once)
        path = pathlib.Path(folder) / "toy_kernel.py"
        path.write_text(source)
        spec = importlib.util.spec_from_file_location("toy_kernel", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module.kernel


# ------------------------------------------------------------ the target population


class Inbox:
    """What the real kernel's pull, merge, count and place make of the sources' spikes (here on the host): the records
    in time order, and every neuron's inputs in that order -- an entry: record << 32 | which of its links."""

    def __init__(self, conns, spikes, n):
        source, when = spikes
        rows = []  # (group, time, connection, source, first link, links) a record
        for i, conn in enumerate(conns):
            seg_source, seg_group, seg_first, seg_n = conn.links.segments
            lo, hi = torch.searchsorted(seg_source, source), torch.searchsorted(seg_source, source, right=True)
            spike = torch.repeat_interleave(torch.arange(len(source)), hi - lo)
            seg = torch.arange(len(spike)) - torch.repeat_interleave(torch.cumsum(hi - lo, 0) - (hi - lo), hi - lo)
            seg = seg + lo[spike]
            rows.append((seg_group[seg], when[spike], torch.full_like(seg, i),
                         source[spike], seg_first[seg], seg_n[seg]))
        group, time, conn, source, first, links = (torch.cat(c) for c in zip(*rows))
        order = torch.arange(len(group))
        for key in (source, conn, time, group):
            order = order[torch.argsort(key[order], stable=True)]
        group, time, conn, source, first, links = (x[order] for x in (group, time, conn, source, first, links))
        self.records = torch.stack([time.float().view(torch.int32), (conn << 24 | source).int(), first.int(),
                                    links.int()], 1).to(DEVICE)
        record = torch.repeat_interleave(torch.arange(len(links)), links)
        place = torch.arange(len(record)) - (torch.cumsum(links, 0) - links)[record]
        targets = [c.links.target.long().cpu() for c in conns]
        link, target = first[record] + place, torch.empty(len(record), dtype=torch.long)
        for i, t in enumerate(targets):
            mine = conn[record] == i
            target[mine] = t[link[mine]]
        order = torch.argsort(target, stable=True)
        counts = torch.bincount(target, minlength=n)
        k = torch.arange(len(order)) - (torch.cumsum(counts, 0) - counts)[target[order]]
        self.width = max(int(counts.max()), 1)
        entries = torch.full((n, self.width), -1, dtype=torch.long)
        entries[target[order], k] = (record << 32 | place)[order]
        self.entries = entries.to(DEVICE)
        pad = torch.nn.functional.pad(counts, (0, -n % GROUP)).view(-1, GROUP)
        self.depth = pad.max(1).values.int().to(DEVICE)
        self.n = len(record)
        # (for the check in Python: every input, a neuron's in order)
        self.inputs = [x[order].tolist() for x in (target, time[record], conn[record], link, source[record])]


class Population:
    """The target of its connections: one kernel for all of them."""

    def __init__(self, node, n):
        self.node, self.n, self.incoming, self.kernel, self.args = node, n, [], None, None
        self.state = {a: torch.full((n,), float(v), device=DEVICE) for a, v in vars(node).items()}

    def build(self):
        for conn in self.incoming:
            conn.build()
        self.attrs = sorted(set().union(*(c.hooks.attrs for c in self.incoming)))
        self.source = kernel_source([c.hooks for c in self.incoming], list(self.state), self.attrs)
        self.kernel = load_kernel(self.source)

    def _arguments(self):
        blocks = [c.block for c in self.incoming]
        table = lambda of, dtype: torch.tensor([0 if b is None else of(b) for b in blocks], dtype=dtype, device=DEVICE)
        self.slots = max([0] + [b.shape[1] for b in blocks if b is not None])
        self.slots = 1 << (self.slots - 1).bit_length() if self.slots else 0  # (a vector load's width)
        self.values = {a: mixed([c.values.get(a) for c in self.incoming]) for a in self.attrs}
        self.args = (Blocks(table(lambda b: b.data_ptr(), torch.int64), table(lambda b: b.shape[1], torch.int32)),
                     tuple(self.values.values()))

    def deliver(self, spikes):
        """spikes: (sources, times), every connection's sources the same population; or an Inbox made of them."""
        if self.kernel is None:
            self.build()
        inbox = spikes if isinstance(spikes, Inbox) else Inbox(self.incoming, spikes, self.n)
        if self.args is None:
            self._arguments()
        blocks, values = self.args
        self.kernel[(len(inbox.depth),)](inbox.entries, inbox.depth, inbox.width, inbox.records, blocks, self.n,
                                         *self.state.values(), *values, GROUP, self.slots)
        return inbox


# ------------------------------------------------------------ the examples


class accumulator:
    def __init__(self):
        self.current = 0.0

    def receive(self, time, edge):
        self.current += edge.weight


class spiking:
    """Leaky, fires inside receive: its state changes between two inputs of one delivery."""

    def __init__(self, theta=1.0):
        self.v, self.last, self.fired, self.theta = 0.0, -1000.0, -1000.0, theta

    def receive(self, time, edge):
        v = self.v * math.exp((self.last - time) / 20.0) + edge.weight
        self.last = time
        self.fired = time if v > self.theta else self.fired
        self.v = 0.0 if v > self.theta else v


class static:
    def __init__(self, weight=None):
        if weight is not None:
            self.weight = weight


class plastic:
    def __init__(self, weight, factor):
        self.weight, self.factor = weight, factor

    def forward(self):
        self.weight += self.factor


class stdp:
    """Pair STDP, nearest spikes, all of it when an input arrives: what the target fired since this link's last input
    strengthens it, the target's latest spike weakens it. Two attrs forward writes, both the link's own."""

    def __init__(self, weight, up=0.02, down=0.02):
        self.weight, self.up, self.down, self.last = weight, up, down, -1000.0

    def forward(self, time, target):
        self.weight += self.up * math.exp((self.last - target.fired) / 20.0) if target.fired > self.last else 0.0
        self.weight -= self.down * math.exp((target.fired - time) / 20.0)
        self.last = time


class by_distance:
    """The draw as a hook of the edge: an attr that is a method."""

    def __init__(self, scale):
        self.scale = scale

    def weight(self, links):
        near = torch.exp(-(links.source - links.target).abs() / self.scale)
        return near * torch.rand(links.n, device=DEVICE, generator=links.generator)


@triton.jit
def _normal(params, seed, link, source, target):
    return params[0] + params[1] * tl.randn(seed, link)


@triton.jit
def _ramp(params, seed, link, source, target):
    return params[0] * (source - target).to(tl.float32)


def normal(mean, std):
    return Formula(_normal, mean, std)


def torch_normal(mean, std):
    return lambda links: mean + std * torch.randn(links.n, device=DEVICE, generator=links.generator)


N = 600


def random_links(n, seed, targets=N):
    g = torch.Generator().manual_seed(seed)
    source, target = (torch.randint(0, m, (n,), generator=g) for m in (N, targets))
    order = torch.argsort(source * targets + target)
    return Links(source[order].int().to(DEVICE), target[order].int().to(DEVICE))


def random_spikes(n, t0=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, N, (n,), generator=g), t0 + torch.rand(n, generator=g).sort().values * 10.0


def network(edges, n, node=accumulator, targets=N):
    pop = Population(node(), targets)
    return pop, [Connection(edge, random_links(n + 100 * i, i, targets), pop) for i, edge in enumerate(edges)]


class InPython:
    """The same hooks, called: an input at a time, on plain numbers."""

    def __init__(self, pop):
        self.pop = pop
        value = lambda x, n: x.tolist() if isinstance(x, torch.Tensor) else [x] * n
        self.links = [{a: value(getattr(c, a), c.links.n) for a in c.hooks.attrs} for c in pop.incoming]
        self.neurons = [types.SimpleNamespace(**dict(zip(pop.state, row)))
                        for row in zip(*(s.tolist() for s in pop.state.values()))]

    def deliver(self, inbox):
        for target, time, conn, link, _source in zip(*inbox.inputs):
            attrs, neuron = self.links[conn], self.neurons[target]
            edge = types.SimpleNamespace(**{a: v[link] for a, v in attrs.items()})
            forward = getattr(type(self.pop.incoming[conn].edge), "forward", None)
            if forward:
                forward(edge, *(time, neuron)[:forward.__code__.co_argcount - 1])
            type(self.pop.node).receive(neuron, time, edge)
            for a in attrs:
                attrs[a][link] = getattr(edge, a)

    def matches(self, tol=1e-3):
        same = lambda got, want: torch.allclose(torch.as_tensor(got).cpu().float(), torch.tensor(want).float(),
                                                rtol=tol,
                                                atol=tol)
        ok = all(same(s, [getattr(x, a) for x in self.neurons]) for a, s in self.pop.state.items())
        for conn, attrs in zip(self.pop.incoming, self.links):
            ok &= all(same(torch.as_tensor(getattr(conn, a)).expand(conn.links.n), v) for a, v in attrs.items())
        return "ok" if ok else "WRONG"


def run(pop, spikes):
    """A delivery on the device and in Python: the neurons' state and every edge attr after it."""
    if pop.kernel is None:
        pop.build()
    python = InPython(pop)
    python.deliver(pop.deliver(spikes))
    return python.matches()


def kinds(pop, name="weight"):
    return ", ".join(type(c.values[name]).__name__ if name in c.values else "-" for c in pop.incoming)


def main():
    print("1. Two connections into one population, every pair of types: one kernel source\n")
    ways = {"number": lambda n: 2.0, "tensor": lambda n: 2 + torch.rand(n),
            "torch rule": lambda n: torch_normal(2, 0.5),
            "method": None, "formula": lambda n: normal(2.0, 0.5)}
    sources = set()
    for a in ways:
        row = []
        for b in ways:
            pop, conns = network([static() if ways[w] else by_distance(300.0) for w in (a, b)], 5000)
            for conn, way in zip(conns, (a, b)):
                if ways[way]:
                    conn.weight = ways[way](conn.links.n)
            row.append(f"{b}: {run(pop, random_spikes(500))}")
            sources.add(pop.source)
        print(f"   {a:10s} with  " + "  ".join(row))
    print(f"\n   kernel sources: {len(sources)}")

    print("\n2. STDP: forward reads the time and the target, writes two attrs; the target fires between its inputs\n")
    pop, (conn,) = network([stdp(torch_normal(0.3, 0.05))], 20_000, spiking)
    ok = [run(pop, random_spikes(1500, 10.0 * i, i)) for i in range(4)]
    twice = random_spikes(1500, 0.0, 0)[0].bincount()
    print(f"   4 deliveries: {', '.join(ok)}; a source fires up to {int(twice.max())} times in one, "
          f"its links' last input "
          f"being the previous\n   weights 0.300 +- 0.050 -> {conn.weight.mean():.3f} +- {conn.weight.std():.3f}, "
          f"{int((pop.state['fired'] > 0).sum())} of {N} neurons fired")
    print("\n" + textwrap.indent(pop.source.split("import _load, _load_block, _record, _store")[1].strip(), "   "))

    print("\n3. Everything at once: static, plastic and STDP connections into one spiking population, every type\n")
    pop, conns = network([static(0.2), static(torch_normal(0.1, 0.05)), static(normal(0.1, 0.02)), plastic(0.1, 0.01),
                          stdp(normal(0.2, 0.05), up=torch_normal(0.02, 0.005)), static(Formula(_ramp, 1e-4)),
                          stdp(0.1)], 4000, spiking)
    ok = [run(pop, random_spikes(800, 10.0 * i, i)) for i in range(3)]
    for a in pop.attrs:
        print(f"   {a:7s} {kinds(pop, a)}")
    print(f"   slots a link: {[0 if c.block is None else c.block.shape[1] for c in conns]}, read together, {pop.slots} "
          f"wide\n   3 deliveries: {', '.join(ok)}")

    print("\n4. Changing one connection of a running network\n")
    pop, conns = network([static(1.0), static(normal(2.0, 0.5))], 5000)
    run(pop, random_spikes(500))
    for how, value in (("another number", 3.0), ("a tensor", torch.rand(5000)), ("another tensor", torch.rand(5000)),
                       ("a rule", torch_normal(0.0, 1.0)), ("a number again", 5.0)):
        before = conns[0].block
        conns[0].weight = value
        place = "" if conns[0].block is None else ", in place" if conns[0].block is before else ", a new block"
        print(f"   {how:15s} -> {type(conns[0].values['weight']).__name__ + place:20s} {run(pop, random_spikes(500))}")
    conns[0].weight = torch.ones(5000)
    conns[0].weight[:100] = 7.0
    print(f"   conn.weight[:100] = 7    {run(pop, random_spikes(500))}, {int((conns[0].weight == 7).sum())} changed")

    print("\n5. Mistakes\n")

    class overreaching:
        def __init__(self):
            self.weight = 1.0

        def forward(self, time, target):
            target.current += 1.0

    for what, act in (("conn.wieght = 1", lambda: setattr(conns[0], "wieght", 1)),
                      ("a tensor of 7", lambda: setattr(conns[0], "weight", torch.ones(7))),
                      ("a string", lambda: setattr(conns[0], "weight", "big")),
                      ("no value at all", lambda: network([static()], 100)[0].build()),
                      ("target.x assigned", lambda: network([overreaching()], 100))):
        try:
            act()
            print(f"   {what:18s} went through: WRONG")
        except (AttributeError, ValueError, TypeError) as e:
            print(f"   {what:18s} {type(e).__name__}: {e}")

    links, targets = 2_000_000, 16384
    print(f"\n6. What a delivery costs: {links / 1e6:.0f} M links into {targets} neurons, every source once\n")
    setups = {
        "static, a number": [static(0.01)], "static, a weight a link": [static(torch_normal(0.01, 0.001))],
        "static, drawn in the kernel": [static(normal(0.01, 0.001))],
        "4 connections, numbers": [static(0.01)] * 4, "2 of numbers, 2 of weights": [static(0.01),
                                                                                static(torch_normal(0.01, 0.001))] * 2,
        "plastic: 1 attr read, written": [plastic(0.01, 1e-5)], "STDP: 2 attrs read, written": [stdp(0.01)],
        "static, and STDP": [static(0.01), stdp(0.01)],
    }
    for how, edges in setups.items():
        pop, _ = network(edges, links // len(edges), spiking, targets)
        inbox = Inbox(pop.incoming, (torch.arange(N), torch.sort(torch.rand(N) * 10).values), targets)
        times = []
        for i in range(30):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pop.deliver(inbox)
            torch.cuda.synchronize()
            times.append(1e3 * (time.perf_counter() - t0))
        print(f"   {how:30s} {statistics.median(times[10:]):6.2f} ms")


if __name__ == "__main__":
    main()

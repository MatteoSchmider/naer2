"""ToyHook: naer2's Hook (hook.py) plus three things.

    hook.asks(source, target)       which of these its parameters ask for: the case it is
    hook({source: s, target: t})    run on whole tensors, a lane each, in torch
    hook.kernel({...}, n)           the same as a generated Triton kernel, over n lanes

A hook is written for one neuron or link, in plain Python (math, random, `a if c else b`). Its random numbers depend on
the key, the lane and the call alone: the same in both (but for the last bit's rounding), whatever the batches.
"""

import ast
import copy
import importlib.util
import inspect
import math
import pathlib
import tempfile

import torch

from hook import Hook

DEVICE = "cuda:0"
BLOCK = 1024

# what a hook can ask for, by its parameters' types
type source = None  # neurons: .index and their attrs
type target = None
type sources = None  # a whole population: len()
type targets = None
type link = None  # links: their number
type time = None


class ToyHook(Hook):
    def __init__(self, name, function):
        """function: a function, a method, or an object with a __call__ (its values: the hook's self)."""
        if not inspect.isroutine(function):
            function = function.__call__
        self.owner = getattr(function, "__self__", None)
        super().__init__(name, getattr(function, "__func__", function))

    def asks(self, *types) -> frozenset:
        return frozenset(t for t in types if t in self.parameter_type_to_name)

    def _arguments(self, values, owner) -> dict:
        """The hook's parameters by name."""
        args = {name: values[t] for t, name in self.parameter_type_to_name.items()}
        owner = self.owner if owner is None else owner
        return args if owner is None else {"self": owner, **args}

    def __call__(self, values, key=0, lanes=None, owner=None):
        """owner: what self is instead (a batch of links: a forward's self)."""
        tree = _Lower("_where", "_abs").visit(self._plain())
        scope = {**self.function.__globals__, "math": _TorchMath(), "random": Draws(key, lanes),
                 "_where": torch.where, "_abs": abs}
        exec(compile(ast.fix_missing_locations(ast.Module([tree], [])), f"<{self.name}>", "exec"), scope)
        return scope[tree.name](**self._arguments(values, owner))

    def kernel(self, values, n, key=0, owner=None):
        """What the hook returns, a value a lane (None: nothing); the attrs of self it assigns are stored in place."""
        args = self._arguments(values, owner)
        lower = _Lower("tl.where", "tl.abs", flat=args)
        body = lower.visit(self._plain()).body
        results = []
        if isinstance(body[-1], ast.Return):
            results, body[-1] = ["result"], ast.Assign([ast.Name("result", ast.Store())], body[-1].value)
        names = sorted(lower.used)
        passed = [getattr(args[p], a) if a else args[p] for p, a in names]
        names = [f"{p}_{a}" if a else p for p, a in names]
        lines = [f"{x} = tl.load(p_{x} + lane, mask=hit, other=0)" for x, v in zip(names, passed)
                 if isinstance(v, torch.Tensor)]
        lines += [ast.unparse(ast.fix_missing_locations(s)) for s in body if not isinstance(s, ast.Pass)]
        lines += [f"tl.store(p_{x} + lane, {x}, mask=hit)" for x in results + self._stored(names)]
        params = [f"p_{x}" if isinstance(v, torch.Tensor) else x for x, v in zip(names, passed)]
        source = "\n".join(["import triton", "import triton.language as tl", "", "", "@triton.jit",
                            f"def kernel({', '.join(['p_result', *params])}, n, key: 'i64', BLOCK: tl.constexpr):",
                            "    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)", "    hit = lane < n",
                            *(f"    {x}" for x in lines), ""])
        out = torch.empty(n if results else 0, device=DEVICE)
        _load(source)[(-(-n // BLOCK),)](out, *passed, n, key, BLOCK)
        self.source = source
        return out if results else None

    def _plain(self) -> ast.FunctionDef:
        tree = copy.deepcopy(self.ast)
        tree.decorator_list, tree.returns = [], None
        for a in tree.args.args:
            a.annotation = None
        return tree

    def _stored(self, names):
        return [f"self_{a}" for a in sorted(self.assigned_members) if f"self_{a}" in names]


class _Lower(ast.NodeTransformer):
    """Plain Python for many lanes at once; flat (a kernel: no objects there): a parameter's attr as a name of its own,
    self.x -> self_x, and math and random as Triton has them."""

    def __init__(self, where, abs, flat=None):
        self.names, self.flat, self.used, self.calls = {"where": where, "abs": abs}, flat, set(), 0

    def visit_IfExp(self, node):
        node = self.generic_visit(node)
        return ast.Call(_expr(self.names["where"]), [node.test, node.body, node.orelse], [])

    def visit_Name(self, node):
        if node.id == "abs":
            return _expr(self.names["abs"])
        if self.flat is not None and node.id in self.flat:
            self.used.add((node.id, ""))
        return node

    def visit_Attribute(self, node):
        if self.flat is None or not isinstance(node.value, ast.Name):
            return self.generic_visit(node)
        if node.value.id == "math":
            return _expr(repr(getattr(math, node.attr)) if node.attr in ("pi", "e") else f"tl.{node.attr}")
        if node.value.id in self.flat:
            self.used.add((node.value.id, node.attr))
            return ast.Name(f"{node.value.id}_{node.attr}", node.ctx)
        return node

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if self.flat is None or not ast.unparse(node.func).startswith("random."):
            return node
        key, self.calls = f"(key << 32 | {self.calls})", self.calls + 1
        match node.func.attr, [ast.unparse(a) for a in node.args]:
            case "random", []:
                return _expr(f"tl.rand({key}, lane)")
            case "gauss", [mean, std]:
                return _expr(f"(({mean}) + ({std}) * tl.randn({key}, lane))")
        raise ValueError(f"random.{node.func.attr} has no kernel form")


def _expr(text):
    return ast.parse(text, mode="eval").body


def _load(source):
    with tempfile.TemporaryDirectory() as folder:  # (Triton reads a kernel's source from its file, once)
        path = pathlib.Path(folder) / "toyhook_kernel.py"
        path.write_text(source)
        spec = importlib.util.spec_from_file_location("toyhook_kernel", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module.kernel


class _TorchMath:
    """math on tensors; on plain numbers math itself."""

    def __getattr__(self, name):
        plain = getattr(math, name)
        if not callable(plain):
            return plain
        return lambda *a: (getattr(torch, name) if any(isinstance(x, torch.Tensor) for x in a) else plain)(*a)


class Draws:
    """Python's random for many lanes at once: Triton's generator (Philox) in torch, the same bits."""

    def __init__(self, key, lanes):
        self.key, self.lanes, self.calls = key, lanes, 0

    def _bits(self, k=None):
        """Two 32-bit numbers a lane (k: a lane and a draw)."""
        low = 0xFFFFFFFF
        k0, k1 = self.calls, self.key
        self.calls += 1
        c0 = self.lanes & low
        c1 = self.lanes >> 32
        if k is not None:
            c0, c1 = torch.broadcast_tensors(c0.unsqueeze(-1), torch.arange(k, device=c0.device))
        c2 = c3 = torch.zeros_like(c0)
        for _ in range(10):
            a, b = 0xD2511F53 * c0, 0xCD9E8D57 * c2  # (64 bits, wrapped: both halves are right)
            c0, c1 = (b >> 32 & low) ^ c1 ^ k0, b & low
            c2, c3 = (a >> 32 & low) ^ c3 ^ k1, a & low
            k0, k1 = k0 + 0x9E3779B9 & low, k1 + 0xBB67AE85 & low
        return c0, c1

    @staticmethod
    def _uniform(x):
        x = x.int()
        return torch.where(x < 0, ~x, x).float() * 4.6566127342e-10

    def random(self):
        return self._uniform(self._bits()[0])

    def gauss(self, mean, std):
        u, v = map(self._uniform, self._bits())
        return mean + std * (torch.sqrt(-2 * torch.log(u.clamp(min=1e-7))) * torch.cos(2 * math.pi * v))

    def choice(self, population):
        return self._bits()[0] * len(population) >> 32

    def choices(self, population, k):
        """k draws a lane, with replacement."""
        return self._bits(k)[0] * len(population) >> 32

"""What naer2's transpiler lacks for hooks that return something (implicit typed tensors): a step before it."""

import ast

import triton
import triton.language as tl

from naer2.transpiler.transformers import StmtTransformer


class ReturnTransformer(StmtTransformer):
    """return x                 ->  result = x; return       (the library then lowers the return itself)
    return a, b              ->  the lane's own: pick 0 takes a, pick 1 b
    random.choice(p)         ->  a neuron of the population p
    random.choices(p, k=K)   ->  the same, K picks of a row each their own
    len(p)                   ->  p_len
    a if c else b            ->  tl.where(c, a, b)
    a % b, a // b            ->  Python's for negative numbers too (Triton rounds towards zero)

    width: how many numbers a row has, a lane each (pick: which). owner: the hook's self, for k=self.k."""

    def __init__(self, owner=None):
        self.owner, self.width, self._draws = owner, 1, 0

    def visit_Return(self, node):
        if node.value is None:
            return node
        node = self.generic_visit(node)
        value = node.value
        if isinstance(value, ast.Tuple):
            self.width = len(value.elts)
            *first, value = value.elts
            for i, x in reversed(list(enumerate(first))):
                value = _expr(f"tl.where(pick == {i}, {ast.unparse(x)}, {ast.unparse(value)})")
        return [ast.Assign([ast.Name("result", ast.Store())], value), ast.Return()]

    def visit_Call(self, node):
        name = ast.unparse(node.func)
        if name == "random.choices":
            (k,) = (x.value for x in node.keywords)
            self.width = eval(ast.unparse(k), {"self": self.owner})
        if name in ("random.choice", "random.choices"):
            self._draws += 1
            pick = "pick" if name == "random.choices" else "0"
            return _expr(f"_choice(seed, t, offs, {self._draws}, {pick}, {ast.unparse(node.args[0])}_len)")
        node = self.generic_visit(node)
        return _expr(f"{ast.unparse(node.args[0])}_len") if name == "len" else node

    def visit_IfExp(self, node):
        node = self.generic_visit(node)
        return _expr(f"tl.where({ast.unparse(node.test)}, {ast.unparse(node.body)}, {ast.unparse(node.orelse)})")

    def visit_BinOp(self, node):
        node = self.generic_visit(node)
        name = {ast.Mod: "_mod", ast.FloorDiv: "_floordiv"}.get(type(node.op))
        return _expr(f"{name}({ast.unparse(node.left)}, {ast.unparse(node.right)})") if name else node


def _expr(text):
    return ast.parse(text, mode="eval").body


@triton.jit
def _choice(seed, t, offs, site, pick, n):
    """A number below n: its own for every lane, pick and call."""
    key = (seed.to(tl.int64) << 32) | (t.to(tl.int32, bitcast=True).to(tl.int64) ^ site)
    draw = offs.to(tl.int64) | ((tl.zeros_like(offs) + pick + 1).to(tl.int64) << 40)
    return ((tl.randint(key, draw).to(tl.uint32).to(tl.int64) * n) >> 32).to(tl.int32)


@triton.jit
def _mod(a, b):
    return (a % b + b) % b


@triton.jit
def _floordiv(a, b):
    return (a - _mod(a, b)) // b

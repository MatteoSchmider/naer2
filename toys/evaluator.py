"""Evaluator: computes typed tensors. All there is about lanes, kernels and lowering."""

import ast
import copy
import functools
import importlib.util
import pathlib
import tempfile
from types import SimpleNamespace
from typing import Any

import torch

from lowering import ReturnTransformer
from naer2.transpiler.analyzers.used_members import UsedMemberFinder
from naer2.transpiler.context import TranspilerContext
from naer2.transpiler.hook_transpiler import HookTranspiler
from naer2.transpiler.transformers import AttrPrefixTransformer
from typed_tensor import (ALL, LINK, NODE, PAIR, SOURCE, TARGET, ExplicitTypedTensor, link, node, source, sources,
                          target, targets)

DEVICE = "cuda:0"
BLOCK = 1024


class Evaluator:
    """Between two populations (of A alone: a node's); links: the ones there are (an edge value's)."""

    def __init__(self, A, B=None, seed=0, links=None):
        self.A, self.B, self.seed, self.links = A, B, seed, links

    def __call__(self, tensor, dtype=torch.float32):
        """[rows, k]: a row for each its type says (a pair: a row a source, a column a target)."""
        if isinstance(tensor, ExplicitTypedTensor):
            return self._read(tensor)
        n, given = self._lanes(tensor)
        if len(tensor.type) == 1:  # (what a row is for: Any is that)
            given[Any] = given.get(*tensor.type)
        pairs = tensor.type == PAIR and not self.links
        source_code, width, args = kernel_source(tensor, {**given, sources: self.A, targets: self.B})
        out = torch.empty((n, width), dtype=torch.float32 if pairs else dtype, device=DEVICE)
        _load(source_code)[(-(-n * width // BLOCK),)](out, *args, n, self.seed, 0.0, BLOCK)
        return out.view(len(self.A), len(self.B)) if pairs else out

    def _read(self, tensor):
        data = tensor.data.to(DEVICE)
        rows = data.reshape(len(data), -1)
        if self.links and tensor.type == LINK:
            if rows.shape == self.links.shape:  # laid out as the pattern's tensor: the same place, the same link
                return rows.flatten()[self.links.place, None]
            if rows.shape != (self.links.n, 1):
                raise ValueError(f"{self.links.n} links, or as the pattern's tensor {tuple(self.links.shape)}, "
                                 f"not {tuple(data.shape)}")
        return rows

    def _lanes(self, tensor):
        """How many, and the neurons or links they are."""
        every = lambda n: torch.arange(n, device=DEVICE)
        A, B, links = self.A, self.B, self.links
        match tensor.type:
            case type if type == ALL:
                return 1, {}
            case type if type == NODE:
                return len(A), {node: A.at(every(len(A)))}
            case type if type == SOURCE:
                return len(A), {source: A.at(every(len(A)))}
            case type if type == TARGET:
                return len(B), {target: B.at(every(len(B)))}
            case _ if links:
                return links.n, {source: A.at(links.source), target: B.at(links.target),
                                 link: SimpleNamespace(index=every(links.n))}
            case type if type == PAIR:
                pair = every(len(A) * len(B))
                return len(pair), {source: A.at(pair // len(B)), target: B.at(pair % len(B))}
            case type if type == LINK:  # (a pattern that gives both ends says how many there are)
                n = tensor.owner.links(A, B)
                return n, {link: SimpleNamespace(index=every(n))}
        raise TypeError(f"{tensor.name}: no rows for {set(tensor.type)} here")


# ------------------------------------------------------------ an implicit tensor as a kernel


def kernel_source(tensor, given):
    """(source, numbers a row, arguments). given: for every type the function asks for an object whose attrs are
    tensors, a value a lane, or a population."""
    tensor.verify(set(given))
    used = lambda name: sorted(UsedMemberFinder(tensor.ast, name).run())
    before = ReturnTransformer(tensor.owner)
    hook = copy.copy(tensor)
    hook.ast = before.visit(copy.deepcopy(tensor.ast))
    loads, args = [], {}
    for kind, name in tensor.parameter_type_to_name.items():
        if kind in (sources, targets):
            args[f"{name}_len"] = len(given[kind])
            continue
        hook.ast = AttrPrefixTransformer(name).visit(hook.ast)  # (first: a parameter may be called t, or offs)
        for k in used(name):
            args[f"p_{name}_{k}"] = getattr(given[kind], k)
            loads.append(f"{name}_{k} = tl.load(p_{name}_{k} + offs, mask=mask, other=0)")
    constants = TranspilerContext({k: getattr(tensor.owner, k) for k in used("self")}, {})
    body = HookTranspiler(hook, constants, local_prefix="u_").emit()
    code = KERNEL.format(params="".join(f"{a}, " for a in args), width=before.width,
                         body="\n    ".join(loads + [ast.unparse(s) for s in body]))
    return code, before.width, args.values()


KERNEL = """\
import triton
import triton.language as tl
from lowering import _choice, _floordiv, _mod


@triton.jit
def kernel(out, {params}n, seed: "i64", t, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = lane < n * {width}
    offs, pick = lane // {width}, lane % {width}
    {body}
    tl.store(out + lane, u_result, mask=mask)
"""


@functools.cache
def _load(source_code):
    with tempfile.TemporaryDirectory() as folder:  # (Triton reads a kernel's source from its file, once)
        path = pathlib.Path(folder) / "tensor_kernel.py"
        path.write_text(source_code)
        spec = importlib.util.spec_from_file_location("tensor_kernel", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module.kernel

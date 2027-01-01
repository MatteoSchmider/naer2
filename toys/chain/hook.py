"""naer2's Hook (naer2/types/hook.py), over typed tensors: it knows which it uses (signature) and computes with them
(transpile). self.update() in a hook is update's own statements, a parameter without annotation is typing.Any."""

import ast
import copy
import functools
import inspect
import numbers
import types
from inspect import Parameter, signature
from textwrap import dedent
from typing import Any, Callable, Set, Type

import torch

from naer2.receives import edge, time
from naer2.transpiler.context import TranspilerContext
from naer2.transpiler.hook_transpiler import HookTranspiler, local_names
from naer2.transpiler.transformers import IfTransformer
from typed_tensor import (ALL, ANY, LINK, ExplicitTypedTensor, NumberTypedTensor, Scope, TypedTensor, sources,
                          targets)


class Plain(ast.NodeTransformer):
    """A hook as plain statements: self.update() is update's own, its variables with its name in front, and return x is
    an assignment to return."""

    def __init__(self, owner):
        self.owner = owner

    def visit_Expr(self, node):
        match node.value:
            case ast.Call(func=ast.Attribute(value=ast.Name(id="self"), attr=name), args=args):
                hook = Hook(getattr(self.owner, name), owner=self.owner)
                given = {p.arg: ast.unparse(x) for p, x in zip(hook.ast.args.args[1:], args, strict=True)}
                names = Rename({x: f"{name}_{x}" for x in local_names(hook)} | given)
                # a return in it ends it, not the hook that calls it
                return [names.visit(s) for s in IfTransformer()._absorb_returns(hook.ast.body)]
        return node

    def visit_Return(self, node):
        return [ast.Assign([ast.Name("return", ast.Store())], node.value), ast.Return()] if node.value else node


class TensorFinder(ast.NodeVisitor):
    """What a hook uses of its parameters, as empty typed tensors by name: self.V, edge.weight, t, return. An attribute
    it assigns is explicit, a name of its own only a name. types: {parameter: the type of what it gives}."""

    def __init__(self, types):
        self.types, self.found = types, {}

    def visit_Attribute(self, node):
        x, type = ast.unparse(node), self.types.get(ast.unparse(node.value))
        if type is None:
            self.generic_visit(node)
        elif isinstance(node.ctx, ast.Store):
            self.found[x] = ExplicitTypedTensor(None, type, assigned=True)
        else:
            self.found.setdefault(x, TypedTensor(type))

    def visit_Name(self, node):
        if node.id in self.types:
            self.found.setdefault(node.id, TypedTensor(self.types[node.id], isinstance(node.ctx, ast.Store)))


class Rename(ast.NodeTransformer):
    """names: {self.V, edge.weight, t, a variable, ...: what stands for it}."""

    def __init__(self, names):
        self.names = names

    def _renamed(self, node):
        if ast.unparse(node) not in self.names:
            return self.generic_visit(node)
        new = ast.parse(self.names[ast.unparse(node)], mode="eval").body
        new.ctx = node.ctx
        return new

    visit_Attribute = visit_Name = _renamed


class Hook:
    def __init__(self, function: Callable, own=ANY, owner=None, allowed_types: Set[Type] | None = None):
        """own: what self is, a node or a link -- the type of its attributes. owner: self or its class, for the hooks
        this one calls. allowed_types: of its parameters; None: any."""
        self.function, self.own, self.owner = function, own, owner
        parsed = ast.parse(dedent(inspect.getsource(function))).body
        if len(parsed) != 1 or not isinstance(parsed[0], ast.FunctionDef):
            raise ValueError(f"Can't parse {function}: it has to be one def")
        self.ast: ast.FunctionDef = Plain(owner).visit(parsed[0])
        self.parameter_type_to_name: dict[Type, str] = self._verified(allowed_types)

    def _verified(self, allowed_types) -> dict[Type, str]:
        """{type: its parameter}. Where Any is allowed, a required parameter without an annotation is one."""
        label = self.function.__qualname__
        sig = signature(self.function)
        params = list(sig.parameters.values())

        # Ensure 'self' is the first parameter if it is a parameter
        self_adjust = 0
        for index, param in enumerate(params):
            if param.name == "self":
                if index != 0:
                    raise TypeError(
                        f"{label} must have 'self' as the first parameter."
                    )
                else:
                    self_adjust = 1

        if allowed_types is None or Any in allowed_types:
            params[self_adjust:] = [
                p.replace(annotation=Any) if p.annotation == p.default == Parameter.empty else p
                for p in params[self_adjust:]
            ]

        # Map annotated parameter types to their names (excludes unannotated params)
        type_to_name = {
            param.annotation: param.name
            for param in params[self_adjust:]
            if param.annotation != Parameter.empty
        }

        # All annotations must be from the allowed set
        if allowed_types is not None and set(type_to_name.keys()) - allowed_types:
            raise TypeError(
                f"{label} arguments can only use types inside the allowed set."
            )

        # Required parameters (no default) must be annotated.
        # Optional parameters (with a default) may be unannotated — the framework
        # will not dispatch to them by type, but they can still receive values
        # positionally (e.g. the optional target_region in pattern callbacks).
        for param in params[self_adjust:]:
            if param.annotation == Parameter.empty and param.default == Parameter.empty:
                raise TypeError(
                    f"Required parameter '{param.name}' of '{label}' must be "
                    f"annotated with an allowed type."
                )

        # Annotated parameters must use unique types (the framework dispatches by type)
        annotated = [p for p in params[self_adjust:] if p.annotation != Parameter.empty]
        if len(type_to_name) != len(annotated):
            raise TypeError(
                f"Annotated parameters of '{label}' must each use a unique type "
                f"(found duplicate annotations)."
            )

        return type_to_name

    @functools.cached_property
    def signature(self) -> dict[str, TypedTensor]:
        """Every tensor it uses, empty: what it asks for, whatever is given."""
        of = {edge: LINK, time: ALL, sources: ALL, targets: ALL, Any: self.own}
        types = {name: of.get(t, frozenset({t})) for t, name in self.parameter_type_to_name.items()}
        finder = TensorFinder({"self": self.own, "return": self.own, **types})
        for statement in self.ast.body:
            finder.visit(statement)
        return finder.found

    def transpile(self, scope) -> list[str]:
        """Its computation, in the scope's names."""
        names = {x: scope.tensors[x].name(scope, x) for x in self.signature}
        kept = {name: None for x, name in names.items() if x != "return"}  # (on the lanes a branch doesn't assign)
        own = {x: scope.path(f"{self.function.__name__}_{x}") for x in local_names(self)}
        renamed = copy.copy(self)
        renamed.ast = Rename(own | names).visit(copy.deepcopy(self.ast))
        return [ast.unparse(s) for s in HookTranspiler(renamed, TranspilerContext({}, kept)).emit()]


class ImplicitTypedTensor(Hook, TypedTensor):
    """A hook that returns: the function that gives any row of a tensor."""

    def __init__(self, function, owner=None, any=ANY):
        """owner: the object whose method it is, the function's self. any: its type where it asks for none."""
        super().__init__(function, owner=owner)
        self.assigned = False
        self.type = self.own = frozenset(self.parameter_type_to_name) - {sources, targets, Any} or any

    def name(self, scope, x):
        return f"{scope.path(x)}_return"

    def load(self, scope, x):
        own = {f"self.{y}": as_typed_tensor(value, self.type) for y, value in vars(self.owner).items()}
        return Scope(self, own, scope.rows, scope.path(x)).lines()


@functools.singledispatch
def as_typed_tensor(x, type) -> TypedTensor:
    """x as one, as torch.as_tensor does. type: what a plain tensor, or Any, has a row for here. (An object: its
    __call__.)"""
    return ImplicitTypedTensor(x.__class__.__call__, x, type)


as_typed_tensor.register(TypedTensor, lambda x, type: x)
as_typed_tensor.register(types.FunctionType, lambda x, type: ImplicitTypedTensor(x, None, type))
as_typed_tensor.register(torch.Tensor, lambda x, type: ExplicitTypedTensor(x, type))
as_typed_tensor.register(numbers.Real, lambda x, type: NumberTypedTensor(float(x)))

"""naer2's Hook (naer2/types/hook.py), with additions: verify knows typing.Any, self.update() in a hook is
update's own statements, signature, transpile."""

import ast
import copy
import functools
import inspect
import numbers
import types
from inspect import Parameter, signature
from textwrap import dedent
from typing import Any, Callable, Self, Set, Type

import torch

from naer2.receives import edge, time
from naer2.transpiler.context import TranspilerContext
from naer2.transpiler.hook_transpiler import HookTranspiler, local_names
from naer2.transpiler.transformers import IfTransformer
from typed_tensor import ALL, ANY, LINK, ExplicitTypedTensor, Scope, TypedTensor, sources, targets


class TensorFinder(ast.NodeVisitor):
    """Everything a function uses of its parameters, as empty typed tensors by name: self.V, edge.weight, t -- and
    return, a tensor it assigns, where it returns a value. types: {parameter: the type of what it gives}."""

    def __init__(self, types, own):
        self.types, self.own, self.found = types, own, {}

    def _use(self, name, type, assigned):
        if assigned:
            self.found[name] = ExplicitTypedTensor(None, type, assigned=True)
        else:
            self.found.setdefault(name, TypedTensor(type))

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id in self.types:
            self._use(ast.unparse(node), self.types[node.value.id], isinstance(node.ctx, ast.Store))
        else:
            self.generic_visit(node)

    def visit_Name(self, node):
        if node.id in self.types:
            self._use(node.id, self.types[node.id], isinstance(node.ctx, ast.Store))

    def visit_Return(self, node):
        if node.value:
            self.found["return"] = TypedTensor(self.own, assigned=True)
        self.generic_visit(node)


class Rename(ast.NodeTransformer):
    """A hook's tensors and own names as they are in the kernel. names: {self.V, edge.weight, t, ...: expression};
    return: the name of what it returns."""

    def __init__(self, names):
        self.names = names

    def _renamed(self, node):
        if ast.unparse(node) not in self.names:
            return self.generic_visit(node)
        new = ast.parse(self.names[ast.unparse(node)], mode="eval").body
        new.ctx = node.ctx
        return new

    visit_Attribute = visit_Name = _renamed

    def visit_Return(self, node):
        if node.value is None:
            return node
        value = self.visit(node.value)
        return ast.parse(f"{self.names['return']} = {ast.unparse(value)}").body + [ast.Return()]


class Inline(ast.NodeTransformer):
    """self.update() -> update's own statements, its variables with its name in front."""

    def __init__(self, owner):
        self.owner = owner

    def visit_Expr(self, node):
        match node.value:
            case ast.Call(func=ast.Attribute(value=ast.Name(id="self"), attr=name), args=args):
                hook = Hook(name, getattr(self.owner, name), owner=self.owner).verify()
                given = {p.arg: ast.unparse(x) for p, x in zip(hook.ast.args.args[1:], args, strict=True)}
                names = Rename({x: f"{name}_{x}" for x in local_names(hook)} | given)
                # a return in it ends it, not the hook that calls it
                return [names.visit(s) for s in IfTransformer()._absorb_returns(hook.ast.body)]
        return node


class Hook:
    def __init__(self, name: str, function: Callable, own=ANY, owner=None):
        """own: what self is, a node or a link -- the type of its attributes. owner: self or its class, for the hooks
        this one calls."""
        self.own, self.owner = own, owner
        if not isinstance(name, str):
            raise ValueError("Hook name must be a string")
        self.label: str = name
        if not isinstance(function, Callable):
            raise ValueError("Hook function must be a Callable")
        self.function: Callable = function
        parsed_ast = ast.parse(dedent(inspect.getsource(function)))
        if not isinstance(parsed_ast, ast.Module):
            raise ValueError("Can't parse " + function + ", its source is invalid")
        if len(parsed_ast.body) != 1:
            raise ValueError("Can't parse " + function + ", its source is invalid")
        if not isinstance(parsed_ast.body[0], ast.FunctionDef):
            raise ValueError("Can't parse " + function + ", its source is invalid")
        self.ast: ast.FunctionDef = Inline(owner).visit(parsed_ast.body[0])

    def verify(self, allowed_types: Set[Type] | None = None) -> Self:
        """allowed_types: None for no restriction. Where Any is allowed, a required parameter without an annotation is
        one."""
        sig = signature(self.function)
        params = list(sig.parameters.values())

        # Ensure 'self' is the first parameter if it is a parameter
        self_adjust = 0
        for index, param in enumerate(params):
            if param.name == "self":
                if index != 0:
                    raise TypeError(
                        f"{self.label} must have 'self' as the first parameter."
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
                f"{self.label} arguments can only use types inside the allowed set."
            )

        # Required parameters (no default) must be annotated.
        # Optional parameters (with a default) may be unannotated — the framework
        # will not dispatch to them by type, but they can still receive values
        # positionally (e.g. the optional target_region in pattern callbacks).
        for param in params[self_adjust:]:
            if param.annotation == Parameter.empty and param.default == Parameter.empty:
                raise TypeError(
                    f"Required parameter '{param.name}' of '{self.label}' must be "
                    f"annotated with an allowed type."
                )

        # Annotated parameters must use unique types (the framework dispatches by type)
        annotated = [p for p in params[self_adjust:] if p.annotation != Parameter.empty]
        if len(type_to_name) != len(annotated):
            raise TypeError(
                f"Annotated parameters of '{self.label}' must each use a unique type "
                f"(found duplicate annotations)."
            )

        # We now have a valid hook with the function and a map to get the parameter names
        self.parameter_type_to_name: dict[Type, str] = type_to_name
        return self

    @property
    def signature(self) -> dict[str, TypedTensor]:
        """Every tensor it uses, empty: what it asks for, whatever is given."""
        of = {edge: LINK, time: ALL, sources: ALL, targets: ALL, Any: self.own}
        types = {name: of.get(t, frozenset({t})) for t, name in self.parameter_type_to_name.items()}
        finder = TensorFinder({"self": self.own, **types}, self.own)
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
        super().__init__(function.__qualname__, function, owner=owner)
        self.verify()  # (whoever uses it knows which types it has)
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
as_typed_tensor.register(numbers.Real, lambda x, type: ExplicitTypedTensor(torch.tensor([float(x)]), ALL))

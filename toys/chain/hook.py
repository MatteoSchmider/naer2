"""naer2's Hook (naer2/types/hook.py), with two additions: verify knows typing.Any, and signature."""

import ast
import functools
import inspect
import numbers
import types
from inspect import Parameter, signature
from textwrap import dedent
from typing import Any, Callable, Self, Set, Type

import torch

from naer2.receives import edge, time
from typed_tensor import ALL, ANY, LINK, ExplicitTypedTensor, TypedTensor, sources, targets


class TensorFinder(ast.NodeVisitor):
    """Everything a function uses of its parameters, as empty typed tensors by name: self.V, edge.weight, t -- and
    return, a tensor it assigns, where it returns a value. types: {parameter: the type of what it gives}."""

    def __init__(self, types, own):
        self.types, self.own, self.found = types, own, {}

    def _use(self, name, type, assigned):
        self.found.setdefault(name, TypedTensor(type)).assigned |= assigned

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
            self._use("return", self.own, True)
        self.generic_visit(node)


class Hook:
    def __init__(self, name: str, function: Callable, own=ANY):
        """own: what self is, a node or a link -- the type of its attributes."""
        self.own = own
        if not isinstance(name, str):
            raise ValueError("Hook name must be a string")
        self.name: str = name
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
        self.ast: ast.FunctionDef = parsed_ast.body[0]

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
                        f"{self.name} must have 'self' as the first parameter."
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
                f"{self.name} arguments can only use types inside the allowed set."
            )

        # Required parameters (no default) must be annotated.
        # Optional parameters (with a default) may be unannotated — the framework
        # will not dispatch to them by type, but they can still receive values
        # positionally (e.g. the optional target_region in pattern callbacks).
        for param in params[self_adjust:]:
            if param.annotation == Parameter.empty and param.default == Parameter.empty:
                raise TypeError(
                    f"Required parameter '{param.name}' of '{self.name}' must be "
                    f"annotated with an allowed type."
                )

        # Annotated parameters must use unique types (the framework dispatches by type)
        annotated = [p for p in params[self_adjust:] if p.annotation != Parameter.empty]
        if len(type_to_name) != len(annotated):
            raise TypeError(
                f"Annotated parameters of '{self.name}' must each use a unique type "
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


class ImplicitTypedTensor(Hook, TypedTensor):
    """A hook that returns: the function that gives any row of a tensor."""

    def __init__(self, function, owner=None, any=ANY):
        """owner: the object whose method it is, the function's self. any: its type where it asks for none."""
        super().__init__(function.__qualname__, function)
        self.verify()  # (whoever uses it knows which types it has)
        self.owner, self.assigned = owner, False
        self.type = self.own = frozenset(self.parameter_type_to_name) - {sources, targets, Any} or any


@functools.singledispatch
def as_typed_tensor(x, type) -> TypedTensor:
    """x as one, as torch.as_tensor does. type: what a plain tensor, or Any, has a row for here. (An object: its
    __call__.)"""
    return ImplicitTypedTensor(x.__class__.__call__, x, type)


as_typed_tensor.register(TypedTensor, lambda x, type: x)
as_typed_tensor.register(types.FunctionType, lambda x, type: ImplicitTypedTensor(x, None, type))
as_typed_tensor.register(torch.Tensor, lambda x, type: ExplicitTypedTensor(x, type))
as_typed_tensor.register(numbers.Real, lambda x, type: ExplicitTypedTensor(torch.tensor([float(x)]), ALL))

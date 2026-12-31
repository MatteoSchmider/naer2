"""naer2's Hook (naer2/types/hook.py and the finder it uses), and one addition: verify knows typing.Any."""

import ast
import inspect
from inspect import Parameter, signature
from textwrap import dedent
from typing import Any, Callable, Self, Set, Type


class AssignedMemberFinder(ast.NodeVisitor):
    def __init__(self, node: ast.FunctionDef):
        if not isinstance(node, ast.FunctionDef):
            raise ValueError("ast node needs to be of type ast.FunctionDef")
        self.assigned_members = set()
        self.node = node

    def run(self):
        self.visit(self.node)
        return self.assigned_members

    def visit_Assign(self, node):
        for target in node.targets:
            if isinstance(target, ast.Attribute):
                if isinstance(target.value, ast.Name):
                    if target.value.id == "self":
                        self.assigned_members.add(target.attr)

    def visit_AnnAssign(self, node):
        if isinstance(node.target, ast.Attribute):
            if isinstance(node.target.value, ast.Name):
                if node.target.value.id == "self":
                    self.assigned_members.add(node.target.attr)

    def visit_AugAssign(self, node):
        if isinstance(node.target, ast.Attribute):
            if isinstance(node.target.value, ast.Name):
                if node.target.value.id == "self":
                    self.assigned_members.add(node.target.attr)


class Hook:
    def __init__(self, name: str, function: Callable):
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
        self.assigned_members: Set[str] = AssignedMemberFinder(self.ast).run()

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

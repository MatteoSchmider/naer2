"""One hook, written for scalars, over typed tensors: they and the hook say everything its kernel needs."""

import ast
import copy
import math
import random

import torch

from hook import Hook, as_typed_tensor
from naer2.transpiler.context import TranspilerContext
from naer2.transpiler.hook_transpiler import HookTranspiler
from typed_tensor import ALL, NODE, ExplicitTypedTensor


class neuron:
    def update(self):
        self.V = self.V * math.exp(-0.1 / self.tau)


class uniform:
    def __init__(self, low, high):
        self.low, self.high = low, high

    def __call__(self):
        return self.low + (self.high - self.low) * random.random()


class Returned(ast.NodeTransformer):
    def visit_Return(self, node):
        return ast.parse(f"result = {ast.unparse(node.value)}").body


def transpile(hook, tensors, prefix=""):
    """Its lines: every tensor it uses read, its body, every tensor it assigns stored."""
    used = {name.removeprefix("self."): x for name, x in hook.signature.items() if name.startswith("self.")}
    assigned = [x for x in used if used[x].assigned]
    one = {x: tensors[x].data.item() for x in used if tensors[x].type == ALL and x not in assigned}
    hook = copy.copy(hook)
    hook.ast = Returned().visit(copy.deepcopy(hook.ast))
    body = HookTranspiler(hook, TranspilerContext(one, dict.fromkeys(used)), prefix, local_prefix=prefix).emit()
    return [*(line for x in used if x not in one for line in read(tensors[x], prefix + x, x in assigned)),
            *map(ast.unparse, body),
            *(f"tl.store(p_{prefix}{x} + offs, {prefix}{x}, mask=mask)" for x in assigned)]


def read(tensor, name, assigned=False):
    """A tensor's lines: loaded, or where it is a function, that transpiled -- a hook over its own tensors."""
    if assigned or isinstance(tensor, ExplicitTypedTensor):
        return [f"{name} = tl.load(p_{name} + offs, mask=mask)"]
    own = {x: as_typed_tensor(value, NODE) for x, value in vars(tensor.owner).items()}
    return [*transpile(tensor, own, f"{name}_"), f"{name} = {name}_result"]


if __name__ == "__main__":
    update = Hook("update", neuron.update, NODE).verify()
    given = {"a number": 20.0, "a tensor": torch.linspace(10, 30, 100), "a function": uniform(10.0, 30.0)}
    for tau in given:
        kernels = {"\n    ".join(transpile(update, {"tau": as_typed_tensor(given[tau], NODE),
                                                    "V": as_typed_tensor(given[V], NODE)})) for V in given}
        print(f"tau {tau}, V any of them: {len(kernels)} kernel\n    {kernels.pop()}\n")

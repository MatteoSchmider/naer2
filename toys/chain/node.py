"""One hook, written for scalars, over typed tensors: they and the hook say everything its kernel needs."""

import math
import random

import torch

from hook import Hook, as_typed_tensor
from typed_tensor import NODE


class neuron:
    def update(self):
        self.V = self.V * math.exp(-0.1 / self.tau)


class uniform:
    def __init__(self, low, high):
        self.low, self.high = low, high

    def __call__(self):
        return self.low + (self.high - self.low) * random.random()


if __name__ == "__main__":
    update = Hook("update", neuron.update, NODE).verify()
    given = {"a number": 20.0, "a tensor": torch.linspace(10, 30, 100), "a function": uniform(10.0, 30.0)}
    for tau in given:
        kernels = {"\n    ".join(update.transpile({"self.tau": as_typed_tensor(given[tau], NODE),
                                                   "self.V": as_typed_tensor(given[V], NODE)})) for V in given}
        print(f"tau {tau}, V any of them: {len(kernels)} kernel\n    {kernels.pop()}\n")

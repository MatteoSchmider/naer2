"""A hook, written for scalars, over typed tensors: they say everything its kernel needs."""

import math
import random

import torch

from hook import Hook, as_typed_tensor
from typed_tensor import NODE, Scope


class neuron:
    def update(self):
        self.V = self.V * math.exp(-0.1 / self.tau)

    def send(self):
        if self.V > self.threshold:
            self.V = self.reset

    def update_send(self):
        self.update()
        self.send()


class uniform:
    def __init__(self, low, high):
        self.low, self.high = low, high

    def __call__(self):
        return self.low + (self.high - self.low) * random.random()


if __name__ == "__main__":
    hook = Hook("update_send", neuron.update_send, NODE, neuron).verify()
    given = {"V": 0.0, "tau": uniform(10.0, 30.0), "threshold": torch.full((100,), 20.0), "reset": 0.0}
    tensors = {f"self.{x}": as_typed_tensor(value, NODE) for x, value in given.items()}
    print("\n".join(Scope(hook, tensors, {NODE: "offs"}).lines()))

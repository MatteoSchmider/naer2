"""Draws, ready-made: a number each, for whatever they are given to (torch.normal without a size)."""

import math
import random


class normal:
    def __init__(self, mean, std, min=-math.inf, max=math.inf):
        """What falls outside min and max is set to them, as torch's clamp does."""
        self.mean, self.std, self.min, self.max = mean, std, min, max

    def __call__(self):
        x = random.gauss(self.mean, self.std)
        x = self.min if x < self.min else x
        return self.max if x > self.max else x


class uniform:
    def __init__(self, low, high):
        self.low, self.high = low, high

    def __call__(self):
        return self.low + (self.high - self.low) * random.random()

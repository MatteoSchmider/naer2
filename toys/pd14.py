"""PD14 as typed tensors: its size, its numbers, no draw made.  PYTHONPATH=. python toys/pd14.py"""

import math
import random

import network as n2
from draws import normal
from network import names
from test.networks.PD14 import net
from test.networks.PD14.neuron import PD14_neuron
from test.networks.PD14.poisson import PD14_poisson
from typed_tensor import ImplicitTypedTensor, link, sources, targets


@n2.node
class neuron(PD14_neuron):
    pass


@n2.node
class poisson(PD14_poisson):
    pass


class fixed_total:
    """Every link draws both its ends."""

    def __init__(self, probability):
        self.probability = probability

    def links(self, a: sources, b: targets):
        return round(math.log(1 - self.probability) / math.log1p(-1 / (len(a) * len(b))))

    def __call__(self, i: link, a: sources, b: targets):
        return random.choice(a), random.choice(b)


def build(desc=net.description):
    P, T, C = desc["populations"], desc["T"], desc["connections"]
    populations = {}
    for name, K, size, mean, std in zip(P["name"], P["K_cortical"], P["size"], P["V_mean"], P["V_std"]):
        populations[name] = neuron(K_cortical=K) * size
        populations[name].potential = normal(mean, std)
    populations["T"] = poisson(T["rate"], T["start"], T["stop"]) * T["size"]
    populations["T"].timestep = 0.1

    for a, w, d, row in zip(C["populations"], C["weight_mean"], C["delay_mean"], C["probabilities"]):
        for b, p in zip(P["name"], row):
            if p > 0:
                c = populations[a] >> fixed_total(p) >> populations[b]
                m = 2 * w if (a, b) == ("E_4", "E_23") else w
                low, high = (0.0, math.inf) if m > 0 else (-math.inf, 0.0)  # (it keeps its sign)
                c.weight = normal(m, 0.1 * abs(m), low, high)
                c.delay = normal(d, 0.5 * d, min=0.1)
    return populations["T"].network


def show(*owners):
    for owner in owners:
        print(owner)
        for u in owner.uses():
            kind = "implicit" if isinstance(u.tensor, ImplicitTypedTensor) else "explicit"
            then = "stays" if u.stays else f"stored, a row a {names(u.each)}"
            print(f"    {u.name:10} {kind}, {names(u.tensor.type):7} {then}{' (assigned)' if u.assigned else ''}")


if __name__ == "__main__":
    network = build()
    print(len(network.populations), "populations,", len(network.connections), "connections")
    first, last = network.connections[0], network.connections[-1]
    show(first.A, last.A, first)

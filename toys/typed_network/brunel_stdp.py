"""Brunel's network (test/networks/Brunel) with STDP from E to E: every tensor in it, whether the build converts it,
where and why.  PYTHONPATH=. python toys/typed_network/brunel_stdp.py"""

import math
import random

import network as n2
from draws import normal, uniform
from naer2.receives import time
from test.networks.Brunel.net import description
from test.networks.Brunel.neuron import Brunel_neuron
from test.networks.Brunel.poisson import Brunel_poisson
from typed_tensor import sources, target


@n2.node
class inhibitory(Brunel_neuron):
    pass


@n2.node
class excitatory(Brunel_neuron):
    """It keeps what stdp reads of its target: last, trace."""

    def __init__(self, tau_minus=20.0, **neuron):
        super().__init__(**neuron)
        self.tau_minus, self.last, self.trace = tau_minus, 0.0, 0.0

    def send(self, time: time):
        if self.V >= self.theta:
            self.V = self.V_r
            self.t_ref_end = time + self.t_ref
            self.last_time = time + self.t_ref
            self.trace = self.trace * math.exp((self.last - time) / self.tau_minus) + 1
            self.last = time


@n2.node
class poisson(Brunel_poisson):
    pass


class indegree:
    def __init__(self, k):
        self.k = k

    def __call__(self, t: target, n: sources):
        return random.choices(n, k=self.k)


def build(N=10000, desc=description):
    J, g, D, nrn = desc["J"], desc["g"], desc["D"], desc["neuron"]
    N_E = round(desc["f_E"] * N)
    C_E = round(desc["epsilon"] * N_E)
    C_I = round(desc["gamma"] * C_E)
    E, I = excitatory(**nrn) * N_E, inhibitory(**nrn) * (N - N_E)
    P = poisson(desc["eta"] * nrn["theta"] / (J * C_E * nrn["tau"])) * N_E
    E.V = I.V = uniform(0.0, nrn["theta"])

    E >> n2.stdp(normal(J, 0.1 * J, min=0.0), w_max=2 * J) @ indegree(C_E) >> E | D
    for A, B, k, weight in ((E, I, C_E, J), (I, E, C_I, -g * J), (I, I, C_I, -g * J), (P, E, C_E, J), (P, I, C_E, J)):
        c = A >> indegree(k) >> B | D
        c.weight = weight
    return E.network, {"E": E, "I": I, "P": P}


if __name__ == "__main__":
    network, populations = build()
    n2.show(*populations.values(), *network.connections)

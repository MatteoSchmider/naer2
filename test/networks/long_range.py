"""
A long-range event-driven network: a sparse clocked Poisson source P (0.1 ms: the network's only clock, so its
resolution) drives two event-driven LIF populations (Brunel's neuron: exact, its spikes at precise times), P -> A -> B, with long delays (20-50 ms by default):
P -> A every link its own delay in [d_lo, d_hi] (a slotted ring of ~(d_hi + a window) / 0.1 slots), A -> B two
connections of one delay each, d_lo and d_hi (queues: an event-driven LIF emits at precise times, inside
delivery -- the slotted ring takes uniform sources only, TODO.md). What long delays cost a ring: its slots,
its arena (every slot the blocks it keeps; a queue: everything in flight for d_hi), the planning's possible run
times.
"""

import torch

from test.networks.PD14.connection import PD14_connection
from test.networks.PD14.poisson import PD14_poisson
from test.networks.Brunel.neuron import Brunel_neuron


def build(n_src: int = 2000, n: int = 4000, rate: float = 0.02, p: float = 0.05, d_lo: float = 20.0,
          d_hi: float = 50.0, weight: float = 4.0, group_size: int = 256, seed: int = 0):
    """(network, {"P", "A", "B"}): P n_src Poisson neurons at `rate` spikes a ms, A and B n each (Brunel's
    neuron: threshold 20 mV, reset 10, 20 ms membrane, 2 ms refractory; started in [0, 20)), connection
    probability p, weights `weight` mV; P -> A delays uniform in [d_lo, d_hi], A -> B d_lo and d_hi."""
    torch.manual_seed(seed)
    P = PD14_poisson(rate=rate, t_start=0.0, t_stop=1e9) * n_src
    P.timestep = 0.1
    A, B = Brunel_neuron() * n, Brunel_neuron() * n
    A.V, B.V = torch.rand(n) * 20.0, torch.rand(n) * 20.0
    for pop in (P, A, B):
        pop.group_size = group_size
    conn = P >> PD14_connection(p) >> A
    conn.weight = torch.full(conn.shape, weight)
    conn.delay = d_lo + (d_hi - d_lo) * torch.rand(conn.shape)
    for d in (d_lo, d_hi):  # (A -> B: half its probability each, one delay each)
        conn = A >> PD14_connection(p / 2) >> B
        conn.weight = torch.full(conn.shape, weight)
        conn.delay = d
    for pop in (A, B):
        pop.count_received = True
    return P.network, {"P": P, "A": A, "B": B}

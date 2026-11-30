import naer2 as n2

from .neuron import PD14_neuron


@n2.node
class PD14_counted(PD14_neuron):
    """PD14_neuron counting the links it receives (n_received): what the tests compare across ways of running a
    network (fused or not, planned, captured, periodic windows) -- the links received exactly, next to the node
    state up to float rounding."""

    def __init__(self, K_cortical: int, **kwargs):
        super().__init__(K_cortical, **kwargs)
        self.n_received: float = 0.0

    def receive(self, time: n2.time, edge: n2.receives.edge, source: n2.receives.source):
        self.current += edge.weight
        self.n_received += 1.0

import naer2 as n2

from .neuron import PD14_neuron


@n2.node
class PD14_split(PD14_neuron):
    """PD14_neuron reading its input in two per-link attrs, weight_a + weight_b -- each half of PD14's weight
    (build(split=True)), so their sum is its weight exactly (halving and adding back are exact in fp32): what a
    receive reading several per-link attrs (D-7) changes against PD14 -- nothing, bit for bit -- and costs."""

    def receive(self, time: n2.time, edge: n2.receives.edge, source: n2.receives.source):
        self.current += edge.weight_a + edge.weight_b


@n2.node
class PD14_split10(PD14_neuron):
    """PD14_neuron reading its input in ten per-link attrs (build(split=10)): w0 = w / 2, w1 = w / 4, ..., w8 =
    w / 512, w9 = w / 512 -- each exact (a power of two), added smallest first, so every partial sum doubles (w9 +
    w8 = w / 256, + w7 = w / 128, ...) and is exact too: its weight again, bit for bit."""

    def receive(self, time: n2.time, edge: n2.receives.edge, source: n2.receives.source):
        self.current += (edge.w9 + edge.w8 + edge.w7 + edge.w6 + edge.w5 + edge.w4 + edge.w3 + edge.w2 + edge.w1
                         + edge.w0)


@n2.node
class PD14_split3(PD14_neuron):
    """PD14_neuron reading its input in 3 per-link attrs (build(split=3)): w0 = w / 2, ..., w1 = w / 2**2,
    w2 = w / 2**2 -- exact, added smallest first (as PD14_split10)."""

    def receive(self, time: n2.time, edge: n2.receives.edge, source: n2.receives.source):
        self.current += edge.w2 + edge.w1 + edge.w0


@n2.node
class PD14_split4(PD14_neuron):
    """PD14_neuron reading its input in 4 per-link attrs (build(split=4)): w0 = w / 2, ..., w2 = w / 2**3,
    w3 = w / 2**3 -- exact, added smallest first (as PD14_split10)."""

    def receive(self, time: n2.time, edge: n2.receives.edge, source: n2.receives.source):
        self.current += edge.w3 + edge.w2 + edge.w1 + edge.w0


@n2.node
class PD14_split5(PD14_neuron):
    """PD14_neuron reading its input in 5 per-link attrs (build(split=5)): w0 = w / 2, ..., w3 = w / 2**4,
    w4 = w / 2**4 -- exact, added smallest first (as PD14_split10)."""

    def receive(self, time: n2.time, edge: n2.receives.edge, source: n2.receives.source):
        self.current += edge.w4 + edge.w3 + edge.w2 + edge.w1 + edge.w0


@n2.node
class PD14_split6(PD14_neuron):
    """PD14_neuron reading its input in 6 per-link attrs (build(split=6)): w0 = w / 2, ..., w4 = w / 2**5,
    w5 = w / 2**5 -- exact, added smallest first (as PD14_split10)."""

    def receive(self, time: n2.time, edge: n2.receives.edge, source: n2.receives.source):
        self.current += edge.w5 + edge.w4 + edge.w3 + edge.w2 + edge.w1 + edge.w0


@n2.node
class PD14_split8(PD14_neuron):
    """PD14_neuron reading its input in 8 per-link attrs (build(split=8)): w0 = w / 2, ..., w6 = w / 2**7,
    w7 = w / 2**7 -- exact, added smallest first (as PD14_split10)."""

    def receive(self, time: n2.time, edge: n2.receives.edge, source: n2.receives.source):
        self.current += edge.w7 + edge.w6 + edge.w5 + edge.w4 + edge.w3 + edge.w2 + edge.w1 + edge.w0

import naer2 as n2


@n2.node(send="send", update="update", receive="receive")
class clock_source_until:
    """clock_source until t_stop: fires on every run starting before it, then never -- a finite signal, so a
    consumer's deliveries can be compared once everything has arrived, whatever its schedule did meanwhile
    (test_network_step: a slow consumer at any history depth)."""

    def __init__(self, t_stop: float):
        self.t_stop = t_stop
        self.tick: float = 0.0

    def update(self, time: n2.time):
        self.tick += 1.0

    def send(self, time: n2.time):
        if time < self.t_stop:
            n2.spike()

    def receive(self, time: n2.time, edge: n2.receives.edge, source: n2.receives.source):
        pass

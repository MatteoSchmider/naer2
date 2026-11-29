import naer2 as n2


@n2.node(send="send", update="update", receive="receive")
class early_return:
    """Early returns in receive and update (IfTransformer: the rest of a hook runs where no return was taken):
    receive skips a link of weight below 0.5, update stops counting once the potential is past 10."""

    def __init__(self):
        self.potential: float = 0.0
        self.updates: float = 0.0

    def update(self, time: n2.time):
        if self.potential > 10.0:
            return
        self.updates += 1.0

    def send(self, time: n2.time):
        pass

    def receive(self, time: n2.time, edge: n2.receives.edge, source: n2.receives.source):
        if edge.weight < 0.5:
            return
        self.potential += edge.weight

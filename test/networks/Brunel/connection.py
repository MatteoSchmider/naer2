import torch

import naer2 as n2
from naer2.types import Points, Position, Region


@n2.pattern
class Brunel_indegree:
    """Fixed in-degree: every target neuron draws K sources uniformly from the source population, with
    replacement (multapses kept; autapses too where source and target are one population -- as NEST's
    brunel_delta example). Drawn whole on the first call -- a pattern runs once per source -- and each
    source's targets handed out from it.

    The draw goes a chunk of targets at a time, twice (each chunk its own generator, seeded from the global
    one and its index: the same draws both times): counting every source's links, then placing each chunk's
    links at their sources' next free positions -- targets ascending in every row. Its memory: the result
    (int32, 4 B a link) and a chunk's, not a sort of the whole connection (Brunel 100k: ~17 GB transient a
    640 M-link connection before, 2026-11-30)."""

    CHUNK_LINKS = 1 << 24

    def __init__(self, K: int):
        self.K = K
        self._rows = None

    def _draw(self, n_src: int, n_tgt: int):
        base = int(torch.randint(0, 2**62, (1,)))
        per = max(1, self.CHUNK_LINKS // self.K)  # targets a chunk
        chunks = [(t0, min(t0 + per, n_tgt)) for t0 in range(0, n_tgt, per)]

        def sources(i, t0, t1):
            g = torch.Generator().manual_seed(base + i)
            return torch.randint(0, n_src, ((t1 - t0) * self.K,), generator=g, dtype=torch.int32)  # (sorts 2x faster)

        counts = torch.zeros(n_src, dtype=torch.int64)
        for i, (t0, t1) in enumerate(chunks):
            counts += torch.bincount(sources(i, t0, t1), minlength=n_src)
        offsets = torch.zeros(n_src + 1, dtype=torch.int64)
        offsets[1:] = torch.cumsum(counts, 0)
        targets = torch.empty(int(offsets[-1]), dtype=torch.int32)
        cursor = offsets[:-1].clone()  # each source's next free position
        for i, (t0, t1) in enumerate(chunks):
            src = sources(i, t0, t1)
            order = torch.argsort(src, stable=True)  # (by source; targets ascending within one)
            src = src[order]
            n = torch.bincount(src, minlength=n_src)
            first = torch.cumsum(n, 0) - n  # each source's first link in the sorted chunk
            pos = cursor[src] + torch.arange(len(src)) - first[src]
            targets[pos] = (t0 + order // self.K).to(torch.int32)
            cursor += n
        return targets, offsets

    def __call__(self, position: Position, source_region: Region, target_region=None) -> Region:
        if target_region is None:
            target_region = source_region
        lo = int(source_region[0][0])
        if self._rows is None:
            n_src = int(source_region[0][1] - source_region[0][0])
            n_tgt = int(target_region[0][1] - target_region[0][0])
            self._rows = self._draw(n_src, n_tgt)
        targets, offsets = self._rows
        s = int(position[0]) - lo
        return Points(targets[offsets[s]:offsets[s + 1]].unsqueeze(1))

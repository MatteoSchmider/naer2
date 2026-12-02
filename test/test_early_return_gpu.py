"""
An early return in a hook ends it for the lanes it applies to, the rest running everywhere else
(naer2/transpiler/transformers/if_transformer.py: IfTransformer._absorb_returns): test/nodes/early_return.py's
receive skips links of weight below 0.5, its update stops counting once the potential is past 10 -- through a
queue (one delay) and the slotted ring (per-link delays).
"""

import pytest
import torch

from test.networks.PD14.connection import PD14_connection
from test.nodes import commanded, early_return

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a real GPU (CUDA/ROCm) to launch the kernel"
)


@pytest.mark.parametrize("per_link", [False, True], ids=["queue", "slotted"])
def test_early_returns_in_receive_and_update(per_link):
    torch.manual_seed(0)
    src, dst = commanded() * 200, early_return() * 300
    conn = src >> PD14_connection(0.2) >> dst  # (~12 links a target: either side of 10)
    weight = 2.0 * torch.rand(conn.shape)
    conn.weight = weight
    conn.delay = (0.2 + 0.1 * (torch.rand(conn.shape) < 0.5).float()) if per_link else 0.2
    dst.resolution = 0.1
    fires = torch.rand(200, generator=torch.Generator().manual_seed(1)) < 0.3
    n_rounds = 8
    for r in range(n_rounds):
        t = round(1.0 + 0.1 * r, 6)
        src.fire_now = (fires if r == 0 else torch.zeros(200, dtype=torch.bool)).float()
        src.run(t, t + 0.1, round_id=r)
        dst.run(t, t + 0.1, round_id=r)
    dst.check()
    assert dst.runtime.queues != per_link
    # every link of a firing source of weight 0.5 or more, summed into its target -- the lighter ones returned
    offs, tgt = conn.fabric.topology.source_offsets, conn.fabric.topology.target_indices.long()
    w = conn.fabric.weight.cpu().double()
    want = torch.zeros(300, dtype=torch.float64)
    for s in fires.nonzero().flatten().tolist():
        heavy = w[offs[s]:offs[s + 1]] >= 0.5
        want.index_add_(0, tgt[offs[s]:offs[s + 1]][heavy], w[offs[s]:offs[s + 1]][heavy])
    potential = dst.potential.cpu().double()
    assert torch.allclose(potential, want, atol=1e-4) and bool((want > 10).any()) and bool((want <= 10).any())
    # update counted every run until the potential passed 10 -- from the run its heavy links' arrivals pass 10 on
    # (per-link delays: those at 0.2 in round 2, at 0.3 in round 3) --, every run where it didn't
    d = conn.fabric.delay
    d = d.cpu().double() if isinstance(d, torch.Tensor) else torch.full((len(w),), float(d), dtype=torch.float64)
    early = torch.zeros(300, dtype=torch.float64)  # (the heavy links arriving in round 2)
    for s in fires.nonzero().flatten().tolist():
        sl = slice(offs[s], offs[s + 1])
        heavy = (w[sl] >= 0.5) & (d[sl] < 0.25)
        early.index_add_(0, tgt[sl][heavy], w[sl][heavy])
    updates = dst.updates.cpu()
    past = want > 10
    assert bool((updates[~past] == n_rounds).all())
    assert torch.equal(updates[past], torch.where(early[past] > 10, 2.0, 3.0).float())
    assert per_link == bool((early[past] <= 10).any())  # (slotted: both rounds seen)

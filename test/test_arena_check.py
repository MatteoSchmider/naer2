"""
The device-side arena check (PopulationRuntime.arena_check, fused.py: ARENA_CHECK): every block a pull pops and
delivery frees against a held count per (group, block) -- silent through stops, reruns and resizes (the
counts rebuilt from the tables), and the first violation reported once the arena breaks (a held block on a
free stack: the next pop takes it twice).
"""

import pytest
import torch

from test.networks.mini_ei import build

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a real GPU (CUDA/ROCm) to launch the kernels"
)


def _net():
    torch.manual_seed(0)
    network, pops = build()
    for pop in pops.values():
        pop.potential = torch.normal(-52.0, 4.0, pop.potential.shape)
        for conn in pop.incoming:
            conn.delay = 0.5
    pops["E"].ring_block, pops["E"].ring_in_flight = 4, 0.0  # (E's arena at its minimum: it stops and grows)
    network.step(0.1)
    for pop in pops.values():
        pop.runtime.arena_check = True
    return network, pops


def test_the_arena_check_is_silent_through_stops_and_resizes():
    network, pops = _net()
    network.step(3.0)
    for pop in pops.values():
        pop.check()
    rt = pops["E"].runtime
    assert rt.sizer.stops and rt.sizer.growths, "E stopped a run and its ring grew"
    for name, pop in pops.items():
        assert pop.runtime.arena_errors() is None, f"{name}: {pop.runtime.arena_errors()}"


def test_a_held_block_on_a_free_stack_is_reported():
    network, pops = _net()
    rt = pops["E"].runtime
    rt.settle()
    ring = rt.ring
    # no stop and no resize in the step below: either rebuilds the free stacks from the tables, the planted
    # block gone (a stop at E's run 3 did, whenever its growth from runs 1-2 hadn't been judged in time)
    ring.resize(n_blocks=4 * ring.n_blocks, log_cap=4 * ring.log_cap)
    rt.sizer.shrink_window = 1 << 30
    resizes, stops = len(rt.sizer.resizes), len(rt.sizer.stops)
    held = {}
    # every block a group could pop: one its first queue holds -- its top free block, moved to the queue's table
    # (the queue's next block: held until its head passes it). (Not a block a queue holds already: the tables
    # start empty, and early on a queue holds at most its tail block -- freed before the group pops again.)
    for g in range(ring.n_groups):
        c, top, n = g * ring.n_slots, int(ring.top[g]), int(ring.nblk[g * ring.n_slots])
        held[g] = int(ring.stack[g, top - 1])
        ring.table[c, n], ring.nblk[c] = held[g], n + 1
        ring.stack[g, :top - 1] = held[g]
        ring.top[g] = top - 1
    with pytest.raises(RuntimeError, match="arena check found a violation"):  # (raised when the run is judged:
        network.step(1.0)  # during the step, or -- its last runs still pending when it returns -- at the settle)
        rt.settle()
    assert (len(rt.sizer.resizes), len(rt.sizer.stops)) == (resizes, stops)
    err = rt.arena_errors()
    assert err is not None and err["kind"] == "pop" and err["block"] == held[err["group"]], err
    # raised once: E's other runs dropped with it (Ledger.abandon), not left for whoever settles the device next
    # -- another network's step (the recovery is the device's: it judges every runtime's runs)
    assert not rt.ledger.pending
    assert not [k for k, e in rt.recovery.journal.items() if not isinstance(k[0], str) and e[0] is rt]
    other, other_pops = _net()
    other.step(0.5)
    for pop in other_pops.values():
        pop.check()

"""
A population's names in its generated kernel (fused_template.py build, HookTranspiler's local_prefix): its node
attrs (self.x) and its hooks' locals and time parameters share one scope with the template's names -- prefixed on
the hooks' own code, before anything is lowered (u_x, an attr's pointer u_x_ptr). So every name is free: the
template's own (an attr log next to its log_ptr, a local plan) and those the lowering inserts into the hooks'
code itself (mask, offs, seed, is_target, w, time, t_end, ...).
"""

import pytest
import torch

import naer2 as n2
from test.nodes import commanded
from test.patterns import all_to_all


@n2.node
class _counts_arrivals:  # (a natural name for a record of arrivals: the template's delivery log's)
    def __init__(self):
        self.log: float = 0.0
        self.plan: float = 0.0

    def update(self, time: n2.time):
        ring = 2.0  # (a local named like one of the template's arguments)
        self.plan += ring

    def send(self, time: n2.time):
        pass

    def receive(self, time: n2.receives.time, edge: n2.receives.edge, source: n2.receives.source):
        self.log += 1.0


@n2.node
class _lowering_names:
    """Names the lowering inserts into the hooks' code itself, and the template's, as the population's own: attrs
    (mask, offs), locals (seed, is_target, w), time parameters (t_end, t_start)."""

    def __init__(self):
        self.mask: float = 0.0
        self.offs: float = 0.0
        self.last: float = -1.0

    def update(self, t_end: n2.time):
        seed = 2.0
        is_target = 1.0
        self.mask += seed
        self.offs = t_end + is_target

    def send(self, time: n2.time):
        pass

    def receive(self, t_start: n2.receives.time, edge: n2.receives.edge, source: n2.receives.source):
        w = 3.0
        self.mask += w
        self.last = t_start


def test_the_template_s_own_names_are_free_to_use():
    k = (_counts_arrivals() * 4).fused_kernel()
    assert sorted(k.attrs) == ["log", "plan"]
    assert "u_log_ptr" in k.source and "u_ring = 2.0" in k.source


def test_the_lowering_s_names_are_free_to_use():
    src = (_lowering_names() * 4).fused_kernel().source
    for name in ("u_mask_ptr", "u_offs_ptr", "u_seed = 2.0", "u_is_target = 1.0", "u_w = 3.0", "u_t_end = t_end",
                 "u_t_start = time"):
        assert name in src, name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a real GPU (CUDA/ROCm) to launch the kernel")
def test_template_named_attrs_hold_their_values():
    """Every source fires once (all to all): log counts each target's 8 inputs, plan its updates' 2.0 each --
    the attrs as named, next to the template's own log_ptr and plan."""
    src, dst = commanded() * 8, _counts_arrivals() * 8
    src.fire_now = torch.ones(8)
    src.timestep = dst.timestep = 0.1
    src >> all_to_all >> dst
    dst.network.step(0.5)  # (five runs: 0.0 to 0.4)
    assert torch.equal(dst.log.cpu(), torch.full((8,), 8.0))
    assert dst.network.position(dst).run_id == 5 and torch.equal(dst.plan.cpu(), torch.full((8,), 2.0 * 5))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a real GPU (CUDA/ROCm) to launch the kernel")
def test_the_lowering_s_names_hold_their_values():
    """Every source fires once (all to all, a delay of 0.1): mask adds each run's 2.0 and each input's 3.0, offs
    is the last run's end + 1 (runs of 0.1 from 0: run r ends at 0.1 r), last the inputs' arrival -- the
    population's names next to the lowering's own (mask, offs, seed, is_target, w, t_end, t_start)."""
    src, dst = commanded() * 8, _lowering_names() * 8
    src.timestep = dst.timestep = 0.1
    conn = src >> all_to_all >> dst
    conn.delay = 0.1
    src.fire_now = torch.ones(8)
    dst.network.step(0.6)  # (six runs: 0.0 to 0.5)
    runs = 6
    assert dst.network.position(dst).run_id == runs
    t_end = 0.1 * runs
    assert torch.equal(dst.mask.cpu(), torch.full((8,), 2.0 * runs + 3.0 * 8))
    assert torch.allclose(dst.offs.cpu(), torch.full((8,), t_end + 1.0), atol=1e-5), (dst.offs, t_end)
    assert bool((dst.last.cpu() > 0).all())

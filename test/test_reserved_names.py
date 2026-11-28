"""
A population's names in its generated kernel (fused_template.py: _user_names, _prefixed): its node attrs
(self.x: the local x) and its hooks' locals share one scope with the template's names -- prefixed where the
hooks' code meets the template (u_x, its pointer u_x_ptr), so the template's own names are free to use (an attr
n_received next to the template's n_received_ptr, a local plan). The names the hooks' lowering inserts into their
code itself (mask, offs, time, ...: LOWERING_NAMES) can't be told apart once lowered: rejected, by name.
"""

import pytest
import torch

import naer2 as n2
from naer2.transpiler.templates.fused_template import LOWERING_NAMES, _template_names
from test.nodes import commanded
from test.patterns import all_to_all


@n2.node
class _counts_arrivals:  # (a natural name for a counter: the template's own receive counter's)
    def __init__(self):
        self.n_received: float = 0.0
        self.plan: float = 0.0

    def update(self, time: n2.time):
        ring = 2.0  # (a local named like one of the template's arguments)
        self.plan += ring

    def send(self, time: n2.time):
        pass

    def receive(self, time: n2.receives.time, edge: n2.receives.edge, source: n2.receives.source):
        self.n_received += 1.0


@n2.node(receive=None)
class _has_a_mask:
    def __init__(self):
        self.mask: float = 0.0

    def update(self, time: n2.time):
        self.mask += 1.0

    def send(self, time: n2.time):
        pass


@n2.node(receive=None)
class _local_offs:
    def __init__(self):
        self.potential: float = 0.0

    def update(self, time: n2.time):
        offs = 2.0
        self.potential += offs

    def send(self, time: n2.time):
        pass


def test_the_template_s_own_names_are_free_to_use():
    k = (_counts_arrivals() * 4).fused_kernel()
    assert sorted(k.attrs) == ["n_received", "plan"]
    assert "u_n_received_ptr" in k.source and "u_ring = 2.0" in k.source


@pytest.mark.parametrize("node, match", [
    (_has_a_mask, r"_has_a_mask: the attr 'mask' is a name the hooks' lowering inserts"),
    (_local_offs, r"_local_offs: the hook's local 'offs' is a name the hooks' lowering inserts"),
], ids=["attr", "hook-local"])
def test_a_name_the_lowering_inserts_is_rejected(node, match):
    with pytest.raises(ValueError, match=match):
        (node() * 4).fused_kernel()


def test_the_lowering_s_names_are_the_template_s():
    assert LOWERING_NAMES - {"tl", "math", "is_target"} <= _template_names()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a real GPU (CUDA/ROCm) to launch the kernel")
def test_template_named_attrs_hold_their_values():
    """Every source fires once (all to all): n_received counts each target's 8 inputs, plan its updates' 2.0 each --
    the attrs as named, next to the template's own n_received_ptr and plan."""
    src, dst = commanded() * 8, _counts_arrivals() * 8
    src.fire_now = torch.ones(8)
    src.timestep = dst.timestep = 0.1
    src >> all_to_all >> dst
    dst.network.step(0.5)
    assert torch.equal(dst.n_received.cpu(), torch.full((8,), 8.0))
    runs = dst.network.scheduler.state(dst).run_id
    assert runs > 1 and torch.equal(dst.plan.cpu(), torch.full((8,), 2.0 * runs))

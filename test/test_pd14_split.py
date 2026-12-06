"""
PD14 with every weight split in several per-link attrs (test/networks/PD14/split.py: two halves, weight_a +
weight_b; or n exact parts, w0 .. w<n-1>, w / 2 to w / 2**(n-1) and that again, added smallest first -- the sum
exactly its weight) against PD14 itself: the same draws, the same rounds, so a receive reading 2 or 10 attrs a link
(D-7: that many attr slots, a link's block) must give PD14's run bit for bit -- every population's state, every
attr -- every attr slot staged in the inbox, or only each entry's reference (the slots loaded through it at
receive): staged by default (references where it wouldn't fit the device), or as set (attr_direct; 1 of 10: the
first staged, the rest referenced). At a tenth of PD14's sizes (its
probabilities, so a hundredth of its links), 50 ms.

Full size, timed: python tools/pd14_bench.py --split=2 / --split=10 (against python tools/pd14_bench.py).
"""

import copy
import functools

import pytest
import torch

from test.networks.PD14.net import build, description

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a real GPU (CUDA/ROCm) to launch the kernels"
)

SCALE = 0.1


@functools.lru_cache(maxsize=1)
def _plain() -> tuple:
    return tuple(_run(1).items())


def _run(split: int, direct: int | None = None, ms: float = 50.0) -> dict:
    desc = copy.deepcopy(description)
    desc["populations"]["size"] = [max(1, round(n * SCALE)) for n in desc["populations"]["size"]]
    desc["T"]["size"] = max(1, round(desc["T"]["size"] * SCALE))
    torch.manual_seed(0)
    network = build(desc, split=split)
    for pop in network.populations:
        pop.attr_direct = direct
    network.step(ms)
    pops = sorted(network.populations, key=lambda p: (len(p.shape), type(p.instance).__name__))
    state = {}
    for i, pop in enumerate(pops):
        pop.check()
        pop.runtime.settle()
        for name, t in pop.runtime.state.items():
            state[(i, name)] = t.detach().cpu().clone()
        if split > 1 and pop.incoming:
            assert pop.runtime.kernel.n_attr_slots == split and len(pop.runtime.kernel.edge_attrs[0]) == split
            assert pop.runtime._nd == (direct if direct is not None else split)  # (staged by default)
    return state


@pytest.mark.parametrize("parts, direct", [(2, None), (2, 0), (5, None), (10, None), (10, 0), (10, 1)],
                         ids=["2-staged", "2-referenced", "5-staged", "10-staged", "10-referenced", "10-first-staged"])
def test_split_weights_run_pd14_bit_for_bit(parts, direct):
    plain, split = dict(_plain()), _run(parts, direct)
    assert plain.keys() == split.keys()
    spiking = [k for k in plain if k[1] == "t_ref_end" and bool((plain[k] > 0).any())]
    assert len(spiking) >= 4  # (activity: most populations fired, so their inputs were delivered)
    for key in plain:
        assert torch.equal(plain[key], split[key]), key

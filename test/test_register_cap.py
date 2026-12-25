"""Registers against programs resident (naer2/sim/runtime.py compile_options): a kernel whose programs don't all
fit on the device at once is compiled with fewer registers where that makes room for more of them without spilling
-- never otherwise; on every backend, for the device at hand."""

from types import SimpleNamespace

import pytest
import torch

import naer2.sim.runtime as runtime
from naer2.sim.runtime import compile_options

DEVICE = SimpleNamespace(type="cuda")
MAX = dict(warp_size=32, max_threads_per_multi_processor=2048)
# (registers and shared memory a multiprocessor, as the device properties give them; multiprocessors)
DEVICES = {
    "nvidia large": (None, SimpleNamespace(major=8, regs_per_multiprocessor=65536, multi_processor_count=128,
                                           shared_memory_per_multiprocessor=100 << 10, **MAX)),
    "nvidia small": (None, SimpleNamespace(major=8, regs_per_multiprocessor=65536, multi_processor_count=16,
                                           shared_memory_per_multiprocessor=100 << 10, **MAX)),
    "amd small": ("7", SimpleNamespace(major=11, regs_per_multiprocessor=131072, multi_processor_count=6,
                                       shared_memory_per_multiprocessor=64 << 10, **MAX)),
}


@pytest.fixture
def on(monkeypatch):
    """on(device)(n_regs, needs): compile() there of a kernel that takes n_regs by itself and spills below `needs`;
    the options tried in .tried."""
    def device(name):
        hip, props = DEVICES[name]
        monkeypatch.setattr(torch.version, "hip", hip)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)

        def resident(c, props):
            memory = props.shared_memory_per_multiprocessor // c.metadata.shared * (2 if hip else 1)
            return min(props.regs_per_multiprocessor // (128 * (-(-c.n_regs // 8) * 8)), memory, 16)

        monkeypatch.setattr(runtime, "_resident", resident)

        def kernel(n_regs, needs, shared=6000, spills=0):
            def compile(options):
                compile.tried.append(options)
                most = options.get("maxnreg", 256)
                if options.get("waves_per_eu"):
                    most = props.regs_per_multiprocessor // (128 * options["waves_per_eu"]) // 8 * 8
                regs = min(n_regs, most)
                return SimpleNamespace(n_regs=regs, n_spills=spills + max(needs - regs, 0),
                                       metadata=SimpleNamespace(num_warps=4, shared=shared))
            compile.tried = []
            return compile
        return kernel
    return device


# one kernel, 392 programs: the large device holds them all at 4 a multiprocessor, the small ones never do -- they
# go on as far as nothing spills
@pytest.mark.parametrize("name, options", [
    ("nvidia large", {"maxnreg": 128}), ("nvidia small", {"maxnreg": 96}), ("amd small", {"waves_per_eu": 10})])
def test_the_slack_is_taken_back_as_far_as_the_device_gains(on, name, options):
    assert compile_options(on(name)(163, needs=90), 392, 0, None, DEVICE) == options


@pytest.mark.parametrize("name", DEVICES)
def test_never_for_spills(on, name):
    assert compile_options(on(name)(163, needs=163), 392, 0, None, DEVICE) == {}
    assert compile_options(on(name)(163, needs=90, spills=2), 392, 0, None, DEVICE) != {}  # (no more than it had)


@pytest.mark.parametrize("name", DEVICES)
@pytest.mark.parametrize("shared, n_programs", [(6000, 12), (64 << 10, 10_000)],
                         ids=["every program fits", "shared memory the limit"])
def test_nothing_else_compiled_where_registers_dont_matter(on, name, shared, n_programs):
    compile = on(name)(163, needs=90, shared=shared)
    assert compile_options(compile, n_programs, 0, None, DEVICE) == {}
    assert compile.tried == [{}]


@pytest.mark.parametrize("name, options", [
    ("nvidia large", {"maxnreg": 200}), ("nvidia small", {"maxnreg": 200}), ("amd small", {"waves_per_eu": 3})])
def test_a_set_option_is_kept(on, name, options):
    compile = on(name)(163, needs=90)
    assert compile_options(compile, 10_000, 3, 200, DEVICE) == options
    assert compile.tried == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="a GPU's")
def test_a_real_kernel_fits_no_fewer_and_spills_no_more():
    from test.networks.Brunel import build
    net, _ = build(1000)
    net._ensure_runtimes()
    net.step(5.0)
    part = net.executor.fused_round().parts[0]
    rts = part.runtimes
    args, key, _ = part._args([rt.entry_params(torch.zeros(1, runtime.RUN_WORDS, dtype=torch.int32,
                                                           device=rt.device), 0, 0) for rt in rts])
    names = runtime_names(rts, key)

    def compile(options):
        return part.kernel.warmup(*args, **names, num_warps=part.num_warps, grid=(part.n_programs,), **options)

    plain, chosen = compile({}), compile(compile_options(compile, 1 << 20, 0, None, rts[0].device))
    assert chosen.n_spills <= plain.n_spills
    props = torch.cuda.get_device_properties(rts[0].device)
    assert runtime._resident(chosen, props) >= runtime._resident(plain, props) > 0


def runtime_names(runtimes, key):
    per = len(key) // len(runtimes)
    return {f"p{i}_{c}": key[i * per + j] for i, rt in enumerate(runtimes)
            for j, c in enumerate(rt._constexpr_names)}

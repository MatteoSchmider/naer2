"""The GPU's load latencies, by where the data lives: one program follows a random cycle through a buffer, each
load's address the previous load's value (a pointer chase: nothing to overlap), 128-byte strides (no two steps
on one cache line). Buffer sizes pick the level: L1 (a few KiB), L2 (MiB, under the L2's size), DRAM (far past
it; TLB misses included at the largest). Reported per load, in ns and in cycles at the SM clock while it ran.

    python tools/latency_probe.py [--steps=200000]
"""

import ctypes
import os
import sys

import torch
import triton
import triton.language as tl

opts = {a.split("=")[0][2:]: a.split("=")[1] for a in sys.argv if a.startswith("--") and "=" in a}
STEPS = int(opts.get("steps", 200000))
STRIDE = 32  # int32 words: 128 bytes


@triton.jit
def chase(buf, out, steps):
    i = tl.load(buf)  # (the cycle's first index)
    for _ in range(steps):
        i = tl.load(buf + i)
    tl.store(out, i)


def _sm_clock():
    try:
        lib = ctypes.CDLL("libnvidia-ml.so.1")
        lib.nvmlInit_v2()
        h, mhz = ctypes.c_void_p(), ctypes.c_uint()
        lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h))
        return lambda: mhz.value if lib.nvmlDeviceGetClockInfo(h, 1, ctypes.byref(mhz)) == 0 else 0
    except OSError:
        return lambda: 0


def probe(nbytes, steps):
    n = max(nbytes // (4 * STRIDE), 2)  # (lines in the buffer)
    perm = torch.randperm(n)
    nxt = torch.empty(n, dtype=torch.int64)
    nxt[perm] = perm.roll(-1)  # (one cycle through every line)
    buf = torch.zeros(n * STRIDE, dtype=torch.int32)
    buf[::STRIDE] = (nxt * STRIDE).int()
    buf = buf.cuda()
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    chase[(1,)](buf, out, min(steps, 1000), num_warps=1)  # (warm: compiled, the buffer touched once)
    chase[(1,)](buf, out, min(n, 2 * steps), num_warps=1)  # (a cache-sized buffer resident before the timing)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    chase[(1,)](buf, out, steps, num_warps=1)
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1e6 / steps  # ns a load


clock = _sm_clock()
print(f"{torch.cuda.get_device_name(0)}: L2 {torch.cuda.get_device_properties(0).L2_cache_size / 2**20:.0f} MiB")
for label, size in (("L1", 16 * 2**10), ("L1/L2 edge", 192 * 2**10), ("L2", 4 * 2**20), ("L2", 32 * 2**20),
                    ("DRAM", 256 * 2**20), ("DRAM + TLB", 4 * 2**30)):
    ns = probe(size, STEPS)
    mhz = clock()
    print(f"  {label:11s} {size / 2**20:9.3f} MiB: {ns:6.1f} ns a load" + (f" ({ns * mhz / 1000:5.0f} cycles at "
                                                                             f"{mhz} MHz)" if mhz else ""))

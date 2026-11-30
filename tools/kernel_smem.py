"""Where the fused Brunel kernel's shared memory goes: Triton's own allocation pass (NVIDIA: make_llir's passes up to
allocate_shared_memory_nv) run on the compiled kernel's TTGIR, every buffer listed with its offset, size and
source line. Buffers whose lifetimes don't overlap share offsets (the allocator reuses them); the kernel's total
is the highest end. Scratch (layout conversions, reductions, atomics) shows as its op, its size not in the IR.

    python tools/kernel_smem.py [--N=10000] [--G=256] [--all]      (--all: scratch too)
"""

import os
import re
import sys
import tempfile
from collections import defaultdict

sys.path[:0] = [os.getcwd()]
import torch
from triton._C.libtriton import ir, nvidia, passes
from triton.backends.nvidia.compiler import get_ptx_version_from_options

from test.networks.Brunel import build, description

opts = {a.split("=")[0][2:]: a.split("=")[1] for a in sys.argv if a.startswith("--") and "=" in a}
N = int(opts.get("N", 10000))
G = int(opts["G"]) if "G" in opts else None
network, pops = build(N, desc=dict(description, **({"group_size": G} if G else {})))
network.run_graph(max_launches=1)
torch.cuda.synchronize()
fused = network.executor.fused_round()
c = fused.compiled

ctx = ir.context()
ir.load_dialects(ctx)
nvidia.load_dialects(ctx)
with tempfile.NamedTemporaryFile("w", suffix=".ttgir", delete=False) as f:
    f.write(c.asm["ttgir"])
mod = ir.parse_mlir_module(f.name, ctx)
mod.context = ctx
cap = c.metadata.target.arch
pm = ir.pass_manager(ctx)
passes.ttgpuir.add_combine_tensor_select_and_if(pm)
passes.ttgpuir.add_allocate_warp_groups(pm, False)
passes.convert.add_scf_to_cf(pm)
passes.gluon.add_inliner(pm)
nvidia.passes.ttgpuir.add_allocate_shared_memory_nv(pm, cap, get_ptx_version_from_options(c.metadata, cap))
pm.run(mod, "make_llir")
text = mod.str() if hasattr(mod, "str") else str(mod)
os.unlink(f.name)

# locations: #locN = loc("file":line:col) / fused / callsite aliases -> the innermost file:line
locs = {}
for m in re.finditer(r'^(#loc\d*) = loc\((.*)\)$', text, re.M):
    locs[m.group(1)] = m.group(2)


def where(ref, depth=0):
    s = locs.get(ref, ref)
    m = re.search(r'"([^"]+)":(\d+)', s)
    if m:
        return f"{os.path.basename(m.group(1))}:{m.group(2)}"
    if depth < 8:
        for r in re.findall(r'#loc\d*', s):  # (callsite(callee at caller), fused[...]: the first resolvable)
            w = where(r, depth + 1)
            if w:
                return w
    return ""


SIZE = {"f32": 4, "i32": 4, "i64": 8, "f64": 8, "f16": 2, "bf16": 2, "i16": 2, "i8": 1, "i1": 1}
rows = []
for line in text.splitlines():
    m = re.search(r'allocation\.offset = (\d+) : i32', line)
    if not m:
        continue
    off = int(m.group(1))
    op = re.search(r'"?([a-z_]+\.[a-z_.]+)"?[ (]', line.split("=", 1)[-1])
    op = op.group(1) if op else "?"
    size = None
    t = re.search(r'!ttg\.memdesc<([\dx]+)x(\w+),', line)
    if t:
        n = 1
        for d in t.group(1).split("x"):
            n *= int(d)
        size = n * SIZE.get(t.group(2), 4)
    loc = re.search(r'loc\((#loc\d*)\)\s*$', line)
    rows.append((off, size, op, where(loc.group(1)) if loc else ""))

total = c.metadata.shared
print(f"{torch.cuda.get_device_name(0)}: Brunel N={N} fused kernel, {total} B shared ({total / 1024:.1f} KiB), "
      f"{c.n_regs} registers, {fused.num_warps} warps\n")
print("BUFFERS (allocated: shared-memory descriptors), by offset")
seen = defaultdict(int)
for off, size, op, w in rows:
    if size is None:
        continue
    seen[(off, size, w)] += 1
for (off, size, w), n in sorted(seen.items()):
    print(f"  {off:7d} .. {off + size:7d}  {size:6d} B  {w}" + (f"  (x{n})" if n > 1 else ""))
scratch = sorted({(off, op, w) for off, size, op, w in rows if size is None})
print(f"\nSCRATCH: {len(scratch)} ops, offsets {min((o for o, _, _ in scratch), default=0)} .. "
      f"{max((o for o, _, _ in scratch), default=0)}")
if "--all" in sys.argv:
    for off, op, w in scratch:
        print(f"  {off:7d}  {op:32s} {w}")

"""Where a fused kernel's registers go: every SASS instruction's live registers (nvdisasm's life ranges) joined to its
source line (nvdisasm's line info, with the inlining chain) -- the peak and where it sits, by function and line of
the kernel's sources (fused.py, the generated hooks), each line's callers.

    python tools/kernel_regs.py [brunel|pd14] [--N=10000] [--G=256] [--top=25] [--over=R] [--maxnreg=R] [--peak]

--over: list the instructions' lines where more than R registers are live (default: the kernel's count - 24);
--maxnreg: compiled with that cap (a probe). nvdisasm: $NVDISASM, else the first whose flow analysis reads the
cubin (the toolkit's own under /usr/local/cuda*/bin; Triton's bundled one may not: an ELF format it can't
analyse -- "Cannot print life ranges").
"""

import glob
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "tools")]
import torch
import triton

NET = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "brunel"
opts = {a.split("=")[0][2:]: a.split("=")[1] for a in sys.argv if a.startswith("--") and "=" in a}
TOP = int(opts.get("top", 25))

if NET == "pd14":
    from pd14_network import _network

    net, pops = _network(int(opts.get("G", 256)))
    pops = dict(pops)
else:
    from test.networks.Brunel import build, description

    G = int(opts["G"]) if "G" in opts else None
    net, pops = build(int(opts.get("N", 10000)), desc=dict(description, **({"group_size": G} if G else {})))
net.run_graph(max_launches=1)
torch.cuda.synchronize()
if "maxnreg" in opts:
    for p in pops.values():
        p.runtime.maxnreg = int(opts["maxnreg"])
    net.executor.fused, net.executor.graphs = None, {}  # (rebuilt with the cap, compiled at its first launch)
    net.run_graph(max_launches=1)
    torch.cuda.synchronize()
c = net.executor.fused_round().compiled
cubin = tempfile.NamedTemporaryFile(suffix=".cubin", delete=False)
cubin.write(c.asm["cubin"])
cubin.close()


def _nvdisasm():
    """An nvdisasm whose flow analysis reads this cubin (life ranges need it)."""
    cands = ([os.environ["NVDISASM"]] if "NVDISASM" in os.environ else []) + sorted(
        glob.glob("/usr/local/cuda*/bin/nvdisasm"), reverse=True) + [
        os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/nvdisasm")]
    for nv in cands:
        r = subprocess.run([nv, "-plr", "-lrm", "count", cubin.name], capture_output=True, text=True)
        if r.returncode == 0 and "Cannot print life ranges" not in r.stderr and "// |" in r.stdout:
            return nv, r.stdout
    sys.exit("no nvdisasm here reads this cubin's flow (set NVDISASM to a CUDA toolkit's)")


nv, life = _nvdisasm()
lines = subprocess.run([nv, "-gi", cubin.name], capture_output=True, text=True).stdout
os.unlink(cubin.name)

INSTR = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;")
live = {}  # offset -> live GPRs
for ln in life.splitlines():
    m = INSTR.search(ln)
    if m and "// |" in ln:
        live[int(m.group(1), 16)] = int(ln.split("// |")[1].split("|")[0])
src = {}  # offset -> [(file, line), ...] innermost first
spill = {}  # offset -> "STL" / "LDL" (local memory: a spill's store or reload)
frames = []
for ln in lines.splitlines():
    if ln.strip().startswith("//##"):
        # (each //## line: a frame and the one it's inlined at; a group's first line the innermost)
        frames += [(f, int(n)) for f, n in re.findall(r'File "([^"]+)", line (\d+)', ln)]
        continue
    m = INSTR.search(ln)
    if m:
        chain = [fr for i, fr in enumerate(frames) if i == 0 or fr != frames[i - 1]]  # (the repeats out)
        src[int(m.group(1), 16)] = chain
        op = re.search(r"\b(STL|LDL)(\.\w+)*\b", m.group(2))
        if op:
            spill[int(m.group(1), 16)] = op.group(1)
        frames = []


_defs = {}


def func_of(path, line):
    """The function (def) a source line is in -- the file read where the line info says it is."""
    if path not in _defs:
        try:
            text = open(path).read().splitlines()
        except OSError:
            text = []
        _defs[path] = [(i + 1, m.group(1)) for i, t in enumerate(text) for m in [re.match(r"\s*def (\w+)", t)] if m]
    name = "?"
    for i, n in _defs[path]:
        if i > line:
            break
        name = n
    return name


def ours(path):
    return "triton/language" not in path and "site-packages" not in path


def where(frs):
    """The innermost frame in our sources (fused.py, the generated hooks) and its callers'."""
    own = [(f, n) for f, n in frs if ours(f)]
    return [(os.path.basename(f).split("_1")[0] if "naer2_fused" in f else os.path.basename(f), n, func_of(f, n))
            for f, n in own]


peak = max(live.values())
over = int(opts.get("over", c.n_regs - 24))
print(f"{torch.cuda.get_device_name(0)}, {NET}: fused kernel {c.n_regs} registers ({c.n_spills} spills); live at "
      f"most {peak}, {len(live)} instructions ({nv})")
hist = defaultdict(int)
for v in live.values():
    hist[v // 16 * 16] += 1
print("instructions by live registers: " + ", ".join(f"{k}-{k + 15}: {hist[k]}" for k in sorted(hist)))
by_line = defaultdict(lambda: [0, 0, None])  # (file, line, func) -> [max live, instructions over, chain]
by_func = defaultdict(lambda: [0, 0])
for off, v in live.items():
    w = where(src.get(off, []))
    if not w:
        continue
    key = w[0]
    e = by_line[key]
    if v > e[0]:
        e[0], e[2] = v, w[1:4]
    e[1] += v > over
    f = by_func[key[2]]
    f[0] = max(f[0], v)
    f[1] += v > over
print(f"\nfunctions by their peak (instructions over {over} live):")
for name, (mx, n) in sorted(by_func.items(), key=lambda x: -x[1][0])[:TOP]:
    print(f"  {mx:4d}  {n:6d}  {name}")
print(f"\nlines by their peak (instructions over {over}; the callers at the peak):")
for (f, n, name), (mx, k, chain) in sorted(by_line.items(), key=lambda x: (-x[1][0], -x[1][1]))[:TOP]:
    callers = " <- ".join(f"{fn}:{ln}" for _, ln, fn in (chain or []))
    print(f"  {mx:4d}  {k:5d}  {f}:{n} {name}" + (f"  <- {callers}" if callers else ""))
if spill:
    print(f"\nspills (local memory: {sum(v == 'STL' for v in spill.values())} stores, "
          f"{sum(v == 'LDL' for v in spill.values())} reloads) by line, with the callers:")
    at = defaultdict(lambda: [0, 0, None])
    for off, op in spill.items():
        w = where(src.get(off, []))
        if not w:  # (ptxas's own instruction, no line: the nearest one before it with a line of ours)
            prev = [o for o in src if o < off and where(src[o])]
            w = where(src[max(prev)]) if prev else [(f"@{off:#x}", 0, "-")]
        e = at[w[0]]
        e[0 if op == "STL" else 1] += 1
        e[2] = w[1:4]
    for (f, n, name), (st, ld, chain) in sorted(at.items(), key=lambda x: -(x[1][0] + x[1][1])):
        callers = " <- ".join(f"{fn}:{ln}" for _, ln, fn in (chain or []))
        print(f"  {st:3d} STL {ld:3d} LDL  {f}:{n} {name}" + (f"  <- {callers}" if callers else ""))
if "--peak" in sys.argv:  # (the instructions at the peak, each with its whole inlining chain as nvdisasm gives it)
    top = sorted(live.items(), key=lambda kv: -kv[1])[:int(opts.get("peak_n", 12))]
    print("\nthe peak's instructions (live registers, offset, chain innermost first):")
    for off, v in sorted(top):
        chain = " <- ".join(f"{os.path.basename(f)}:{n}" for f, n in src.get(off, [])) or "(no line info)"
        print(f"  {v:4d}  {off:#07x}  {chain}")
    # ptxas's out-of-line subroutines (no line info, at the kernel's end): what calls them, and how much is live there
    calls = [(int(m.group(1), 16), m.group(2)) for m in INSTR.finditer(lines) if re.search(r"\bCALL\b", m.group(2))]
    print(f"\ncalls ({len(calls)}): live registers, offset, the call, its chain")
    for off, ins in calls[:int(opts.get("peak_n", 12)) * 3]:
        chain = " <- ".join(f"{os.path.basename(f)}:{n}" for f, n in src.get(off, [])) or "(no line info)"
        print(f"  {live.get(off, 0):4d}  {off:#07x}  {ins[:90]:90s}  {chain}")

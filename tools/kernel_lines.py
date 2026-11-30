"""Which kernel source lines a workload compiles: Triton's code generator visits only a constexpr `if`'s active
branch (and only the functions a kernel calls), so the lines it visits while compiling are the code that
workload's kernels contain -- per file, recorded into a JSON file; then compared across workloads.

    python tools/kernel_lines.py record OUT.json SCRIPT [args]        a script (cwd on sys.path)
    python tools/kernel_lines.py record OUT.json -m pytest [args]     a test run
    python tools/kernel_lines.py report FILE USED.json... [--vs OTHER.json...] [--ranges]

record: TRITON_ALWAYS_COMPILE=1 (a cached kernel skips the frontend: nothing to record), set before Triton
loads. report: FILE's lines inside @jit functions -- statements, not blanks or comments -- that no USED
workload compiled; with --vs, split into what the OTHER workloads compile (e.g. the tests) and what nothing
compiles; per function, or with --ranges each line range.
"""

import ast
import json
import os
import sys
from collections import defaultdict


def record(out: str, argv: list[str]) -> None:
    os.environ["TRITON_ALWAYS_COMPILE"] = "1"
    sys.path[:0] = [os.getcwd()]
    from triton.compiler import code_generator as cg

    seen: dict[str, set] = defaultdict(set)
    visit = cg.CodeGenerator.visit

    def hooked(self, node):
        if isinstance(node, ast.stmt) and self.file_name and getattr(node, "lineno", None) is not None:
            end = getattr(node, "end_lineno", None) or node.lineno  # (synthesized nodes: no position)
            line = self.begin_line + node.lineno
            if isinstance(node, (ast.If, ast.For, ast.While, ast.With, ast.FunctionDef)):
                seen[self.file_name].add(line)  # (a compound statement: its header; its body as visited)
            else:
                seen[self.file_name].update(range(line, self.begin_line + end + 1))
        return visit(self, node)

    cg.CodeGenerator.visit = hooked

    def dump():
        with open(out, "w") as f:
            json.dump({k: sorted(v) for k, v in seen.items()}, f)

    import atexit
    atexit.register(dump)
    import runpy
    if argv[0] == "-m":
        sys.argv = [argv[1]] + argv[2:]
        try:
            runpy.run_module(argv[1], run_name="__main__", alter_sys=True)
        except SystemExit:
            pass
    else:
        sys.argv = argv
        try:
            runpy.run_path(argv[0], run_name="__main__")
        except SystemExit:
            pass


def jit_lines(path: str) -> dict[int, str]:
    """FILE's statement lines inside @...jit functions: line -> function."""
    tree = ast.parse(open(path).read())
    out = {}
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or not any("jit" in ast.unparse(d) for d in fn.decorator_list):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.stmt) and node is not fn:
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                    continue  # (a docstring)
                last = node.lineno if isinstance(node, (ast.If, ast.For, ast.While, ast.With)) else node.end_lineno
                for line in range(node.lineno, last + 1):
                    out[line] = fn.name
    return out


def load(paths: list[str], file: str) -> set:
    used = set()
    for p in paths:
        for k, v in json.load(open(p)).items():
            if os.path.abspath(k).endswith(os.path.normpath(file)) or os.path.basename(k) == os.path.basename(file):
                used.update(v)
    return used


def report(file: str, used_p: list[str], other_p: list[str], ranges: bool) -> None:
    lines = jit_lines(file)
    used, other = load(used_p, file), load(other_p, file)
    unused = {l: f for l, f in lines.items() if l not in used}
    total = len(open(file).read().splitlines())
    print(f"{file}: {total} lines, {len(lines)} statement lines in jit functions; compiled by "
          f"{', '.join(used_p)}: {len(lines) - len(unused)}; not: {len(unused)}"
          + (f" -- of those, by {', '.join(other_p)}: {sum(1 for l in unused if l in other)}, by nothing: "
             f"{sum(1 for l in unused if l not in other)}" if other_p else ""))
    per = defaultdict(lambda: [0, 0, 0])  # function -> [lines, unused & other, unused & nothing]
    for l, f in lines.items():
        per[f][0] += 1
        if l in unused:
            per[f][1 if l in other else 2] += 1
    print(f"\n  {'function':24s} {'lines':>5s} {'unused':>6s}" + ("  tests  none" if other_p else ""))
    for f, (n, a, b) in sorted(per.items(), key=lambda kv: -(kv[1][1] + kv[1][2])):
        if a + b:
            print(f"  {f:24s} {n:5d} {a + b:6d}" + (f" {a:6d} {b:5d}" if other_p else "")
                  + ("  (whole function)" if a + b == n else ""))
    if ranges:
        print("\n  unused ranges (line: function, who compiles it)")
        run = None  # (runs over the statement lines in order: blanks and comments between don't break one)
        for l in sorted(lines) + [None]:
            key = None if l is None or l not in unused else (unused[l], l in other)
            if run and key != run[2]:
                print(f"  {run[0]}-{run[1]} ({run[3]}): {run[2][0]}" + (" (tests)" if run[2][1] else " (nothing)"))
                run = None
            if key is not None:
                run = [l, l, key, 1] if run is None else [run[0], l, key, run[3] + 1]


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record(sys.argv[2], sys.argv[3:])
    else:
        args = sys.argv[3:]
        vs = args.index("--vs") if "--vs" in args else len(args)
        report(sys.argv[2], [a for a in args[:vs] if not a.startswith("--")],
               [a for a in args[vs + 1:] if not a.startswith("--")], "--ranges" in args)

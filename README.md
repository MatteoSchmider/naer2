# naer2 — directory layout

Reference for where things go. Read this before adding a new file.

## Top-level directories

```
naer2/        the library
test/         reusable components (nodes/edges/patterns/networks) + integration tests
unit/         unit tests — mirrors naer2/'s layout 1:1
showcases/    narrated demos — run and read, not part of the test suite
tools/        benchmarks and diagnostics
```

### `naer2/` — the library

The package. No tests live here.

### `test/` — components + integration tests

`test/nodes/`, `test/edges/`, `test/patterns/`, `test/networks/` are **not test
scaffolding** — they're a small set of standard components built with naer2
(LIF variants, synapse types, connectivity patterns, example networks like
PD14 and the mini_ei / coverage fixtures), versioned and tested alongside the
library itself. Integration tests, unit tests, and showcases all consume them.

`test/test_*.py` are the integration tests: each builds a real network through the full
node/edge/pattern/connection chain, compiles its kernels and runs them, comparing spikes and state with a
reference. Most need a GPU (CUDA or ROCm). The gap tests (`-k gap`) fail by design: each is an open feature
in TODO.md.

Run: `python -m pytest test/`

### `unit/` — unit tests

One file per thing under test, with no Population/Connection/network built —
construct the object or AST directly. **Mirrors `naer2/`'s layout 1:1**:
`naer2/transpiler/transformers/math_lowering_transformer.py` has its test at
`unit/transpiler/transformers/test_math_lowering_transformer.py`. Only create
the paths a real test needs — don't pre-create empty stubs for untested
modules. When something currently only gets exercised indirectly through a
`test/test_*.py` integration test, that's a gap, not a substitute; see
TODO.md.

Run: `python -m pytest unit/`

### `showcases/` — narrated demos

Human-oriented walkthroughs: build something, print it, read the output to
understand the API. Light `assert`s for internal sanity are fine, but these
are not part of the regression suite and aren't run by pytest.

Run individually, e.g. `python -m showcases.pd14`.

## Running everything

```
python -m pytest          # unit/ + test/ — the actual regression suite
python -m showcases.pd14  # one showcase at a time, by hand
```

## Notes

STATUS.md (performance, bottlenecks, the code's worst parts), TODO.md (open points and decisions), PLAN.md (their
order), SPIKES.md (how spikes are stored and delivered), BRUNEL.md (the Brunel model),
`naer2/transpiler/templates/limitations.md` (what limits the kernel), `tools/README.md` (benchmarks).

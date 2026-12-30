# Edge values: the design (a proposal, 2026-12-30)

**Superseded by `toys/edge_values.py`**: one interface, the value's type deciding what it does, and forward as the
first part of receive. Kept for the problems it lists and the host side (setting, reading); rewritten for the
integration. Shared values are put off.

On paper, before refactor B (PLAN.md, step 1); nothing here is implemented. What an edge attr can be, who holds it,
how it is set and read back, and what the kernel gets. Edge forward is designed on top of it next: the last section
is what it needs from here.

## What is wrong today

Each checked on the current code:

- **One number, two meanings.** `plastic_synapse(1.0, ...)` gives every link its own weight, starting at 1.0. The same
  number assigned, `conn.weight = 1.0`, means one value shared by every link -- and the kernel build then raises.
- **A receive that assigns `edge.weight` compiles, and the write is lost** without a word.
- **Setting:** `conn.weight` checks the name, `conn.fabric.weight` takes any (a typo is stored as a constant). An attr
  only the edge's forward reads can't be set on the connection at all. A tensor of the wrong length is found when the
  runtime is built, one of length 1 is spread over every link.
- **Reading:** `conn.weight` raises, `conn.delay` is a method, an edge's default can't be read anywhere.
- **On a running network** `conn.weight = w` raises, while `conn.fabric.weight = w` writes at once, without settling
  the pending runs: a stopped run is then rerun with the new weights.
- **Host memory:** a per-link value is a host tensor first, even one number for every link. PD14's 302 M links: 1.2 GB
  for the weights, as much for the delays.

## What an edge attr is

A connection has a fixed set of attrs: what its edge class declares, and what a hook reads as `edge.x` (the target's
receive at this port). Any other name raises, when set and when read. Two things decide an attr's kind, both known once
the network is built:

| given | no hook writes it | an edge hook writes it |
|---|---|---|
| a number | **constant** | **per link**, every link starting at it |
| a tensor, one value a link | **per link** | **per link** |
| a rule (drawn at the build) | **per link** | **per link** |
| `n2.shared(number)` | raises: a number does the same | **shared** |

- **Where the number comes from doesn't matter**: the edge class's default and `conn.weight = 1.0` mean the same.
- **Only the edge's own hooks write.** A receive that assigns `edge.x` raises.
- **An attr read but never given a value raises** at the build, naming the connection.
- **Types:** 32 bits a value: float32 today, int32 possible in the same storage (a counter, a state), by the class's
  annotation or default.

**A rule** is a function the build calls a chunk of links at a time, on the device: `conn.weight = n2.normal(87.8, 8.8,
min=0)`. No host tensor. It draws by the link's row, as the batched patterns do, so its exact signature belongs to
their design.

**The delay** is set and read the same way (number, tensor, rule), but it is structure, not a value a hook sees: it
decides the segments and the ring, so it is fixed at the build. `delay` and `resolution` are reserved names: an edge
class that declares one raises.

**Not edge values:** one value per target is the target neuron's state; one per source is the source's (D-10).

## Who holds it

One object per attr, on the connection; nothing else keeps a copy.

| kind | before the build | after the build |
|---|---|---|
| constant | the number | the number (a literal in the kernel) |
| per link | what was given: number, tensor or rule | its column in the simulation topology, on the device; what was given is dropped |
| shared | the number | one word in the runtime |

**Reading** `conn.weight` before the build returns what was set. After it: the number, or per link a tensor in the
connection's link order (a copy, rebuilt at each read as today), with the pending runs settled first.

**Setting** before the build replaces the value, its length checked at once (one per link; length 1 only for one link).
After the build:

- per link: a number or a tensor, the pending runs settled first, then written on the device. The kind stays.
- shared: a number, the same way.
- constant: raises -- it is in the compiled kernel. The message says to give a tensor if it has to change.
- delay: raises.

`conn.weight *= 0.5` works, as a read and a set. `conn.weight[i] = 0` after the build changes only the copy: the one
silent loss left, since torch has no read-only tensors. To be stated in the docstring.

**Link order:** sources in order, targets ascending within one. A source's several links to one target can swap at the
build if their delays differ; weight, delay and targets always agree with each other, as today.

`conn.fabric.x` goes away: `conn.x` is the only way in. Whether a `Fabric` class remains inside is refactor B's.

## What the kernel gets

The build step turns each connection's attrs into one plain description, the only thing the generator, the topology and
the runtime read:

    constants    {name: number}          literals in the hooks' code
    slots        [name, ...]             the link's block, in order; which receive reads, which forward reads / writes
    shared       {name: word}

- **The block is D-7's:** a link's per-link attrs side by side, 1, 2 or a multiple of 4 words. Those receive reads come
  first, those only forward touches after them: only the first part is staged in the inbox, so an attr of forward's
  own costs device memory, not shared memory.
- **Constants stay literals**, and variants differing in them alone stay one code (D-6). Past a few values, the kernel
  can read them from the plan by connection instead: the generator's choice, invisible outside.
- **Nothing changes for today's networks**: PD14 and Brunel get the kernels they have.

Memory, for scale: Brunel 100k's largest connection has ~640 M links. A weight a link is 2.6 GB, a weight and a last
spike time 5.1 GB.

## A shared value

One number every link reads and any may change. Updating it atomically during delivery would make its value depend on
the programs' timing, and runs are reproducible today. Proposed instead:

- every link of a run reads the value from the run's start;
- a hook may only add to it (`+=`, `-=`), anything else raises at the build;
- each program sums its own changes, and the run's last program adds the sums up in program order (it already merges
  the run's spikes) -- the new value is there for the next run.

Reproducible, no atomics on the value, one word a program. The price: a change isn't seen within its own run.

## What edge forward can rely on

- **One writer per link.** A link belongs to its target's group, so only that group's program writes it: no atomics
  for per-link values.
- **Reruns are safe.** A program that stops does so before it delivers anything, and a finished one is skipped in the
  rerun: a link's update is made exactly once.
- **A link met twice in one batch** (D-8, today accepted as a limitation) can probably be ruled out: it needs the same
  segment twice, so ending the batch before the second one is enough. For the forward design, with its cost.
- **`destination.x`, `source.x`, backward** (D-9 to D-11) need nothing more of the edge values. Backward writes the same
  blocks from the same program, through a reverse index of its own.

## To decide

1. **A number on an attr a hook writes: per link** (proposed), with `n2.shared` for the other. This reverses the
   current plan (TODO.md, scalar dynamic attrs), where `conn.weight = 0.2` on a plastic synapse is one shared value.
2. **A shared value's updates: summed per run** (proposed), or atomic and immediate as planned.
3. **Rules drawn on the device** as a third way to give a value: in now (proposed), or only numbers and tensors.
4. **A constant on a running network raises** (proposed), or recompiles the kernel with the new number.

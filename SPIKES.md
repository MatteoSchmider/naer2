# Spike management: queues and slots

Planning notes (2026-11-22), from Brunel's profile: phase 1 of PLAN.md, before the refactors. Replaces the general
pull (side runs, watermark, sequential appends) and the delay classes of BRUNEL.md step 3.

## Why

Brunel (N = 12500, 780M): ~230 ms wall per 1.5 ms step, 94% of it delivery. 98% of the pending records sit in side
runs, every cell has some, so every slot is merged one link at a time (`_merge_links`). The causes:

- **The history loses the producer's order**: E's programs emit in time order (0 descents per program), but a run's
  history is one flat list appended through atomics from every program -- 48% descents in list order.
- **Order is enforced on arrival, group-wide**: a link below the group's watermark (any cell's largest e) goes to
  a side run; only order within a cell matters.
- **The fallback is the common path**: side runs are a sorted insertion per link, delivered one link at a time.
- **Brunel sits in a slotted ring it doesn't need** (48 slots: 15 for D, 30 for its sources' windows, 3; the slot
  width the network's default 0.1 ms): with one delay per connection, emission order already is arrival order.

## The design

A population's incoming links come in **streams** -- a connection, or a connection's delay bucket -- each with
arrival = e + d. Two layouts, chosen per population (`Population`, from its incoming delays: a bug today, the
slotted ring always):

- **Queues** (every incoming connection one delay value): a queue per (group, incoming connection), in emission
  order -- its arrival order. Delivery merges a population's queues by arrival (e + D_c) up to the run's end, a
  cursor per queue (the block merge of step 3, its runs the queues). Exact. No slots: the next due arrival is the
  earliest head's e + D_c exactly (gating, scheduling: no slot ends, no `_floors`, no far future, no ring length).
  Several delay values across connections are covered; connections sharing a value don't share a queue (two
  sources interleave).
- **Slots** (any per-link delays): the ring of slots as now, every link of a slot at the slot's time (center or
  end, `slot_time`) -- order within a slot doesn't change a time. **Order there: reproducible, not emission order**
  (decided 2026-11-22): monotone times per target as before; within a slot a fixed order, never an atomics' one.

Both need **a deterministic spike stream** and **appends that keep its order**; queues need it **sorted by e** too:

- **Sorted, deterministic histories**: a source run's spikes ordered by (e, node) -- a counting sort, in naer1's
  style (its spike management: one counting sort for all of it). Queues then fill in order across pulls (a
  source's runs follow each other in time; within a run, sorted), and a slot's records come in a fixed order.
- **Order-preserving appends**: claims by a scan over a tile in stream order, not LDS atomics.
- **Uniform sources: a special case**: a run with one emission time is sorted already (ties by node); the
  specialization stays a compile-time one (PD14's pull).

## What goes

The watermark, side runs, `_side_insert`, `_merge_links`, the sequential general pull, the uniform contract
(flag 2), the delay classes (`NC`, `_stage_merged`'s classes become queues), `_floors` for queue populations, and
lost links (one batched pull for every source: it stops a run and reruns it).

Done 2026-11-28: the side runs, `_side_insert`, `_merge_links`, the sequential general pull, the delay classes and
lost links (every pull stops and reruns). The slotted ring took uniform sources only until 2026-12-02 (step (c)
below); its watermark and the uniform contract stay, a check (flag 2) on uniform sources.

## Order: the producer places, the consumer merges (decided 2026-11-22)

No program ever waits on another (no decoupled look-back: PD14's kernel latency can't spare it).

- **Deterministic placement, non-uniform producers** (done 2026-11-22: `EmissionHistory(regions=...)`, the
  generated kernel's `_REGIONS`): each producer program writes its spikes into its own fixed region of the run,
  and its count -- no atomics placing them; the stream is the regions in program order. Measured for every
  producer first: PD14 21.0 -> 22.6 us a round on the 4090 (the consumer's per-program counts -- one more dependent
  load per e-group --, a unit table, a longer search), so a uniform producer keeps its one flat list (PD14 back
  at 21.1): its summation order stays irreproducible for now (TODO.md).
- **Sorted regions, non-uniform producers only** (made in the producer, locally):
  - from receive (D-3): a program's spikes come in arrival order per warp, the warps interleaved -- a per-slot
    emission buffer in LDS (Brunel: ~1 spike a program and slot), ranked by (e, node) at the slot's end and
    appended to the program's region: the region sorted;
  - from an update loop (a Poisson source): the program ranks its run's spikes before writing them;
  - bare, uniform emission (PD14): node order is the order -- nothing.
- **The consumer merges, for queues of non-uniform sources only**: a source's run in e order -- a counting sort by
  emission bin (O(n), LDS histograms), then a rank within each bin by (e, node) (Brunel ~70 spikes per 0.1 ms
  bin); the total key makes it deterministic whatever the pieces' order. At large N, the regions' sortedness lets
  the bins merge sorted pieces instead of ranking pairwise. Slots and uniform sources take the stream as it comes.

## Steps (to plan in detail)

1. The layout choice per population, queues for homogeneous connections (and the network's default slot width
   out of it); the queue structure in the ring's arenas, cursors, freeing.
2. Deterministic histories (per-program regions; PD14's cost measured first), sorted regions for non-uniform
   producers, order-preserving appends.
3. Queue delivery: the k-way merge up to the run's end; gating and scheduling from the queues' heads.
4. One pull for every source; the side runs and the general pull removed (removed 2026-11-28; the slotted ring's
   pull for non-uniform sources still to come).
5. Brunel against its numbers (rates, CV, the reference), speed on the 780M and the 4090; PD14 unchanged
   (speed, accuracy), its summation order now reproducible.

## One delivery: records, cells, owner lists (2026-12-01)

The slotted ring and the queues share their storage already and differ in their records' last word and in
everything after: two pulls, two appends, two stagings, two walks (fused.py: ~380 statements slotted-only,
~400 queues-only). They merge around one interface.

**A record is a virtual block of links** sharing an emission time and a source: four words, (e, first link,
(connection << 24) | source, n links) -- the links contiguous in the connection's topology (a segment: a spike's
links into one group, one delay bucket), delivery loading what each link needs by its index (target, weight,
later any per-link attr). A single link is n = 1; a record may carry its target instead of n (one link, its
target decoded at append: today's slotted record), so delivery skips the target's load.

**A cell is an ordered list of records** in the group's arena (block table, count; a queue's head): a slot's cell
or a connection's queue -- the arena, its blocks, free stack and sizing the same for both.

**Delivery takes records**, in three layers:

1. *A record source*: records in delivery order, each with its time, a batch at a time -- a slot: its cell in
   order, every record at the slot's time (T_A e + T_C k + T_B); queues: the connections' cells merged by
   arrival (e + D_c). The only place the two layouts differ.
2. *Expansion*: a record into its links (`_unpack`).
3. *The walk*, over owner lists: every link to its target's OWNER (owner(t) = t >> log2 OW), a stable partition
   of the batch's links by owner; then the owners' lists walked in lockstep -- step s, every neuron reads entry s
   of its owner's list, hit where the entry's target is that neuron. OW (a constexpr) spans the walks there are:
   OW = 1 a neuron's inbox (the batch walk: G links a receive; the partition counts G owners); OW = SPT the
   neurons one thread holds; OW = NPW a warp's list (the per-warp walk: an entry read by the whole warp, a
   broadcast; one link a warp a step; the partition a one-hot over the warps). Past OW = 1 an entry carries its
   target. A neuron's inputs at one time: OW = 1 receives them one by one, then sends once (D-2); OW > 1 receives
   and sends per entry.

**The pull side**: a segment per (spike, group, delay bucket) -- a queue population one bucket per connection --
appended to its cell (a queue: its connection's; a slot: its arrival's slot) at the cell's tail + its rank
among the tile's segments for that cell (a scan in stream order: reproducible), blocks off the free stack as
cells fill, a stop where they run out. Queues need their cells in e order (the stream sorted: `_qrank`); slots
take the stream as it comes.

Steps, each measured on PD14 and Brunel:

1. Delivery through the interface: one walk over owner lists (OW per population), the slotted delivery a record
   source (its records as they are: one link, its target in the record). `_stage_records`, `_walk`, the rows
   layout go. Done 2026-12-01 (4090, one instance): the partition is a stable counting sort by owner -- a
   link's place its list's start + its RANK, its owner's earlier links in the batch (reproducible: no
   completion order) -- in two forms by the owners' number: few (<= 16, a warp's lists) a one-pass one-hot
   rank in registers, the lists interleaved in blocks of U (a place needs no other owner's count), the steps
   reading U entries of a thread's owner at once (the per-warp walk's reads); many (inboxes) counts, a scan,
   a pairwise rank per chunk. Records of one link skip the batch's offsets, slots with T_A = 0 the time words.
   PD14 (slots, OW a warp's) 21.0 us GPU a round against 20.7 before (the generic walk first: 30.6; the
   one-pass rank 24.7; the U-wide reads 21.0); Brunel (queues, inboxes) unchanged, 473 / 753 us (10k / 50k).
2. Segment records in slots: one record per (spike, bucket), targets loaded at delivery (PD14: 1.59 links a
   segment -- ~37% fewer records). Done 2026-12-01 (4090, one instance): the slotted append claims a position
   per segment, its record the queues' (e, source word, first link, links) -- the per-link target loads and
   `_link_record` gone from the pull; delivery's batches whole records up to QL - 32 links (a neuron's inputs
   at one time in one batch, D-2), a longer record split (before: cut). PD14 20.1 us GPU a round against
   21.0 (steady windows of the volley run 19.8 against 20.7; 40.2 us a round overall against 45.4), its rings
   0.73 B a link at the end against 0.95; Brunel unchanged (476-483 / 738 us, 10k / 50k).
3. One append (a scan per cell, blocks inline, a stop): `_append_links`, `_arena_fixup`, the
   overflow log go; slots reproducible. Done 2026-12-01 (4090, one instance): a segment's position its slot's
   tail + its rank among the tile's segments for that slot -- a stable rank, `_rank_equal`: within a warp by
   comparing the warp's 32 keys (one row a thread, a vectorized read), across warps by counts per (warp, key)
   -- the slots' tails and blocks in LDS, a slot's new blocks off the free stack as it fills (a tile with none
   to take skips that), a stop where they run out; an append per 128 spikes (its spikes decoded into LDS
   tables first). Gone with the log: `CNT_BITS`, `MAX_BLOCKS` (a run's capacity its arena), the sizer's log,
   the status's records logged (its word the slots' need alone). First tries: a one-hot over the slots (PD14's
   ~60: 139 us a round), comparing all 128 lanes pairwise (23.7 us: 128 shared-memory reads a lane). PD14
   19.8 us GPU a round against 20.0; the rank shared with the inboxes' partition (_place): Brunel 391 / 606 us
   (10k / 50k) against 484 / 741.
4. One pull (one spike stream, sorted for queues only): `_pull`, `_spike_block` go; non-uniform sources into
   slots. Revised 2026-12-01: as planned, the slotted pull would take on the queue pull's run-by-run work (~15
   block-wide reductions a run picking its values; PD14 ~9 fresh runs a program and round, against a ~7 us
   pull) -- and the queue pull's sort can't go into the slotted stream (a non-uniform run is G separately
   sorted regions). The step is instead: a source run sorted ONCE (below) -- the queue source then streams
   runs in order as the slotted one does, and the pulls merge.

Behaviour that changes: a slotted population's per-delivery send runs per owner entry (OW > 1) or once per
neuron and time (OW = 1) -- a slot's links share one time; spikes inside delivery work on slots again.

**Tried and dropped: delivery record by record** (2026-12-01, Brunel 10k on the 4090). Each record's links in
parallel, one a lane -- a record's targets distinct (a multapse's links adjacent: sub-steps by their place in
it) -- the neurons' state in LDS, no partition at all. Exact (a commanded consumer: every link, every weight),
but the walk 617-627 us a program against the inboxes' 373-416 (rounds ~1.6x): ~950 records a program, each
~0.66 us (~1700 cycles), the same with every lookup batched over the whole batch first (record, place, time,
multapse ranks) -- what's left per record is synchronizing the program: a block-wide reduction for its loop
bounds, another in the delivered spikes' count (`_emit_delivered`), a barrier after the state's write-back,
four warps waiting on ~25 busy lanes. Per batch, the inboxes pay that once for up to QL links. It would need
records walked without a block barrier (a warp each, with an order between warps sharing targets; or a warp a
program). Also learned there: multapses racing within a record don't just lose an input -- a neuron spiked in
one lane's copy and not reset in another's fires again at the next record (Brunel ran away to ~1/t_ref).

## A source run sorted once (2026-12-01, a design)

**Why.** A queue consumer needs each connection's records in arrival order, so every program of every consumer
sorts every fresh run of a non-uniform source by (e, node) -- the run's G sorted regions merged by a time
histogram, chunks of whole bins, a pairwise rank per chunk (`_pull_queues`, `_qrank`; bursts by merge path,
`_qmerge_path`). Brunel 50k on the 4090 (trace, 2026-11-30): ~130 us of a program's ~550 us its pull, ~70 of
them the rank, in all 197 E and I programs alike -- the same sort, every program. Done once per run instead: the queue pull
streams the run as it stands, as the slotted pull streams a uniform run; the histogram, the rank, the merge
path and the per-run picking go (`_qrank`, `_qmerge_path`, `_qbound`, `_qbefore`, `_qspike`, `_qbin`, most of
`_pull_queues`: ~150 statements); a slotted ring takes non-uniform sources (their sorted list a flat list like
a uniform one's); the two pulls become one stream with a cell per connection or per slot (step 4).

**Who.** No program waits on another (above: PD14's latency can't spare it), and a run's spikes are complete
only once its last program has emitted. So: **the run's last program merges it**, right after its own
emission. Each producer program, once its region is written and sorted (`_sort_region`), increments the run's
done count -- an atomic in its slot's header (a pad word; acquire-release at GPU scope: every region written
before it is visible to the program that reads the count back) -- and the program that brings it to G merges
all G regions into the slot's MERGED list. Nothing else changes for the others: one atomic each.

**The merge** (one program, the run's spikes N; Brunel 50k: ~1,400-1,500 spikes a round over E, I and P
together -- each population's run merged by its own last program, in parallel): the regions' counts and their starts (a scan over G); a histogram of the N
spikes over fine time bins in LDS (B ~1024 over [earliest e, window end]: ~1 spike a bin at these rates); a scan
over the bins; each spike its bin's start + its rank within its bin by (e, node) -- the bin's members a few,
compared pairwise in LDS -- its node and e stored at that place in the merged list. Whole bins in chunks where N
exceeds LDS (as `_pull_queues` chunks now). Fine bins make the rank nearly free: the consumer's rank compares
within chunks of up to 512 spikes (QCH) because it has no room for fine bins per run and connection; one
program per run has. Estimate (to be measured): ~5-15 us for the largest run at 50k -- loads of N spikes, an
LDS histogram, ~N small ranks.

**Where it costs.** The merge extends the run's last program, and so a fused round's end: the round's tail
grows by the merge (one program per non-uniform population, running alongside each other). Against it, every
consumer program's pull loses the rank and the histogram (~70-90 us of ~130 at 50k), on the critical path of
every program. Net per round, estimated: Brunel 50k ~550 -> ~470-480 us; to be measured, the tail by the trace
(the last program's phases), the round by `brunel_run`.

**Layout.** Per history slot a merged list -- node and e, the run's cap (G R) -- next to the regions: the
history's spike storage doubles for non-uniform producers (Brunel 50k: E's cap one spike a neuron, 40k x 8 B
a slot, K slots: a few MiB). The slot's header: the done count (its pad word), cleared with the header when the slot is cleared ahead
(run r clears slot (r + 1) % K: `_emit_close`). A consumer reads the merged list and the header's count; it
reads no region and no region count. A uniform producer is unchanged: its flat list is its order (atomics:
not reproducible, TODO.md).

**Reruns and visibility.** A program counts only in its emission's close (`_emit_close`, after `_sort_region`)
-- a stopped program doesn't, and its rerun does (recovery reruns a run's unfinished programs only), so the
count reaches G exactly once, whatever the stops; the last program -- in a launch or its rerun -- merges.
Consumers read a run from the next round on (its tag; SPIKES.md above), after the round's kernels and any
reruns: the merged list complete.

**Risks, to measure first.** The tail: if the merge costs more than estimated, it lands on every round
(mitigation: B larger, the program's warps all on it; the merge could also start from the region sorts'
bins). The count's atomic and the merged list's visibility across programs (acquire-release; the merge's loads
after it). A producer whose last program is also a consumer program in the same fused round: the merge after
its own work, as any program's.

**Steps.** (a) The count and the merge, the merged list next to the regions; `_pull_queues` reading it (no
histogram, no rank) -- Brunel against now: the tail, the round. (b) The pulls merged: one stream over fresh
runs (flat or merged lists alike), a cell per slot or per connection, one append. (c) Non-uniform sources into
slots (the slotted pull's NotImplementedError gone).

**(a), done (2026-12-01, 4090).** `brunel_run --graph`, us a round, against before: 10k 397 -> 339, 50k 596 ->
495, 100k 1390 -> 1126. The trace (50k): the pull ~130 -> ~20 us a program; the merge ~5-14 us on the round's
tail, as estimated. 150 registers, 0 spills, 3 programs a multiprocessor as before. PD14 unchanged (GPU 19.8 us
a round): its sources are uniform, no merge.

**(b), done (2026-12-01, 4090).** One `_pull`: every fresh run (a flat list, or a merged one: the header's word
6 its count) one stream in (earliest e, pair) order -- one connection's runs never share an earliest e, so
this is (earliest e, connection, run id) order: a slot's run grows in e, a queue's records follow its
connection's runs. The order by the old e-group loop (a scan per distinct earliest e, the runs and spikes before
packed in one word; a uniform round has one group): a pairwise rank over the (connection, slot) pairs
instead took PD14 to 166 spills (MAX_CJ^2 compares) and 26.5 us. One append (`_append_segments`), its cell
the slot by e + the bucket's mean, or QUEUES the connection (the source word's upper byte). Queue-specific
only where it pays: the decode's block is the append's SPN spikes, a lane each (one dependent directory chain
per 128 spikes, not per 32: the directory 31 -> 12 us a round at 50k), and a queue tile is its spikes
themselves (a segment a spike at most: no search over the spikes' first segments). Removed: `_pull_queues`,
`_qappend`, `_links_of`, `_pull_headers`' TABLES. Brunel, `brunel_run --graph` against (a), two runs each:
10k 343/366 -> 353/347, 50k 518/499 -> 519/521, 100k 1137/1140 -> 1125/1144 (the pull ~21 -> ~31 us a
program at trace level 2: the general append's rank and grow check per tile; within noise in the round). PD14:
147 registers (from 156), 0 spills; GPU 20.3-20.4 us a round in every run, (a) 19.8-19.9 in most and
18.0-18.2 in some (bimodal, unexplained: the 18s came in sessions right after Brunel's timings, (b) at 20.3
there too). Isolated (trace_round,
level 2) the kernels' spans are the same at the trace's 1 us resolution; the pull's start (its "fresh runs"
phase, now with the e-group scan) +0.2-0.3 us a program.

**(c), done (2026-12-02).** With one pull and one walk, the slotted ring takes any sources: `connect`'s
NotImplementedError and the template's rejection of spikes inside delivery on slots (D-3) are gone. A slot's
records come in stream order -- a non-uniform run's spikes in (e, node) order, runs by earliest e -- not in e
order across runs; every record of a slot is delivered at the slot's time (D-1), so their order in it is never
seen as time (a receive that isn't commutative sees it, deterministically). The uniform contract (flag 2,
the watermark) checks uniform sources only -- a non-uniform pair's window bound is inf in the pull's table, its
spikes all taken, the watermark over uniform spikes alone. Tests: spikes inside delivery on slots (timed and
uniform sources, against a host reference at the slots' times), receive times never stepping back with timed
sources on slots; test_early_return[slotted] passes -- it expected every target past 10 in one run, but its
per-link delays (0.2, 0.3) spread the heavy inputs over two (now from the delays: round 2 or 3). Kernel cost:
none -- PD14 GPU 20.4/20.4 us a round against (b)'s 20.5/20.4, Brunel 10k 341 / 50k 530 against 374 / 527
(noise; Brunel's queues don't see the change).

**A time's inputs across batches (2026-12-02, a fix).** The per-time send (OW = 1, SEND1: a neuron's threshold
after all its inputs at one time, D-2 -- exact ties, BRUNEL.md) ran per batch: a time's records past a batch
-- a tied volley past a merge block (STREAM - 32 records; ties: the lower connection first, so E's records in one
block, I's in the next), or past a batch's links (QL - 32), or a slot's -- had the send run between them, on
the excitation alone. Brunel 60k (seed 0) ran from 12 Hz into every neuron firing every 3 ms at ~555 ms: one
volley of ~1460 E + 360 I spikes at one instant (~1800 records a group at one arrival); the time-driven
reference (tools/brunel_reference.py --shared, N 60000, dt 0.1) stays at 12 Hz for 1.5 s. Now a neuron's LAST
time in a batch waits (`_walk_batch`: pend, pend_t): sent at a later batch's start once the neuron's first input
there is at another time, or -- no input of it there -- that batch's last record is past it (records in time
order), joined by a first input at its time; the delivery's end sends the rest. Test:
test_a_queue_neuron_sends_once_its_inputs_at_one_time_are_in[over batches] (600 sources a connection, ~360
records a group at one time). Brunel 60k seed 0 stays at 10-14 Hz.

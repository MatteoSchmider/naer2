# Spikes: how they are stored, taken in and delivered

The design as it runs today. The code: `naer2/history.py`, `naer2/ring.py`, `naer2/transpiler/templates/fused.py`.

## Two layouts

Chosen per population from its incoming delays (`Population._queues`):

- **Queues** -- every incoming connection has one delay value: a queue per (group, connection) in emission order,
  which is its arrival order. Delivery merges the queues by arrival (e + D_c) up to the run's end. Exact, no slots.
  Connections with the same delay don't share a queue: two sources interleave.
- **Slots** -- any per-link delays: a ring of slots, every link of a slot received at the slot's time (its center or
  end, `slot_time`). Its records are in stream order, not in e order; since all share one time, that is never seen
  as time (a receive that isn't commutative sees it, the same way every run).

## A source run sorted once

No program ever waits on another: PD14's kernel latency can't spare it.

- Each producer program writes its spikes into its own region of the run, and its count.
- At its close it counts itself done (one atomic, acquire-release at GPU scope). The program that completes the count
  merges the run into the slot's merged list, by (e, node) (`_merge_run`: a histogram over fine time bins, then a rank
  within each bin). A uniform run (every spike at the window's start) only needs its regions concatenated
  (`_concat_run`).
- A stopped program doesn't count, its rerun does: the count completes exactly once.
- Consumers read a run from the next round on, so its merged list is complete.

The order is therefore the same whatever the programs' timing, and the sort is paid once per run, not by every
consumer program. Its price is on the round's tail: the last program's merge (~5-14 us for Brunel 50k on the 4090,
2026-12-01).

## The pull

One pull for every source (`_pull`): all fresh runs as one stream in (earliest e, connection, run id) order, 128
spikes at a time. Each spike's segments into the group are appended as records to their cells (`_append_segments`): a
queue's cell is its connection's, a slot's its arrival's. A position is the cell's tail + the segment's rank among
the tile's segments for that cell, in stream order. Blocks come off the group's free stack as cells fill; where none
is left the run stops without committing anything, and the host resizes the ring and reruns it.

A uniform source has a contract (flag 2): none of its spikes is below the group's watermark or past its run's window.

## One delivery: records, cells, owner lists

**A record is a segment**, a spike's links into one group with one delay bucket: (e, connection << 24 | source, first
link, number of links). The links are contiguous in the topology; delivery loads targets and attrs by link index.

**A cell is an ordered list of records** in the group's arena of blocks -- a slot's, or a connection's queue. Arena,
free stack and sizing are the same for both.

**Delivery** has three layers:

1. *A record source*, the only place the layouts differ: a slot's records in order (`_slot_records`), or the queues
   merged by arrival (`_merge_segments`).
2. *Expansion* of a batch of records into links.
3. *The walk over owner lists* (`_walk_batch`): each link goes to its target's owner (t // OW), a stable partition of
   the batch; then every neuron reads its owner's next entry, step by step, and receives where the entry's target is
   itself.
   - OW = 1, a neuron's inbox (queues): counted, then placed. Each warp walks its own quarter of the batch, carrying
     its current record from link to link. A neuron receives its inputs at one time one by one, then sends once.
   - OW = a warp's neurons (slots): few owners, one pass, the lists interleaved. Receives and sends per entry.

**A time's inputs can span batches** (a tied volley longer than a batch). A neuron's send for its last time in a batch
therefore waits (`pend`, `pend_t`) until a later batch, or the delivery's end, shows that time complete. Without it
Brunel 60k ran away: the threshold was checked on the excitation alone.

## Tried and dropped: delivery record by record

Each record's links in parallel, one a lane, no partition (2026-12-01): ~1.6x slower rounds on Brunel 10k. Each record
costs the whole program a synchronization (loop bounds, the state's write-back) with only ~25 lanes busy; the inboxes
pay that once per batch. It would need records walked without a block-wide barrier.

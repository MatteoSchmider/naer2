"""naer2/ring.py's host side: the layout constraints a Ring enforces."""

import pytest
import torch

from naer2.ring import H_KEEP, Ring, default_log_cap


def test_blocks_are_multiples_of_4_and_an_arena_one_block_at_least():
    with pytest.raises(ValueError, match="multiple of 4"):
        Ring(1, 8, 0.1, "cpu", arena=(6, 40))
    with pytest.raises(ValueError, match="at least one block"):
        Ring(3, 8, 0.1, "cpu", arena=(4, 0))


def test_cells_and_flags_start_empty():
    ring = Ring(3, 8, 0.1, "cpu", arena=(4, 18))
    assert ring.cell(2, 9) == 2 * 8 + 1
    assert ring.run_count.numel() == ring.head.numel() == 24
    assert not ring.run_count.any() and not ring.head.any()
    assert ring.flags.tolist() == [0] * 4
    ring.check()


def test_every_run_starts_without_blocks_and_keep_at_0():
    """No run holds a block at first (every block on its group's free stack: the sizer settles what a delivered
    slot keeps, Ring.keep, from 0); a run can take the whole arena. set_keep: the header's word, the kernels'."""
    ring = Ring(3, 8, 0.1, "cpu", arena=(4, 18))
    assert ring.run_cap == ring.arena == 18 * 4
    assert bool((ring.table == -1).all()) and ring.nblk.tolist() == [0] * 24
    assert ring.top.tolist() == [18] * 3 and ring.stack[1].tolist() == list(range(18))
    assert ring.keep == 0 and int(ring.header[H_KEEP]) == 0
    ring.set_keep(2)
    assert (ring.keep, int(ring.header[H_KEEP]), int(ring.buf[H_KEEP])) == (2, 2, 2)
    ring.resize(n_blocks=24)
    assert int(ring.header[H_KEEP]) == 2  # (a new buffer: the header keeps it)


def _ring_in_use():
    """Two groups of 3 slots, 4-record blocks, 8 per group: every cell holds two blocks (slot s: ids 2s, 2s + 1),
    cells 0 and 1 a third (ids 7 and 6: group 0 uses every block), cell 4 one (id 6); records random, counts
    within what they hold."""
    torch.manual_seed(1)
    ring = Ring(2, 3, 0.1, "cpu", arena=(4, 8))
    ring._records.copy_(torch.randint(0, 1000, ring._records.shape, dtype=torch.int32))
    ring.table[:, :2] = torch.arange(6, dtype=torch.int32).view(3, 2).repeat(2, 1)
    ring.nblk.fill_(2)
    ring.table[0, 2], ring.table[1, 2], ring.table[4, 2] = 7, 6, 6
    ring.nblk[0], ring.nblk[1], ring.nblk[4] = 3, 3, 3
    ring.run_count.copy_(torch.tensor([10, 9, 8, 0, 12, 3], dtype=torch.int32))
    ring.top[0] = 0  # group 0: every block in use
    ring.stack[1, :1], ring.top[1] = torch.tensor([7], dtype=torch.int32), 1  # group 1: 7 free
    return ring


def _runs(ring):
    """Every run's records, through the view (its first count per cell)."""
    runs = [f.view(6, -1) for f in ring.runs]
    return [[f[c, :int(ring.run_count[c])].tolist() for f in runs] for c in range(6)]


def _free_stacks_are_the_unused_ids(ring):
    for grp in range(ring.n_groups):
        cells = range(grp * ring.n_slots, (grp + 1) * ring.n_slots)
        used = {int(ring.table[c, i]) for c in cells for i in range(int(ring.nblk[c]))}
        free = ring.stack[grp, :int(ring.top[grp])].tolist()
        assert sorted(free) == sorted(set(range(ring.n_blocks)) - used) and len(set(free)) == len(free)


@pytest.mark.parametrize("n_blocks", [16, 9], ids=["grow", "shrink"])
def test_resizing_keeps_every_run(n_blocks):
    """Growing or shrinking the arenas (and the logs) keeps every run's records where its table points, the
    reserve in place, the free stacks exactly the unused ids."""
    ring = _ring_in_use()
    before = _runs(ring)
    nblk, top_used = ring.nblk.clone(), [8 - int(t) for t in ring.top]
    table = ring.table.clone()
    ring.resize(n_blocks=n_blocks, log_cap=6)
    if n_blocks > 8:  # growing: every block keeps its id
        assert torch.equal(ring.table[:, :8], table) and bool((ring.table[:, 8:] == -1).all())
    assert (ring.n_blocks, ring.log_cap, ring.arena) == (n_blocks, 6, 4 * n_blocks)
    assert _runs(ring) == before
    assert torch.equal(ring.nblk, nblk) and int(ring.lost[0]) == 0 and int(ring.flags[0]) == 0
    assert ring.table[:, :2].flatten().tolist() == list(range(6)) * 2  # (renumbered in order: as they were)
    assert [n_blocks - int(t) for t in ring.top] == top_used
    _free_stacks_are_the_unused_ids(ring)
    assert len(ring.log_rec) == len(ring.log_tag) == 2 * 6  # (per group)


def test_the_kernels_header_follows_the_buffer_through_resizes():
    """What the kernels take (Ring.header) is one tensor for the ring's life -- a captured window holds its
    address -- holding the current buffer's region addresses and sizes: the offsets at the buffer's start, as
    addresses, through a growth and a shrink."""
    ring = _ring_in_use()
    header = ring.header
    for n_blocks in (16, 9):
        version = ring.version
        ring.resize(n_blocks=n_blocks, log_cap=6)
        assert ring.header is header and ring.version == version + 1
        offsets, base = ring.buf[:15].tolist(), ring.buf.data_ptr()
        assert header[:11].tolist() == [base + 4 * o for o in offsets[:11]]
        assert header[11:15].tolist() == offsets[11:15] == [offsets[11], 6, ring.run_cap, n_blocks]
        assert int(header[0]) == ring._records.data_ptr() and int(header[10]) == ring.nblk.data_ptr()


def test_shrinking_below_the_blocks_in_use_is_flagged():
    ring = _ring_in_use()
    ring.resize(n_blocks=7)  # group 0 uses 8 blocks
    assert int(ring.lost[0]) == 1 and int(ring.flags[0]) == 1
    assert int(ring.table[0, 2]) == -1 or int(ring.table[1, 2]) == -1  # one of its past-reserve blocks


def test_the_header_holds_every_region_s_offset():
    """_ring reads the layout from the buffer's header: it must name exactly where Ring's own views are."""
    ring = Ring(3, 8, 0.1, "cpu", arena=(4, 40))
    h = ring.buf[:32].tolist()
    at = lambda t: t.storage_offset()
    assert h[0] == at(ring._records) and h[0] % 4 == 0  # records on 16-byte boundaries
    assert (h[1], h[2], h[3], h[4]) == (at(ring.run_count), at(ring.head), at(ring.flags), at(ring.lost))
    assert (h[5], h[6]) == (at(ring.stats), at(ring.done))
    assert (h[7], h[8], h[9], h[10]) == (at(ring.table), at(ring.stack), at(ring.top), at(ring.nblk))
    assert at(ring.status) == h[3] and len(ring.status) == 4 + 1 + 2 * 3 + 3  # flags, lost, stats, groups done
    assert h[11] == (at(ring.log_rec) - h[0]) // 4 and at(ring.log_rec) % 4 == 0
    assert h[12] == default_log_cap(4, 40, 8) and len(ring.log_rec) == 3 * h[12]
    assert (h[13], h[14]) == (ring.run_cap, 40)


def test_a_queue_shrunk_below_its_blocks_in_use_keeps_no_holes():
    """A queue ring (one cell a connection, consumed from its head): a shrink that drops a block in use takes it
    out of its queue's table -- no -1 left among the blocks it holds, here a hole in the middle --, the head and
    tail moved down past it, the records kept in queue order; the free stacks exactly the ids no table holds;
    lost flagged."""
    torch.manual_seed(2)
    ring = Ring(2, 3, 0.1, "cpu", arena=(4, 8), queues=True)  # (reserve: ids 0..5 per group)
    ring._records.copy_(torch.randint(0, 1000, ring._records.shape, dtype=torch.int32))
    tables = {0: [0, 7, 1, 6], 1: [2, 3], 2: [4, 5], 3: [0, 1], 4: [2, 3], 5: [4, 5]}
    counts = {0: (2, 14), 1: (0, 5), 2: (0, 8), 3: (1, 6), 4: (0, 0), 5: (0, 3)}  # (head, tail)
    for c, t in tables.items():
        ring.table[c] = -1
        ring.table[c, :len(t)] = torch.tensor(t, dtype=torch.int32)
        ring.nblk[c] = len(t)
        ring.head[c], ring.run_count[c] = counts[c]
    ring.top[0] = 0  # group 0: every block in use
    ring.stack[1, :2], ring.top[1] = torch.tensor([6, 7], dtype=torch.int32), 2
    queue = lambda pos: [f.view(6, -1)[0, pos].tolist() for f in ring.runs]
    before = queue(list(range(2, 4)) + list(range(8, 14)))  # cell 0's records outside its block 7 (4..7)
    ring.resize(n_blocks=7)  # group 0's block 7 (cell 0's second: positions 4..7) doesn't fit
    assert int(ring.lost[0]) == 1 and int(ring.flags[0]) == 1
    assert ring.nblk.tolist() == [3, 2, 2, 2, 2, 2]
    assert ring.table[0, :3].tolist() == [0, 1, 6]
    assert (int(ring.head[0]), int(ring.run_count[0])) == (2, 10)
    assert queue(list(range(2, 10))) == before
    for c in range(6):
        assert bool((ring.table[c, :int(ring.nblk[c])] >= 0).all())
    _free_stacks_are_the_unused_ids(ring)

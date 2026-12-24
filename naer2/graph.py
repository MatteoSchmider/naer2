"""
Captured windows: a planned window's launches (Network.plan -> naer2/schedule.py) recorded once as device
graphs and replayed for every window of the same shape -- which populations run in which round, gated or not
-- the runs' own values (run ids, rounds, slots, windows) in entries the kernels read, written before the
window's first replay. torch.cuda.CUDAGraph: CUDA graphs on NVIDIA, HIP graphs on ROCm; Triton launches on the
current stream, so stream capture records them (the populations' streams joined through the round's events:
one graph branch per population, a round's runs concurrent).

  WindowGraph(executor, schedule)   two capture turns of the window shape, each with its own entry buffer and
                                    status buffer (at the addresses its graphs hold)
  .replay(schedule)                 the next turn's: the schedule's entries into its buffer (one copy from
                                    pinned staging, on the replay's stream: after the previous replay), then the
                                    whole window's graph
  .replay(schedule, (m0, m1))       rounds m0 .. m1 - 1 alone (Executor.advance: a window run in pieces, in
                                    order) -- the first piece (m0 0) writes the entries, the others go on in
                                    the same turn

A turn's entries are one buffer: row 0 the window's round counter (word 0), then each runtime's entries in a
region of its own. A piece is a run of blocks, each a graph captured once per turn the first time a piece
needs it:

  counted   (a window whose every round runs the same runtimes, gated alike: PD14's, Brunel's) a block of 2^j
            rounds wherever the window stands -- its kernels' entries the counter's rows on (fused.py
            _entry_index: sched_i < 0), the counter advanced by 2^j after them. A piece of r rounds is r's binary
            digits, largest first: at most log2(n) + 1 blocks, 2 (log2(n) + 1) graphs in all.
  aligned   (any other window) a block of 2^j rounds at a multiple of 2^j, its entries' indices fixed: a
            piece [m0, m1) a run of at most 2 log2(n) (cover), up to 2n - 1 graphs a turn.

The runs' statuses (fused.py: _run_status) go into one device buffer per turn, every run its own 4 n_groups
words in launch order (its entry's word 7: its offset), copied into pinned host memory where the host judges
them -- the whole window's graph copies them all as its last node, a piece's are copied after its blocks (one
copy: a piece's runs are contiguous). Not stored straight into host memory by every program as a direct run's
are: on NVIDIA a kernel finishing with host-bound stores outstanding stalls the kernels still running for
~15-20 us (PD14 on the 4090, a round's GPU time 65 -> 33 us; tools/pd14_graph_gpu.py --slowest,
--status-device).

A run too large for its ring stops (and every run after it), and is rerun once its piece is judged -- round
by round as the window launched them (a fused round's kernel), from the window's entries (their indices
absolute), the ring grown; the captured window stays valid (its kernels reach the ring through its header,
which never moves: Ring.header). A window is judged before the window after next starts
(Ledger.judge_windows): the two turns' buffers alternate, a window's are its own until then.
"""

import gc
import itertools

import numpy as np
import torch

from .schedule import RUN_WORDS
from .sim.ledger import Extent, WindowPart
from .sim.recovery import Window

_SERIAL = itertools.count(1)  # (a window's: its pieces' parts judged as one window, Ledger.judge_windows)


def cover(m0: int, m1: int, n: int) -> list:
    """Rounds [m0, m1) of an n-round window as aligned blocks (start, size): the whole window one block, else
    from each position the largest power of two it is a multiple of that still fits -- at most 2 log2(n)."""
    if (m0, m1) == (0, n):
        return [(0, n)]
    out, p = [], m0
    while p < m1:
        s = p & -p if p else 1 << (m1 - p).bit_length()
        while p + s > m1:
            s >>= 1
        out.append((p, s))
        p += s
    return out


def digits(m0: int, m1: int, n: int) -> list:
    """Rounds [m0, m1) of an n-round window as counted blocks (start, size): the whole window one block, else
    m1 - m0's binary digits, largest first."""
    if (m0, m1) == (0, n):
        return [(0, n)]
    out, p, r = [], m0, m1 - m0
    while r:
        s = 1 << (r.bit_length() - 1)
        out.append((p, s))
        p, r = p + s, r - s
    return out


class WindowGraph:
    """Two capture turns of one window shape, each with its own entry and status buffers and its own graphs,
    a window per turn, in turn: a window's entries stay as they were until the window after next (its statuses
    judged by then -- a stopped run's rerun reads them)."""

    def __init__(self, executor, schedule, barrier: bool = False, fused=None):
        """barrier: a tiny kernel on the capture stream between rounds -- every round's kernels before it,
        every next round's kernels after it (9 + 9 edges a round, not 9 x 9: what a graph is instantiated
        from, its edges -- torch has no empty node to stand in). fused: the FusedRounds (naer2/fusion.py) --
        a round whose runs are exactly one part's: one kernel on the capture stream (no fork, no join, no
        barrier needed); else one kernel per part it runs whole, the other runs their own, joined."""
        device = executor.device
        self._executor, self._fused, self._barrier = executor, fused, barrier
        # (a stopped run's rerun: round by round, as the capture launched them -- Recovery._recover)
        self._launch_round = lambda runs: executor.launch_round(runs, fused, bookkeeping=False)
        self._bar = torch.zeros(1, dtype=torch.int32, device=device) if barrier else None
        self.addresses = {key: self._addresses(rt) for key, rt in schedule.runtimes.items()}
        self._rts = schedule.runtimes
        recovery = next(iter(schedule.runtimes.values())).recovery  # (the device's: one stop word)
        self._ctl, self._ctl_host = recovery.ctl, recovery.ctl_host
        self._launches = [[(pop._runtime, i, run_id) for pop, i, run_id in runs] for runs in schedule.launches]
        self.n = n = len(schedule.launches)
        # counted: every round the same runs (runtimes, gated), each runtime's entry i in round i
        shapes = {tuple((id(rt), int(schedule.rows[id(rt)][i, 6])) for rt, i, _ in runs) for runs in self._launches}
        self.counted = len(shapes) == 1 and all(i == r for r, runs in enumerate(self._launches) for _, i, _ in runs)
        # the entry buffer's layout: row 0 the counter, then each runtime's region (its entries from row
        # self._row[key])
        self._row, row = {}, 1
        for key, rows in schedule.rows.items():
            self._row[key], row = row, row + len(rows)
        # the status buffer's layout: every run its 4 n_groups words, in launch order; per round its first word
        # (rounds a .. b - 1's: words lo[a] .. lo[b]); per runtime its entries' offsets, and how many of its
        # entries come before each round (a piece's runs of it: entries cum[m0] .. cum[m1])
        self._offsets = {key: np.zeros(len(rows), dtype=np.int32) for key, rows in schedule.rows.items()}
        self._cum = {key: np.zeros(n + 1, dtype=np.int64) for key in schedule.rows}
        self._lo = np.zeros(n + 1, dtype=np.int64)
        word = 0
        for r, runs in enumerate(schedule.launches):
            self._lo[r] = word
            for pop, i, _run_id in runs:
                key = id(pop._runtime)
                self._offsets[key][i] = word
                word += 4 * self._rts[key].n_groups
            for key, c in self._cum.items():
                c[r + 1] = c[r]
            for pop, _i, _run_id in runs:
                self._cum[id(pop._runtime)][r + 1] += 1
        self._lo[n] = word
        # (per runtime, each entry's status words: what its parts gather on the host, WindowPart.status_host)
        self._words = {key: off[:, None].astype(np.int64) + np.arange(4 * self._rts[key].n_groups)
                       for key, off in self._offsets.items()}
        self.buffers, self.staging, self.status, self.status_host = [], [], [], []
        for _ in range(2):
            self.buffers.append(torch.zeros(row, RUN_WORDS, dtype=torch.int32, device=device))
            self.staging.append(torch.zeros(row, RUN_WORDS, dtype=torch.int32).pin_memory())
            self.status.append(torch.zeros(max(word, 1), dtype=torch.int32, device=device))
            self.status_host.append(torch.zeros(max(word, 1), dtype=torch.int32).pin_memory())
        self._host_np = [h.numpy() for h in self.status_host]
        self.graphs = [{}, {}]  # per turn: (first round or None: counted, rounds) -> CUDAGraph
        self.blocks_captured = 0
        self._pool = torch.cuda.graph_pool_handle()  # (one pool for every block: none allocates)
        self._stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        for part in fused.parts if fused is not None else ():  # (each fused kernel compiled before any capture,
            # not inside one: from a round that runs it)
            runs = next((r for r in self._launches if part in fused.split([rt for rt, _, _ in r])[0]), None)
            if runs is not None:
                by_rt = {id(rt): (self._row[id(rt)] + i, run_id) for rt, i, run_id in runs}
                part.ensure_compiled([rt.entry_params(self.buffers[0], *by_rt[id(rt)], status=self.status[0])
                                      for rt in part.runtimes])
        for turn in range(2):
            self._block(turn, 0, n)
        self._turn = 1  # (the turn of the window last started: the next window's is 0)
        self._serial, self._extent = None, None
        self.done = [torch.cuda.Event(), torch.cuda.Event()]  # (past each turn's whole-window replay)

    def _block(self, turn: int, a: int, s: int):
        """Turn turn's graph of s rounds from a (the whole window: its own; else counted: any a, aligned: a
        multiple of s), captured the first time it is asked for: their runs (Executor.launch_round, the launches
        alone: a fused round one kernel, else each population's on its stream, joined -- the barrier kernel
        between rounds), then the whole window's statuses' copy to the host, or a counted block's advance of the
        counter."""
        whole = (a, s) == (0, self.n)
        counted = self.counted and not whole
        key = (None if counted else a, s)
        graph = self.graphs[turn].get(key)
        if graph is not None:
            return graph
        graph = self.graphs[turn][key] = torch.cuda.CUDAGraph()
        buffer, status = self.buffers[turn], self.status[turn]
        first = 0 if counted else a
        collecting = gc.isenabled()
        gc.disable()  # (no garbage collection mid-capture: it may free CUDA objects -- a graph, a stream)
        main, stream = torch.cuda.current_stream(), self._stream
        stream.wait_stream(main)
        try:
            with torch.cuda.stream(stream):
                graph.capture_begin(pool=self._pool)
                try:
                    if self._barrier:  # (one root node: the first round's kernels after it, as every later round's)
                        self._bar.add_(1)
                    for j, runs in enumerate(self._launches[first:first + s]):
                        # (an entry's index: its row -- counted, -(its row from the counter): _entry_index)
                        self._executor.launch_round(
                            [(rt, rt.entry_params(buffer, -(self._row[id(rt)] + j) if counted else
                                                  self._row[id(rt)] + i, run_id, status=status))
                             for rt, i, run_id in runs], self._fused, bookkeeping=False)
                        if self._barrier:
                            self._bar.add_(1)
                    # (after every run: the round's join, or the last barrier) -- the stop word to the host, for it
                    # to notice a stop without a sync (Recovery.stopped)
                    self._ctl_host.copy_(self._ctl, non_blocking=True)
                    if counted:
                        buffer[0, :1].add_(s)
                    elif whole:
                        self.status_host[turn].copy_(status, non_blocking=True)
                finally:
                    graph.capture_end()
        finally:
            main.wait_stream(stream)
            if collecting:
                gc.enable()
        self.blocks_captured += 1
        return graph

    @staticmethod
    def _addresses(rt) -> tuple:
        """What the graph holds of a runtime by address: its ring's header (Ring.header: the ring's for its life,
        whatever its resizes) and its state tensors (a state tensor replaced between windows: a new capture)."""
        return (rt.ring.header.data_ptr(),) + tuple(t.data_ptr() for t in rt.state.values())

    def valid(self, schedule) -> bool:
        """Whether the captured graphs still fit: every runtime's ring and state where it was captured."""
        return all(self._addresses(rt) == self.addresses.get(key) for key, rt in schedule.runtimes.items())

    def replay(self, schedule, rounds: tuple | None = None) -> None:
        """The window replayed -- or rounds (m0, m1) of it alone (Executor.advance: a window run in pieces, in
        order, from m0 0): the first piece takes the next turn and writes the window's entries (the counter 0),
        every piece launches its blocks (digits: counted, else cover) and leaves its runs pending -- a
        runtime's runs of a round range are a range of its entries (the window's launch order)."""
        m0, m1 = rounds if rounds is not None else (0, self.n)
        if m0 == 0:  # (a window starts: the next turn, its entries -- the copy on the replay's stream: after
            # the last replay)
            self._turn ^= 1
            self._serial = next(_SERIAL)
            turn = self._turn
            stage = self.staging[turn].numpy()
            stage[0] = 0  # (the counter)
            for key, rows in schedule.rows.items():
                region = stage[self._row[key]:self._row[key] + len(rows)]
                np.copyto(region, rows)
                region[:, 7] = self._offsets[key]  # (each run's status: its offset)
            self.buffers[turn].copy_(self.staging[turn], non_blocking=True)
        turn = self._turn
        whole = (m0, m1) == (0, self.n)
        if m0 == 0 or self._extent is None or self._extent.sealed:
            self._pending(schedule, turn, m0)
        for a, s in (digits if self.counted else cover)(m0, m1, self.n):
            self._block(turn, a, s).replay()
        extent = self._extent
        extent.m = m1  # (every part of the extent on to m1)
        if whole:  # (its graph copied the statuses: the turn's event past it -- the turn's window judged before
            extent.done = self.done[turn]  # the turn replays again: the event free)
            extent.done.record()
        elif m1 == self.n:  # (the window's last piece: the extent's statuses to the host)
            extent.flush()

    def _pending(self, schedule, turn: int, m0: int) -> None:
        """A new extent from round m0 (a window's start, or a piece after its extent was sealed): per runtime a
        part of its runs from m0 on (the extent's), pending, judged together -- one journal entry for a rerun
        (the entries' indices absolute; the rounds the extent reached). Its flush: the statuses of its rounds
        copied to the host (one copy: contiguous), an event past the copy -- once."""
        def flush():
            if extent.done is None:
                lo, hi = int(self._lo[m0]), int(self._lo[extent.m])
                self.status_host[turn][lo:hi].copy_(self.status[turn][lo:hi], non_blocking=True)
                extent.done = torch.cuda.Event()
                extent.done.record()

        extent = self._extent = Extent(m0, flush)
        window = Window(lambda: [[(pop._runtime, self._row[id(pop._runtime)] + i, run_id) for pop, i, run_id in runs]
                                 for runs in schedule.launches[m0:extent.m]], self._launch_round)
        status, host = self.status[turn], self._host_np[turn]
        for key, rt in self._rts.items():
            a, rows = int(self._cum[key][m0]), schedule.rows[key]
            if a == len(rows):  # (no run of this runtime from m0 on)
                continue
            rt.ledger.launched_window(WindowPart(window, rows[a:, 0].astype(np.int64),
                                                 np.arange(self._row[key] + a, self._row[key] + len(rows)),
                                                 self.buffers[turn], status, host, self._words[key][a:], None,
                                                 self._serial, extent, self._cum[key], a))
        if window.parts:
            next(iter(self._rts.values())).recovery.launched_window(window)

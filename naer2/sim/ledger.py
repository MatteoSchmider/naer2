"""
A runtime's runs between launch and known complete: their launch parameters (RunParams), the status slots
their kernels write, and the judging of what they wrote.

Without a host sync: every run's kernel writes its status straight into one of `slots` pinned host slots (per
group: the blocks it holds, its delivered slots' need, lost bits, done -- fused.py: _run_status; no copy, no event); a
replayed window's runs into device rows its graph copies to the host (naer2/graph.py: one WindowPart per
runtime). Later runs judge every slot that has landed, in run order, and a run whose slot is still pending
waits for it -- so the ring's size follows the runs at most `slots` behind (settle() judges them all). A run
judged complete leaves the journal (naer2/sim/recovery.py) and its need goes to the runtime's sizer
(naer2/sim/sizing.py); a stopped one starts a recovery.
"""

import collections
import dataclasses
import time

import numpy as np
import torch

from ..schedule import RUN_WORDS
from .sizing import NEED_BINS


@dataclasses.dataclass(frozen=True, slots=True)
class RunParams:
    """One run's launch: entry `index` of schedule `sched` (a runtime's direct schedule, a planned window's
    entries: naer2/schedule.py), its run id, its warps, the state tensors as launched (a rerun reads what this
    launch read, whatever replaces them later), and where its kernel writes its status (None: the runtime's
    host slots)."""

    sched: torch.Tensor
    index: int
    run_id: int
    num_warps: int
    state: tuple
    status: torch.Tensor | None = None


class Extent:
    """How far a window run in pieces has launched (naer2/graph.py): rounds .. m, sealed once a part of it is
    taken to be judged -- its parts end at m then, the next piece starts a new extent (new parts, a new journal
    entry: the reruns in launch order). Its statuses reach the host once, by flush (the graph's: their copy, then
    done, an event past it) -- at the window's last piece, or as it is sealed: no copy, no event per piece."""

    __slots__ = ("m", "done", "sealed", "flush")

    def __init__(self, m: int, flush):
        self.m, self.done, self.sealed, self.flush = m, None, False, flush

    def seal(self) -> None:
        if not self.sealed:
            self.sealed = True
            self.flush()


class WindowPart:
    """One runtime's runs of a replayed window, or of an extent of one (naer2/graph.py), pending as one: their
    run ids (in order), their entries' indices in the window's entry buffer, the window's status buffer its
    kernels wrote (device), its host copy (numpy) and the runs' words in it ([runs, 4 n_groups]: each run's
    status) -- judged together; serial: the window's (its pieces one window: judge_windows). With an extent:
    the arrays are the runtime's runs from the extent's start on, the part those launched so far (its runtime's
    runs before round m: cum[m] - a) -- a piece extends every part at once, no bookkeeping per runtime."""

    __slots__ = ("window", "_run_ids", "_entries", "sched", "status", "host", "_words", "_done", "serial",
                 "group", "extent", "cum", "a")

    def __init__(self, window, run_ids, entries, sched, status, host, words, done=None, serial=None,
                 extent=None, cum=None, a=0):
        self.window, self._run_ids, self._entries = window, run_ids, entries
        self.sched, self.status, self.host, self._words = sched, status, host, words
        self._done = done  # (a CUDA event past the piece's last node: its statuses on the host by then)
        self.serial = serial
        self.group = None  # (merged: the parts it stands for, Ledger._take)
        self.extent, self.cum, self.a = extent, cum, a

    def __len__(self) -> int:
        return len(self._run_ids) if self.extent is None else int(self.cum[self.extent.m]) - self.a

    @property
    def run_ids(self) -> np.ndarray:
        return self._run_ids if self.extent is None else self._run_ids[:len(self)]

    @property
    def entries(self) -> np.ndarray:
        return self._entries if self.extent is None else self._entries[:len(self)]

    @property
    def words(self) -> np.ndarray:
        return self._words if self.extent is None else self._words[:len(self)]

    @property
    def done(self):
        return self._done if self.extent is None else self.extent.done

    @staticmethod
    def merged(parts: list) -> "WindowPart":
        """Consecutive parts of one window (its pieces: one turn's buffers) as one, judged together: their runs
        in order, the last one's event (the pieces in stream order)."""
        first, last = parts[0], parts[-1]
        part = WindowPart(None, np.concatenate([p.run_ids for p in parts]),
                          np.concatenate([p.entries for p in parts]), first.sched, first.status, first.host,
                          np.concatenate([p.words for p in parts]), last.done, first.serial)
        part.group = parts
        return part

    @property
    def status_host(self) -> np.ndarray:
        """The runs' statuses as the host has them: [runs, n_groups, 4] (a gather: once per judging)."""
        words = self.words
        return self.host.take(words).reshape(len(words), -1, 4)


class Ledger:
    """See the module docstring. owner: the runtime (its recovery, its ring's sizing: PopulationRuntime.ran)."""

    def __init__(self, owner, n_groups: int, device: torch.device, slots: int = 4):
        self.owner, self.n_groups, self.cuda = owner, n_groups, device.type == "cuda"
        self.pending = collections.deque()  # run ids and WindowParts, in run order
        self.alloc(slots)

    # ---- status slots

    def alloc(self, n: int) -> None:
        """n slots of the runs' status, written by the kernel straight into pinned host memory -- per slot,
        per group [blocks held, need, lost bits, done] (fused.py: _run_status), a run's slot its run
        id mod n -- and as many of the direct schedule (PopulationRuntime.run's entries, read by the kernel from
        pinned host memory too: naer2/schedule.py). The runs still pending are judged first."""
        if self.pending:
            self.judge_pending(wait=True)
        self.slots = n
        self.status_host = torch.zeros(n, self.n_groups, 4, dtype=torch.int32, pin_memory=self.cuda)
        self._status_np = self.status_host.numpy()
        self.sched_host = torch.zeros(n, RUN_WORDS, dtype=torch.int32, pin_memory=self.cuda)
        self.sched_np = self.sched_host.numpy()

    def ensure(self, n: int) -> None:
        """At least n slots (a power of two)."""
        if self.slots < n:
            self.alloc(1 << (n - 1).bit_length())

    def slot(self, run_id: int) -> int:
        return run_id % self.slots

    # ---- runs pending

    def launched(self, params: RunParams) -> None:
        """A direct or planned run launched: pending, journaled for a rerun."""
        if self.cuda:
            self.owner.recovery.launched(self.owner, params)
            self.pending.append(params.run_id)

    def launched_window(self, part: WindowPart) -> None:
        """A replayed window's runs of this runtime: pending as one, judged together; the window's journal
        entry (Window) holds them for a rerun."""
        part.window.parts[id(self.owner)] = part
        self.pending.append(part)

    def clear(self) -> None:
        self.pending.clear()

    def n_pending(self) -> int:
        return sum(len(p) if isinstance(p, WindowPart) else 1 for p in self.pending)

    def _take(self, wait: bool = True):
        """The oldest pending run, off the list -- a window part with the parts of its window right after it
        (a window run in pieces: judged as one, WindowPart.merged; wait False: those landed) -- an extent still
        growing sealed (its parts end where it stands)."""
        run = self.pending.popleft()
        if isinstance(run, WindowPart):
            if run.extent is not None:
                run.extent.seal()
            group = [run]
            while (self.pending and isinstance(self.pending[0], WindowPart) and run.serial is not None
                   and self.pending[0].serial == run.serial and (wait or self._landed(self.pending[0]))):
                group.append(self.pending.popleft())
                if group[-1].extent is not None:
                    group[-1].extent.seal()
            if len(group) > 1:
                run = WindowPart.merged(group)
        return run

    def free_slot(self) -> None:
        """Before a run that writes a status slot: the slot judged free (the oldest pending runs judged)."""
        if self.cuda:
            while len(self.pending) >= self.slots:
                self.judge(self._take())

    def make_room(self, n: int) -> None:
        """Status slots for n more runs: the oldest pending runs judged (waited for) until n fit."""
        while self.pending and self.n_pending() + n > self.slots:
            self.judge(self._take())

    def judge_windows(self, keep: int = 1) -> None:
        """Replayed windows pending at most `keep` (judged, waited for, oldest first, with any runs before
        them): a capture turn's buffers (its entries, its statuses) are the window's until it is judged, and
        every other window reuses them (naer2/graph.py) -- a window two turns back must be judged before the
        next replay writes its entries. A window run in pieces is one window (its parts' serial)."""
        while len({p.serial if p.serial is not None else id(p) for p in self.pending
                   if isinstance(p, WindowPart)}) > keep:
            self.judge(self._take())

    def judge_pending(self, wait: bool) -> None:
        """Every pending run whose status has landed (wait: every one), in run order."""
        while self.pending and (wait or self._landed(self.pending[0])):
            self.judge(self._take(wait))

    # ---- judging

    def _landed(self, run) -> bool:
        """Every group of run `run` wrote its done word (finished or stopped) into the run's host slot
        (fused.py: _run_status -- 2 run_id, + 1 if stopped; the slot's earlier runs wrote less); a window part:
        every group of every one of its runs, into the window's host copy (not before its event: nothing to
        read before the piece's copies are done)."""
        if isinstance(run, WindowPart):
            if run.done is not None and not run.done.query():
                return False
            return bool((run.host.take(run.words[:, 3::4]) >= 2 * run.run_ids[:, None]).all())
        return int(self._status_np[run % self.slots, :, 3].min()) >= 2 * run

    def _wait_landed(self, run) -> None:
        """Until run `run`'s status has landed (a run id, or a window part): polling the host a little, then
        waiting for the device (its kernels done, their stores visible) -- a kernel that didn't write raises,
        it doesn't hang. A replayed window's part: for its window alone (its event, WindowPart.done), not the
        device -- a drain would wait for the window replayed after it too, the GPU idle while the host fills
        the next (Brunel 10k: ~21 us a round over the GPU's ~256)."""
        if isinstance(run, WindowPart) and run.done is not None and not self._landed(run):
            run.done.synchronize()
        deadline = time.perf_counter() + 2e-3
        while not self._landed(run):
            if time.perf_counter() > deadline:
                torch.cuda.synchronize()
                if not self._landed(run):
                    what = (f"runs {int(run.run_ids[0])}-{int(run.run_ids[-1])}" if isinstance(run, WindowPart)
                            else f"run {run}")
                    raise RuntimeError(f"{what}' kernels finished without writing their status")
                return

    def judge(self, run) -> None:
        """One run's status (waited for); `run`: a run id, or a replayed window's part (its runs judged
        together -- the most of each column over all of them). Not every group finished -- this run stopped
        (its ring too small), or another one before it did: a recovery. Finished: the run's launch is
        complete, and its need goes to the owner (PopulationRuntime.ran). A run that can't be judged (its
        kernels wrote no status) raises -- once: the runtime's other runs
        are dropped with it (abandon), not left for whoever settles the device next (another network's runs:
        the recovery is the device's)."""
        if isinstance(run, WindowPart) and not len(run):  # (an extent sealed before any run of this runtime)
            for part in run.group or (run,):
                self.owner.recovery.window_complete(part.window, self.owner)
            return
        try:
            self._wait_landed(run)
            if isinstance(run, WindowPart):
                rows = run.status_host
                run_id, n_runs = int(run.run_ids[-1]), len(run)
            else:
                rows = self._status_np[run % self.slots]
                run_id, n_runs = run, 1
            # per column, the most any group (of any run) wrote: blocks held, done (odd: stopped); the lost bits of
            # any
            blocks = int(rows[..., 0].max())
            # (the need word: the most blocks a slot it delivered filled -- per group and run a sample for the
            # slots' keep, RingSizer.follow: a slotted ring's)
            need = None if self.owner.queues else np.bincount(np.minimum(rows[..., 1], NEED_BINS - 1).ravel(),
                                                              minlength=NEED_BINS)
            lost = int(np.bitwise_or.reduce(rows[..., 2], axis=None))
        except RuntimeError:
            self.abandon()
            raise
        owner = self.owner
        if (rows[..., 3] & 1).any():
            owner.recovery.recover()
            return
        if isinstance(run, WindowPart):
            for part in run.group or (run,):
                owner.recovery.window_complete(part.window, owner)
        else:
            owner.recovery.complete(owner, run)
        owner.ran(blocks, lost, run_id, n_runs, need)

    def abandon(self) -> None:
        """Every run of this runtime still pending dropped, and its journal entries (nothing to rerun: its
        results are broken)."""
        self.clear()
        self.owner.recovery.forget(self.owner)

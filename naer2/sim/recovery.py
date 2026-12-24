"""
Recovery: every runtime's launches on one device, kept until known complete, and what brings them back when a
run stops -- one per device (its runtimes read each other's emission histories), recovery(device).

A run whose ring is too small for it sets the stop word ctl the kernels share and stops without committing
anything (fused.py: _pull); every run that starts after it stops at once (_run_gate) -- this stream's and every
other's. recover() brings them all back: once no kernel runs any more, every ring that stopped a run grows to
what it needs, and every launch not known complete runs again, in launch order (its groups that finished
skip; in chunks, a rerun that stops again going on from its chunk), the device idle again after. Nothing is lost, and the result is what it would have been with the
larger ring from the start.

resize() applies the sizes the runtimes' sizers want (naer2/sim/sizing.py), together, once the device is idle.
"""

import collections
import gc
import weakref

import torch


class Window:
    """A replayed window's runs as one journal entry: per runtime its part (naer2/sim/ledger.py: WindowPart),
    its rounds (the runs launched in each), and how the window launched a round (Executor.launch_round: one
    fused kernel, or each population's on its stream) -- a recovery reruns the parts not yet judged complete,
    round by round, the way the window ran them."""

    def __init__(self, rounds, launch_round):
        self._rounds = rounds  # () -> [[(runtime, entry index, run id)]] (asked for on a rerun only)
        self.launch_round = launch_round  # ([(runtime, RunParams)]) -> None: the launches alone
        self.parts: dict = {}  # runtime id -> WindowPart, until judged complete

    def rounds(self):
        """Per round, (runtime, RunParams) of every run of a part still pending (a round without one: none)."""
        for runs in self._rounds():
            out = []
            for rt, i, run_id in runs:
                part = self.parts.get(id(rt))
                if part is not None:
                    out.append((rt, rt.entry_params(part.sched, i, run_id, status=part.status)))
            if out:
                yield out

    def done(self, rt) -> bool:
        """rt's part judged complete; whether the whole window is."""
        self.parts.pop(id(rt), None)
        return not self.parts


class Recovery:
    """See the module docstring. journal: (runtime id, run id) -> (runtime, RunParams) of a direct or planned
    run; ("window", id) -> a replayed window's runs (Window) -- in launch order."""

    def __init__(self, device):
        self.ctl = torch.zeros(1, device=device, dtype=torch.int32)
        # the stop word as a replayed block last saw it (naer2/graph.py copies it at each block's end, inside the
        # graph): read by the host without a sync -- a stop noticed at the next step or window, not at the end of
        # the window it stopped in (its later rounds skipping meanwhile: stopped(), Network.step)
        self.ctl_host = torch.zeros(1, dtype=torch.int32, pin_memory=torch.device(device).type == "cuda")
        self._ctl_np = self.ctl_host.numpy()
        self.journal = collections.OrderedDict()
        self.runtimes = weakref.WeakSet()
        self.recoveries = 0  # passes: a rerun's stop and its ring's growth each
        self.rerun_chunk = 16  # rounds (or runs) rerun between two reads of the stop word (_recover)
        self._resizing = False

    def launched(self, rt, params) -> None:
        self.journal[(id(rt), params.run_id)] = (rt, params)

    def launched_window(self, window: Window) -> None:
        self.journal[("window", id(window))] = window

    def complete(self, rt, run_id: int) -> None:
        self.journal.pop((id(rt), run_id), None)

    def window_complete(self, window: Window, rt) -> None:
        if window.done(rt):
            self.journal.pop(("window", id(window)), None)

    def forget(self, rt) -> None:
        """Every journal entry of rt dropped (its runs abandoned: Ledger.abandon) -- its own, and its parts of
        replayed windows."""
        for key, entry in list(self.journal.items()):
            if isinstance(entry, Window):
                self.window_complete(entry, rt)
            elif entry[0] is rt:
                del self.journal[key]

    def resize(self) -> None:
        """Every resize a runtime's sizer wants, together: once no kernel runs on the device any more (a
        precaution: reallocating while other streams' kernels ran faulted the GPU, see TODO.md) -- one drain
        for all of them, every runtime's landed statuses judged first (any resize they want joins in)."""
        if self._resizing:
            return  # (a resize or recovery under way applies it)
        self._resizing = True
        try:
            torch.cuda.synchronize()
            for rt in list(self.runtimes):
                rt.ledger.judge_pending(wait=True)
            for rt in list(self.runtimes):
                rt.sizer.apply(rt.ring, rt.run_id)
            # and once the resizes' copies are done: a resize runs while a round is being launched (a run's
            # judging asks for it), and the round's populations' streams wait only for what the current stream
            # held when the round began -- their kernels would read the new rings before the copies filled
            # them (PD14's volley: free stacks of zeros, two slots in one block, an illegal address)
            torch.cuda.synchronize()
        finally:
            self._resizing = False

    def recover(self) -> None:
        resizing, self._resizing = self._resizing, True
        collecting = gc.isenabled()
        gc.disable()  # (no garbage collection mid-recovery: a full one, over a large network's host heap, took
        # ~30 ms of PD14's volley recovery of ~50; as a capture, naer2/graph.py)
        try:
            self._recover()
        finally:
            self._resizing = resizing
            if collecting:
                gc.enable()

    def _recover(self) -> None:
        """The journal's launches rerun -- a replayed window's round by round, the way the window ran them
        (one fused kernel a round: Window.launch_round), a direct or planned run on its own -- in chunks of
        rerun_chunk, the stop word read after each: a rerun that stops again (a burst growing over several runs:
        PD14's volley) grows its ring and goes on from the chunk it stopped in -- the chunks before it are
        complete -- and a round (a run) every group of its runs finished isn't relaunched (the rings' groups
        done). Each pass, every ring grows that a rerun stopped or the reruns so far brought near its size
        (RingSizer.stopped). (PD14's volley on the 4090: 21 passes of 1800 launches each, one at a time, ~500
        ms -> 8 passes, ~125 fused launches; 2026-11-28.)"""
        units, start = None, 0
        while True:
            torch.cuda.synchronize()  # nothing runs from here on: the rings can be reallocated
            for rt in list(self.runtimes):
                rt.ledger.clear()  # (stale: their runs stopped, or are rerun below)
            for rt in list(self.runtimes):
                rt.sizer.stopped(rt.ring, rt.run_id)
                rt.sizer.apply(rt.ring, rt.run_id)
            self.ctl.zero_()
            self.ctl_host.zero_()  # (after the device's sync above: no replay still in flight writes it back)
            if units is None:  # (launch, [(runtime, RunParams)]): a window's round, or one run
                units = []
                for entry in self.journal.values():
                    if isinstance(entry, Window):
                        units += [(entry.launch_round, runs) for runs in entry.rounds()]
                    else:
                        units.append((None, [entry]))
            # every group's last run finished (in the ring: _run_done) -- a run they all finished is complete
            done = {id(rt): int(rt.ring.done.min()) for rt in self.runtimes}
            while start < len(units):
                for launch, runs in units[start:start + self.rerun_chunk]:
                    if any(p.run_id > done[id(rt)] for rt, p in runs):  # (groups that finished skip: _run_gate)
                        if launch is None:
                            runs[0][0].launch(runs[0][1], None)
                        else:
                            launch(runs)
                torch.cuda.synchronize()
                if int(self.ctl[0]):
                    break
                start += self.rerun_chunk
            self.recoveries += 1
            if start >= len(units):
                break
        self.journal.clear()

    def stopped(self) -> bool:
        """Whether a replayed block saw the stop word set (its copy, ctl_host: as far as the device got -- a stop
        not yet copied is seen at the next check). No sync."""
        return bool(self._ctl_np[0])

    def settle(self) -> None:
        """Every runtime's pending statuses judged (waiting for them): a stopped run is rerun before the host
        reads what the runs wrote (a history, a ring) -- every host readback of device state goes through here."""
        for rt in list(self.runtimes):
            rt.ledger.judge_pending(wait=True)


_RECOVERY: dict = {}


def recovery(device) -> Recovery:
    """The recovery of every runtime on this device (one stop word, one journal)."""
    device = torch.device(device)
    key = (device.type, device.index if device.index is not None else torch.cuda.current_device()
           if device.type == "cuda" else 0)
    if key not in _RECOVERY:
        _RECOVERY[key] = Recovery(device)
    return _RECOVERY[key]

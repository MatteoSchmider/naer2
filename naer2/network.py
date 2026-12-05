"""
A network: its populations and connections, its time and round, and the ways to advance it -- step() (captured
windows run in pieces: what a script calls), run_planned() and run_graph() (planned and captured windows),
run_stepped() (round by round from the host: the scheduler's own reference), plan() (a dry run). What runs when
is the scheduler's (naer2/sim/scheduler.py), running it the executor's (naer2/sim/executor.py).
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Set

import torch

from .sim.executor import Executor
from .sim.scheduler import Scheduler

if TYPE_CHECKING:
    from .connection import Connection
    from .population import Population



class Network:
    def __init__(self, population: Population):
        self.populations: Set[Population] = {population}
        self.connections: Set[Connection] = set()
        # The scheduling time: the last round planned or made (a window step() runs in part: its end, the
        # plan committed -- where the simulation stands is time, Executor.resume_time)
        self.t: float = 0.0
        # The time resolution of every population's ring (its slots: per-link
        # delays quantized at it, a slot's links received at one time, D-1); a
        # population's own resolution overrides it. None (default): derived
        # from the clocks, else the delays (Population._slot_width_from).
        self.resolution: float | None = None
        # The round counter: every population run in one round gets its id
        # (a run reads its sources' runs of earlier rounds only).
        self.round_id: int = 0
        # When each population runs, and how far (naer2/sim/scheduler.py)
        self.scheduler = Scheduler()
        self._planned = False
        # The emission histories' depth K (naer2/history.py): None, derived (Scheduler.history_depth); set before
        # the first step. Never below what the clocked consumers' cadences need; an event-driven consumer that
        # falls behind gets intake runs instead (Scheduler.take) -- low K: more of them, high: fewer, every pull
        # dearer (it reads K slot headers a connection)
        self.history_depth: int | None = None
        # Device every population's state lazily moves onto on its first
        # real kernel launch (Population._ensure_on_device).
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Running what the scheduler decides: stepped rounds, planned and captured windows (naer2/sim/executor.py)
        self.executor = Executor(self)
        # Periodic windows (naer2/periodic.py): a clock-only network's captured windows extrapolated once
        # learned, not planned -- off by default; PD14 turns it on (its tune)
        self.periodic_windows = False
        # step()'s windows (Executor.advance): rounds a captured window, planned whole and run in pieces -- 128 hides
        # the host's per-window work under PD14's short rounds; larger: the committed plan further ahead of the
        # device mid-window, more to capture per shape (2 (log2 + 1) graphs); smaller: more host work a round. An
        # internal knob (tests: short windows to cross their ends cheaply), set before the first step()
        self.step_window = 128
        # (one caller at a time: a window step() runs in part is the network's until it is finished)
        self._lock = threading.RLock()

    def position(self, pop):
        """pop's last run launched on the device (Executor.position: run id, window) -- where the device stands
        for it, mid-window too (the host's scheduling state, network.t and its runtime's run_id, at the window's
        end then): what reads a run by its id (a history) or its window goes by."""
        return self.executor.position(pop)

    def runs_made(self, pop) -> int:
        """The runs pop's kernels made up to its position (a skipped gated run doesn't count; a sync)."""
        if pop._runtime is None:
            return 0
        return pop._runtime.runs_made(self.position(pop).run_id)

    @property
    def time(self) -> float:
        """Where the simulation stands: the time of the next round to run (every round before it made) -- after
        step(dt) from T, the first round at or past T + dt."""
        return self.executor.resume_time()
    @property
    def fuse_rounds(self) -> bool:
        """Fused rounds (naer2/fusion.py): a round in which every population runs as ONE kernel launch, in
        planned and captured windows -- on by default (PD14, Brunel: not slower; its cost: the most registers
        any population needs, longer compiles); off: a kernel per population, e.g. to look at one population's
        own kernel."""
        return self.executor.fuse

    @fuse_rounds.setter
    def fuse_rounds(self, on: bool) -> None:
        if bool(on) != self.executor.fuse:
            self.executor.fuse = bool(on)
            self.executor.graphs = {}  # (captured either way: captured anew)

    def merge(self, other: Network):
        for population in other.populations:
            population.network = self
        self.populations.update(other.populations)
        self.connections.update(other.connections)
        self.scheduler.merge(other.scheduler)
        return self

    def __add__(self, other):
        return self.merge(other)

    def __iadd__(self, other):
        return self.merge(other)

    def step(self, t_step: float) -> int:
        """Every round starting in [T, T + t_step), T where the simulation stands (time) -- in captured windows
        of step_window rounds on a fixed grid, each planned whole (or extrapolated: periodic_windows) and captured
        once per shape, run in pieces as far as each step reaches (Executor.advance: a piece's rounds in at most
        log2(step_window) + 1 launches) -- so steps of any size, repeated or not, replay the same windows, and a
        window's host work is paid once whatever the steps. Builds the runtimes it misses first. A window run in
        part is finished before run_graph, run_planned, run_stepped or a committed plan go on; a network
        changed in the middle of one (a population or connection added) raises. Without CUDA: planned windows
        up to T + t_step. Returns the rounds made."""
        with self._lock:
            if self.executor.partial is not None and self._runtimes_missing():
                raise RuntimeError("Network.step: the network changed (a population or connection added) while a "
                                   "window step() ran in part was unfinished -- its plan is committed, its "
                                   "remaining rounds can't run: finish it before changing the network "
                                   "(run_graph(max_launches=0))")
            self._ensure_runtimes()
            until = self.executor.resume_time() + t_step
            if self.device.type != "cuda":
                made = 0
                while n := self.run_planned(self.step_window, until - 1e-9):
                    made += n
                return made
            return self.executor.advance(until, self.step_window, periodic=self.periodic_windows)

    def run_stepped(self, t_step: float):
        """Advance the network by t_step round by round from the host, exactly: network time moves from one
        population run time to the next, not on a fixed grid -- the last round's window capped at T + t_step
        (so its rounds aren't step()'s windows' once t_step is off their grid). The scheduler's reference
        (debugging, its tests); every round's runs launched per population, unfused.

        Every round (naer2/sim/scheduler.py):
          1. Horizons: every population relaxes its input bound (and, if
             event-driven, its own horizon) from its sources' horizons until
             nothing changes -- a shortest-path fixed point anchored at the
             clocked populations. Then each population says when it next
             wants to run (inf for not yet); the round's time is the
             earliest of these, capped at t_end (Scheduler.next_time).
          2. Run: every population whose time it is takes its run
             (Scheduler.take; Executor.step) -- its kernel, with the round's
             id, on its own stream: it pulls what its sources emitted in earlier rounds
             (their emission histories) into its ring, delivers the due
             slots, updates, sends, and emits into its own history. The runs
             of a round are independent and run concurrently; the round
             joins before the next.
          3. Host bookkeeping, after the join: an event-driven population
             that ran notes its ring's next pending arrival
             (Scheduler.arrived), and every consumer notes its sources' new
             runs (Scheduler.intake: the emission summary, read only for an
             event-driven consumer), so the next round's run times already
             account for them.

        Emission delay, transmission delay and waiting for a slower
        consumer all live in the consumer's ring; a source's history keeps
        its runs until every consumer has pulled them (its depth:
        Scheduler.history_depth).
        """
        with self._lock:
            self._finish()
            self._run_stepped(t_step)

    def _run_stepped(self, t_step: float) -> None:
        states = self._prepare()
        for self.t, runs in self.scheduler.rounds(states, self.t, until=self.t + t_step):
            self.round_id += 1  # every run of this round reads its sources' earlier rounds only
            self.executor.step(runs, self.round_id)

    def _prepare(self) -> list:
        """Before a step or plan: the scheduler's states for the populations (Scheduler.prepare); the histories'
        depth, once (Scheduler.history_depth)."""
        pops = list(self.populations)
        states = self.scheduler.prepare(pops)
        if not self._planned:
            depth = self.scheduler.history_depth(pops, self.history_depth)
            for pop in pops:
                pop._derived_depth = depth
            self._planned = True
        for s in states:  # (what a source's history keeps -- its runtime's, once built: its consumers' intake runs
            # follow it)
            rt = s.pop._runtime
            s.depth = rt.history.K if rt is not None else s.pop.history_depth or s.pop._derived_depth
        return states

    def plan(self, max_launches: int = 1000, until: float | None = None, commit: bool = False) -> list[list[tuple]]:
        """A dry run of step(): the next launches without running any kernel -- each launch one round, the
        list of (population, t_start, t_end, gated) its runs; at most max_launches of them, or up to network
        time `until`. The network's and its populations' scheduling state are as before afterwards.

        Exact for clocked and update() populations: their run times and windows follow from timesteps and
        minimum delays alone. An event-driven population's runs depend on its arrivals -- data: it gets a
        GATED launch at every time an arrival could make a run due (Scheduler.possible_run_times: per
        source run, its start + the minimum delay, and the end of every slot its arrivals can land in), its
        window ending at its input bound as step() computes it; its kernel is to skip when nothing is due
        then (not implemented yet). Every run step() makes is among them, at the same time; the window ends
        of a population whose sources are event-driven too are conservative (their pending arrivals unknown,
        every possible one assumed). commit: the plan on the scheduling state itself, left where the plan
        ends (run_planned then makes the planned runs), else on a copy."""
        if commit:
            self._finish()
        self._prepare()
        states = self.scheduler.states(copy=not commit)
        t, launches = self.t, []
        self.last_plan_times = []  # (each planned round's time: Schedule.round_times)
        for t, runs in self.scheduler.rounds(states, t, until, planning=True, max_rounds=max_launches):
            launches.append(runs)
            self.last_plan_times.append(t)
        if commit:
            self.t, self.round_id = t, self.round_id + len(launches)
        return launches

    def run_planned(self, max_launches: int = 1000, until: float | None = None) -> int:
        """Up to max_launches rounds (or to network time `until`) as ONE planned window: plan them
        (plan(commit=True)), their runs' entries as a Schedule (naer2/schedule.py: in device memory, one
        upload), then every round's runs launched straight from it -- no per-round host scheduling, and every
        launch the same but its entry's index. The window's statuses are judged before the next window's runs
        reuse their slots. An event-driven population's runs are gated (plan): its kernel decides whether it
        runs (fused.py: _gate_skip, from its sources' headers and its event state), a skipped run an empty
        one; its ring's delivery position comes back from the device after the window. Its host-side
        scheduling then holds the plan's view (every possible arrival assumed): further windows plan from
        it, step() would schedule it more often than needed. Builds the runtimes it misses first
        (_ensure_runtimes). Returns the rounds made."""
        with self._lock:
            made = self._finish()
            self._ensure_runtimes()
            round0 = self.round_id
            launches = self.plan(max_launches, until, commit=True) if max_launches else []
            return made + (self.executor.planned(launches, round0) if launches else 0)

    def run_graph(self, max_launches: int = 1000, until: float | None = None) -> int:
        """As run_planned, but the window replayed from a captured device graph (naer2/graph.py): captured
        once per window shape (which populations run in which round, gated or not), every window of that
        shape then a replay -- its entries written first, no launch from the host. One window may be in
        flight while the next is planned and filled: status slots for two windows' runs, the older one
        judged (waited for) when its slots are needed. A clock-only network's windows, with periodic_windows,
        extrapolated once learned (naer2/periodic.py). A fresh network too: its runtimes built first
        (_ensure_runtimes), then planned, captured, replayed. Returns the rounds made (a window step() ran in
        part finished first: its rounds too)."""
        with self._lock:
            made = self._finish()
            self._ensure_runtimes()
            return made + (self.executor.captured(max_launches, until, periodic=self.periodic_windows)
                           if max_launches else 0)

    def _finish(self) -> int:
        """A window step() ran in part: its remaining rounds (Executor.finish) -- its plan is committed, so
        nothing else may run before them. Returns the rounds made."""
        if self.executor.partial is None:
            return 0
        if self._runtimes_missing():
            raise RuntimeError("the network changed (a population or connection added) while a window step() "
                               "ran in part was unfinished -- its plan is committed, its remaining rounds can't run: "
                               "finish it before changing the network (run_graph(max_launches=0))")
        return self.executor.finish()

    def _runtimes_missing(self) -> bool:
        return any(pop._runtime is None or not pop._connected for pop in self.populations)

    def _ensure_runtimes(self) -> None:
        """Every population's runtime built and connected (as a stepped round's launches build their runs'),
        before a planned or captured window: a fresh network's windows start with every population in each
        round, aligned from its start (Brunel: the fused round -- a first step() put an event-driven
        population's runs at its first arrival, a fraction of a run behind its sources' for good, and its rounds
        unfused: 2026-11-30)."""
        if self._runtimes_missing():
            self._prepare()
            for pop in self.populations:
                pop._ensure_runtime()  # (built and connected)

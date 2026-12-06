"""
The network's scheduling: when each population runs, and how far -- planned ahead (Network.plan: the windows
Network.step captures and runs), on a copy of the state or on the live one, committing. Every round:

  1. Horizons: every population relaxes its input bound (and, if event-driven, its own horizon) from its
     sources' horizons until nothing changes -- a shortest-path fixed point anchored at the clocked
     populations. Then each population says when it next wants to run (inf for not yet); the round's time is
     the earliest of these (next_time).
  2. Take: every population whose time it is takes its run (take) -- an event-driven one's gated: its kernel
     decides whether something is due (fused.py _gate_skip), a skipped run an empty one. On the device every
     run of the round pulls what its sources emitted in earlier rounds (their emission histories) into its
     ring, delivers the due slots, updates, sends, and emits into its own history.
  3. Intake: every consumer notes its sources' new runs; an event-driven one every time an arrival of such a
     run could make a run of it due (intake) -- the device's data unknown ahead, every possible
     arrival is assumed.

Emission delay, transmission delay and waiting for a slower consumer all live in the consumer's ring; a
source's history keeps its runs until every consumer has pulled them (its depth: history_depth).

  PopSchedule      one population's scheduling: what is fixed for a plan (its incoming connections, clock,
                   kind) and what the rounds change (its last run, horizon, input bound, pending run times, ...)
  Scheduler        the network's: prepare() at a plan's start, then rounds() -- per round next_time(), take(),
                   intake(); states() a copy for a dry run; history_depth() the emission histories' depth from
                   the populations' cadences

The model's delays and clocks it schedules from are the populations' (Population._own_timestep, _min_delay,
_max_delay, _slot_width).
"""

from __future__ import annotations

import bisect
import dataclasses
import math

_EPS = 1e-10
EVENT_DRIVEN_DEPTH = 8  # the history depth of a network with an event-driven consumer (Scheduler.history_depth)


def same_time(a: float, b: float) -> bool:
    """Equality of two run times up to float rounding: 0.2 * 3 and 0.3 + 0.3
    must count as the same round. inf only equals inf."""
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


@dataclasses.dataclass(eq=False)
class PopSchedule:
    """One population's scheduling (see Scheduler).

    horizon: no spike of this population before it is still unknown (clocked / update() populations: where
      their last run computed to; event-driven ones: derived every round from their inputs).
    bound: no input arrival before it is still unknown.
    run_times: pending run times of an event-driven population, sorted -- intake adds every time an arrival of
      a source run could make one due (Scheduler.intake).
    floors: a run time's earliest spike where it is earlier (a slot-end run: its slot's records arrive, and
      fire, anywhere in the slot -- D-1's exact times; the horizon must be no later); an exact run time is its
      own.
    read_run: per incoming connection, the source run intake last read (a source read once per run, even when
      rounds repeat at the same time).
    depth: this population's emission history's depth K (its runs stay readable for K - 2 further runs:
      naer2/history.py).
    pulled: per incoming connection (an event-driven consumer's), the source runs its kernel has taken in --
      the source's run count before the round of its last run (every run pulls): Scheduler.take gives it an
      intake run before the source's history clears one it hasn't.
    """

    pop: object
    # fixed for a plan (Scheduler.prepare): (connection, source index, minimum delay) per incoming connection
    ins: list = dataclasses.field(default_factory=list)
    clock: float | None = None
    event_driven: bool = False
    autonomous: bool = False
    # what the rounds change
    last_update: float = -math.inf
    run_id: int = 0
    window: tuple | None = None
    horizon: float = 0.0
    bound: float = math.inf
    run_times: list = dataclasses.field(default_factory=list)
    floors: dict = dataclasses.field(default_factory=dict)
    read_run: dict = dataclasses.field(default_factory=dict)
    depth: int = 3
    pulled: dict = dataclasses.field(default_factory=dict)
    # fixed for a plan, an event-driven consumer's (Scheduler.prepare): its ring's slot width, per incoming
    # connection the maximum delay (Scheduler.intake)
    slot_width: float = 0.0
    max_delays: dict = dataclasses.field(default_factory=dict)

    def copy(self) -> PopSchedule:
        return dataclasses.replace(self, run_times=list(self.run_times), floors=dict(self.floors),
                                   read_run=dict(self.read_run), pulled=dict(self.pulled))

    def state(self) -> tuple:
        """What the rounds change, as plain values (naer2/periodic.py compares and shifts them)."""
        return (self.last_update, self.run_id, self.window, self.horizon, self.bound, list(self.run_times),
                dict(self.read_run), dict(self.floors))

    def set_state(self, state: tuple) -> None:
        (self.last_update, self.run_id, self.window, self.horizon, self.bound, run_times, read_run,
         floors) = state
        self.run_times, self.read_run, self.floors = list(run_times), dict(read_run), dict(floors)

    def next_run_time(self, t_now: float) -> float:
        """When this population next wants to run, given this round's relaxed horizons; math.inf for "not
        until something changes". Never earlier than the network's current time t_now.

          - never run yet: 0.0, for every population
          - a clock (explicit timestep, or a source's derived one): its horizon (last run + timestep)
          - update() dynamics, no timestep: as soon as its input bound is past its horizon, i.e. it can
            integrate further
          - event-driven: its earliest pending arrival, once the input bound has reached it -- or now, where
            it was due while the bound held it back (a slot-end run of a source with coarse slots: its spikes
            reach back to the slot's start, so its consumers wait for that run, past their own due times)"""
        if self.last_update == -math.inf:
            return 0.0
        if self.clock is not None:
            return self.horizon
        if self.autonomous:
            if self.bound > self.horizon and not same_time(self.bound, self.horizon):
                return max(self.horizon, t_now)
            return math.inf
        arrival = self.run_times[0] if self.run_times else math.inf  # (sorted)
        if arrival <= self.bound or same_time(arrival, self.bound):
            return max(arrival, t_now)
        return math.inf

    def note_run_time(self, r: float, floor: float) -> None:
        """A pending run time (one already there within rounding -- same_time -- that one), its earliest spike
        floor. r finite."""
        rt = self.run_times  # (sorted: a time within rounding of r is a neighbour of its place -- planning notes
        # every slot an arrival could land in, mostly times already pending: no scan of them all)
        i = bisect.bisect_left(rt, r)
        a = abs(r)
        # (same_time inlined: the planner's most frequent call -- a pending time is finite too)
        if i < len(rt) and abs(rt[i] - r) <= 1e-9 * max(1.0, abs(rt[i]), a):
            q = rt[i]
        elif i and abs(rt[i - 1] - r) <= 1e-9 * max(1.0, abs(rt[i - 1]), a):
            q = rt[i - 1]
        else:
            rt.insert(i, r)
            q = r
        if floor < self.floors.get(q, q):
            self.floors[q] = floor


class Scheduler:
    """See the module docstring. The states are per population (kept across steps and networks merged);
    a round's functions take the list of them prepare() returned, or a copy of it (states())."""

    def __init__(self):
        self._by_pop: dict = {}
        self.pops: list = []
        self._states: list[PopSchedule] = []

    def state(self, pop) -> PopSchedule:
        s = self._by_pop.get(pop)
        if s is None:
            s = self._by_pop[pop] = PopSchedule(pop)
        return s

    def merge(self, other: Scheduler) -> None:
        self._by_pop.update(other._by_pop)

    def prepare(self, pops: list) -> list[PopSchedule]:
        """Start of a plan: every population schedulable, and what the rounds look up constantly
        fixed for it (incoming connections with their sources' indices and minimum delays, clock, kind) --
        the scheduler's Python is a good part of a round's host time. Returns the live states, in pops' order."""
        for pop in pops:
            _check_schedulable(pop)
        index = {pop: i for i, pop in enumerate(pops)}
        states = []
        for pop in pops:
            s = self.state(pop)
            s.clock = pop._own_timestep()
            s.ins = [(c, index[c._source], pop._min_delay(c)) for c in pop.incoming]
            s.event_driven = pop._event_driven
            s.autonomous = pop.has_autonomous_dynamics
            if s.event_driven and pop.incoming:
                s.slot_width = pop._slot_width()
                s.max_delays = {c: pop._max_delay(c) for c in pop.incoming}
            states.append(s)
        self.pops, self._states = list(pops), states
        return states

    def states(self, copy: bool = False) -> list[PopSchedule]:
        """The live states (prepare's order), or a copy of them to plan on."""
        return [s.copy() for s in self._states] if copy else self._states

    def rounds(self, states: list[PopSchedule], t: float, until: float | None, max_rounds: int | None = None):
        """The rounds from network time t on, one at a time: (t, its runs [(population, t_start, t_end,
        gated)]), the round's intake when the next is asked for -- the rounds before until (or with no end,
        while a population wants one), at most max_rounds."""
        n = 0
        while max_rounds is None or n < max_rounds:
            t_next = self.next_time(states, t)
            if t_next == math.inf or (until is not None and t_next >= until - _EPS):
                return
            t, n = t_next, n + 1
            yield t, self.take(states, t)
            self.intake(states)

    @staticmethod
    def history_depth(pops: list, wanted: int | None = None) -> int:
        """The emission histories' depth K: a source's history must keep every run a clocked consumer hasn't
        read yet -- the most runs it makes between two of its reads, + 2 (naer2/history.py). From the
        timesteps: 2 + ceil(consumer's longest read interval / source's run interval) -- a clocked
        population's timestep; an update() consumer's longest window (Population._max_window: it reads at
        every run), a source without a clock its slot width (the finest clock reaching it,
        Population._slot_width_from); an event-driven consumer left out (its intake runs keep it up,
        Scheduler.take); at least `wanted` (Network.history_depth), else 3 (every
        population running every round) -- EVENT_DRIVEN_DEPTH with an event-driven consumer anywhere (it reads
        whenever an arrival is due, no cadence to derive from: where it would fall behind it gets intake
        runs, Scheduler.take). One K for the whole network (a consumer's sources must share theirs); a
        population's own history_depth overrides, an overrun still raises (check())."""
        depth = wanted or 3
        if wanted is None and any(pop._event_driven and pop.incoming for pop in pops):
            depth = EVENT_DRIVEN_DEPTH
        if depth < 3:
            raise ValueError(f"a history depth of {depth}: an emission history needs at least 3 run slots")
        for pop in pops:
            if pop._event_driven:
                continue
            reads = pop._own_timestep()
            if reads is None:
                reads = pop._max_window()
                reads = reads if math.isfinite(reads) else pop._slot_width()
            for conn in pop.incoming:
                src = conn._source
                runs = src._own_timestep() or src._slot_width()
                depth = max(depth, 2 + math.ceil(reads / runs - 1e-9))
        return depth

    # ---- a round

    def next_time(self, states: list[PopSchedule], t_now: float) -> float:
        """The next round's time: every horizon relaxed to a fixed point (input bound = min over the incoming
        connections of source horizon + minimum delay; an event-driven population emits nothing before its
        earliest pending run: its horizon min(bound, that run's floor)), then the earliest time any
        population wants (next_run_time)."""
        for s in states:
            if s.ins:
                s.bound = math.inf
            if s.event_driven and s.last_update != -math.inf:
                s.horizon = math.inf
        for _ in range(len(states) + 1):
            changed = False
            for s in states:
                bound = math.inf
                for _conn, j, min_delay in s.ins:
                    b = states[j].horizon + min_delay
                    if b < bound:
                        bound = b
                horizon = s.horizon
                if s.event_driven and s.last_update != -math.inf:
                    horizon = min(bound, min((s.floors.get(r, r) for r in s.run_times), default=math.inf))
                if bound != s.bound or horizon != s.horizon:
                    s.bound, s.horizon, changed = bound, horizon, True
            if not changed:
                break
        wanted = [s.next_run_time(t_now) for s in states]
        t_next = min(wanted)
        if t_next < t_now - _EPS:
            stale = [f"{type(s.pop.instance).__name__} wants {w}" for s, w in zip(states, wanted)
                     if w < t_now - _EPS]
            raise RuntimeError(f"network time would go backwards from {t_now} to {t_next}: {', '.join(stale)} "
                               f"-- a population's run-time bookkeeping is wrong")
        return t_next

    @staticmethod
    def take(states: list[PopSchedule], t: float) -> list[tuple]:
        """The round at time t: every population whose next run time it is takes its run -- its window ends at
        t + its clock, else at its input bound. Returns the runs, [(population, t_start, t_end, gated)] (gated:
        0 ungated; 1 an event-driven population's run, its kernel skips its delivery when nothing is due -- an
        intake run too, INTAKE).

        INTAKE: a source's run stays readable for K - 2 further runs of it (naer2/history.py: run m's slot is
        cleared when run m + K - 1 starts), and an event-driven consumer reads it only when it runs -- every
        run of it pulls, gated or not, skipped or not (fused_template.py). So where a source makes its run n
        this round and a consumer it feeds, not running in it, last pulled before its run p + 1
        (PopSchedule.pulled), n - p >= K - 1 (run p + 1 would be cleared next), the consumer gets an intake
        run: a gated run at t to its input bound, as every run of it (it delivers whatever is due -- then
        an ordinary run the host didn't know of -- else only takes in). It reads the source's runs of the
        earlier rounds, every one up to n - 1 (run n's concurrent clearing well past them). K is the
        network's (Network.history_depth): low, more intake runs; high, fewer, every pull dearer (it reads K
        slot headers a connection)."""
        before = [s.run_id for s in states]  # (the sources' runs a pull in this round can see)
        runs, ran = [], set()
        for i, s in enumerate(states):
            if not same_time(s.next_run_time(t), t):
                continue
            ran.add(i)
            runs.append(Scheduler._run(s, t, int(s.event_driven)))
        # (to a fixed point: an intake run of a source -- an event-driven population behind its own sources --
        # is one more run its consumers must keep up with, whatever the states' order)
        consumers = [(i, s) for i, s in enumerate(states)
                     if s.event_driven and s.ins and s.last_update != -math.inf]
        added = True
        while added:
            added = False
            for i, s in consumers:
                if i not in ran and any(j in ran and states[j].run_id - s.pulled.get(conn, 0) >= states[j].depth - 1
                                        for conn, j, _ in s.ins):
                    ran.add(i)
                    runs.append(Scheduler._run(s, t, 1))
                    added = True
        for i, s in consumers:
            if i in ran:
                for conn, j, _ in s.ins:
                    s.pulled[conn] = before[j]
        return runs

    @staticmethod
    def _run(s: PopSchedule, t: float, gated: int) -> tuple:
        """Population s's run at t (take's): its state moved on, (population, t, its window's end, gated)."""
        s.last_update = t
        s.run_id += 1
        end = t + s.clock if s.clock is not None else s.bound
        s.window = (t, end)
        if not s.event_driven:
            s.horizon = end
        i = bisect.bisect_right(s.run_times, end)  # (sorted: the ones past the window's end, within rounding)
        while i < len(s.run_times) and same_time(s.run_times[i], end):
            i += 1
        if i:
            del s.run_times[:i]
            if s.floors:
                first = s.run_times[0] if s.run_times else math.inf
                s.floors = {r: f for r, f in s.floors.items() if r >= first}
        return s.pop, t, end, gated

    def intake(self, states: list[PopSchedule]) -> None:
        """End of every round: every consumer takes in what every source that ran since it last read it
        emitted -- each source run read once; an event-driven consumer a run at every time an arrival of the
        source run could make one due."""
        for s in states:
            if not s.ins:
                continue
            read, spans = s.read_run, None
            for conn, j, min_delay in s.ins:
                src = states[j]
                if src.run_id == 0 or read.get(conn) == src.run_id:
                    continue
                read[conn] = src.run_id
                if not s.event_driven or min_delay == math.inf:
                    continue  # its own clock or its inputs' horizon runs it (inf: a connection without links)
                # every time a spike of the source's last run [ts, te) through conn could make the consumer's
                # run due, without knowing its spikes: ts + the minimum delay (exact for a source emitting at its
                # window's start), and the end of every slot an arrival in [ts + min delay, te + max delay] can
                # land in (a run there the first to deliver it) -- each with its earliest spike (a slot's start,
                # at least ts + the minimum delay). A span already noted this round, the same notes: skipped
                # (sources running together through one delay -- Brunel's every connection)
                ts, te = src.window
                lo, hi = ts + min_delay, te + s.max_delays[conn]
                if spans is None:
                    spans = set()
                elif (lo, hi) in spans:
                    continue
                spans.add((lo, hi))
                s.note_run_time(lo, lo)
                w = s.slot_width
                for k in range(math.floor(lo / w + 1e-9), math.floor(hi / w + 1e-9) + 1):
                    s.note_run_time(round((k + 1) * w, 12), max(round(k * w, 12), lo))
        # (the spikes themselves: the fused kernel's pull takes them in at the consumer's next run, straight
        # from the sources' histories)


def _check_schedulable(pop) -> None:
    """An update() population needs a clock: its own timestep, its outgoing connections' smallest delay (a
    source), or inputs bounding how far it may integrate."""
    if pop.has_autonomous_dynamics and not pop.incoming and pop._own_timestep() is None:
        raise ValueError(
            f"{type(pop.instance).__name__} population has update() dynamics but "
            f"neither an explicit timestep, nor incoming connections, nor outgoing ones with a nonzero "
            f"delay, so nothing determines how far each update may integrate: set population.timestep."
        )

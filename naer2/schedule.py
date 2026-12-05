"""
Run schedules: everything a run of a population's fused kernel needs that its runtime doesn't hold itself --
its run id and round, the ring slots it delivers, its window, whether it is gated -- as data the kernel
reads (fused.py: _run_entry), not as launch arguments. So a launch passes the same arguments every time but
the entry's index, and a planned window of runs can be filled ahead (and captured, replayed).

One entry is RUN_WORDS int32 words:
  [run id, round id, first slot delivered (k_lo), last slot delivered (k_hi), t_start (float32 bits),
   t_end (float32 bits), gated, status (-1: slot run id mod the runtime's status slots; else the run's
   offset in words in a captured window's status buffer, naer2/graph.py)]

  - a direct run (PopulationRuntime.direct_params): one entry in the runtime's own pinned host schedule, its slot the
    run id mod the runtime's status slots (the kernel reads it from host memory; a slot is reused only
    once its run's status has been judged)
  - a captured window (Schedule, from Network.plan: every population's runs of the window, numbered and
    their ring positions advanced on the host): the entries copied into a graph's own buffers before replay
    (naer2/graph.py)

A run too large for its ring inside a captured window stops (and every run after it), and is rerun
once the window's statuses are judged, the ring grown (naer2/sim/recovery.py: Recovery.recover).
"""

import math

import numpy as np

RUN_WORDS = 8  # (fused.py: RUN_WORDS, _run_entry)


def write_entry(row, run_id: int, round_id: int, k_lo: int, k_hi: int, t_start: float, t_end: float,
                gated: int = 0) -> None:
    """One entry into an int32 row (a numpy view of RUN_WORDS words)."""
    row[0], row[1], row[2], row[3] = run_id, round_id, k_lo, k_hi
    row[4] = np.float32(t_start).view(np.int32)
    row[5] = np.float32(t_end).view(np.int32)
    row[6], row[7] = gated, -1  # (status slot -1: the run id's, fused.py _status_slot)


class Schedule:
    """A planned window (Network.plan's launches) as run schedules, one per population: its runs numbered on
    from its runtime's run id, each run's ring slots from its ring's position advanced run by run (as
    PopulationRuntime.direct_params does it), its rounds from round0 on (default: the network's round id, the
    launches its next rounds) -- on the host (naer2/graph.py stages them).
    launches[i]: launch i's runs as (population, entry index), in the plan's order. commit() moves the
    runtimes on past the window (run ids, ring positions), as if its runs had been made one by one."""

    def __init__(self, network, launches: list, round0: int | None = None, round_times=None):
        round0 = network.round_id if round0 is None else round0
        # (each round's time, float64, as planned: where a window run in pieces resumes -- Executor.advance)
        self.round_times = np.asarray(round_times if round_times is not None else [], dtype=np.float64)
        # one pass over the launches: per runtime its runs' columns (start, end, gated, launch); then each
        # runtime's entries at once (numpy) -- what writing them run by run (write_entry) gives
        self.launches = []
        cols: dict = {}
        for i, launch in enumerate(launches):
            runs = []
            for pop, t_start, t_end, gated in launch:
                rt = pop._runtime
                c = cols.get(id(rt))
                if c is None:
                    if rt is None:
                        raise RuntimeError("Schedule: every population needs its runtime (run a round first)")
                    c = cols[id(rt)] = (rt, [], [], [], [])
                n = len(c[1])
                c[1].append(t_start)
                c[2].append(t_end)
                c[3].append(gated)
                c[4].append(i)
                runs.append((pop, n, rt.run_id + n + 1))
            self.launches.append(runs)
        self.rows, self.times, self._ends = {}, {}, {}
        for key, (rt, starts, ends, gated, launch) in cols.items():
            n = len(starts)
            times = np.empty((n, 2), dtype=np.float64)
            times[:, 0], times[:, 1] = starts, ends
            # (a run delivers the slots ending by its end -- PopulationRuntime.delivers_until; from where the
            # ring's position stands after the runs before it: the latest of its start and their k_hi + 1)
            k_hi = ((times[:, 1] + 1e-6) // rt.ring.slot_width).astype(np.int64) - 1
            k_lo = np.empty(n, dtype=np.int64)
            k_lo[0] = rt.ring.ring_pos
            k_lo[1:] = k_hi[:-1] + 1
            np.maximum.accumulate(k_lo, out=k_lo)
            rows = np.empty((n, RUN_WORDS), dtype=np.int32)
            rows[:, 0] = rt.run_id + np.arange(1, n + 1)
            rows[:, 1] = round0 + 1 + np.asarray(launch, dtype=np.int64)
            rows[:, 2], rows[:, 3] = k_lo, k_hi
            rows[:, 4:6] = times.astype(np.float32).view(np.int32)
            rows[:, 6] = gated
            rows[:, 7] = -1  # (status slot -1: the run id's, fused.py _status_slot)
            self.rows[key] = rows  # (host: [runs, RUN_WORDS] int32)
            # (the runs' (t_start, t_end) as the scheduler computed them, float64: what a periodic window
            # shifts -- its float32 entries' differences would carry their rounding into every window after,
            # naer2/periodic.py)
            self.times[key] = times
            self._ends[key] = (rt, rt.run_id + n, int(max(k_lo[-1], k_hi[-1] + 1)))
        self.runtimes = {key: c[0] for key, c in cols.items()}  # (runtime id -> runtime)
        self.n_runs = {key: len(c[1]) for key, c in cols.items()}

    def signature(self) -> tuple:
        """The window's shape: per launch, which runtimes run (in order), their entries' indices, gated --
        what a captured graph of it depends on (the entries' values don't: the kernels read them)."""
        return tuple(tuple((id(pop._runtime), i, int(self.rows[id(pop._runtime)][i, 6])) for pop, i, _ in runs)
                     for runs in self.launches)

    def commit(self) -> None:
        for rt, run_id, pos in self._ends.values():
            rt.run_id, rt.ring.ring_pos = run_id, pos


def window_slots(schedule: Schedule) -> dict:
    """Per runtime, the status slots a window needs: one per run (judged once the window is done)."""
    return {key: 1 << math.ceil(math.log2(max(n, 1))) for key, n in schedule.n_runs.items()}

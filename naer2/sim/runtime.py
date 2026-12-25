"""
A population's runtime on the fused kernel: its state, its emission history,
its rings of arrival slots, its plan of incoming connections, and the
launch of its kernel (TODO.md, runtime integration step 1).

The kernel is a FusedKernel (naer2/transpiler/templates/fused_template.py):
generated from the population's hooks, or any kernel with the same entry
signature -- one pointer per dynamic node attr, then the template's fixed
arguments, then its constexprs (+ the kernel's own, FusedKernel.consts).

  state       one [n] tensor per dynamic attr (FusedKernel.attrs), starting
              at the given values -- a given device tensor is used as is
              (Population shares its attrs' tensors); a caller may replace a
              tensor between runs (same dtype and size)
  connect()   sources (their runtimes) and the SimulationTopology of each
              connection: builds the ring, the watermarks and the plan --
              the slotted ring or queues, either for any sources (SPIKES.md)
  run()       one run over [t_start, t_end) in round round_id: the sources'
              runs of earlier rounds taken in, every slot due by
              deliver_until delivered, update, send, emission -- a direct
              run, outside any network (the kernel tests' and the PD14
              harness's: tools/pd14_setup.py; a population runs through
              Network.step)
  launch()    one run's kernel launch, from its RunParams (a direct run, a
              planned one, a rerun)

Around it, in this package: its runs until known complete and their status
(ledger: naer2/sim/ledger.py), its ring's sizes following the runs' need
(sizer: sizing.py), and the device's stop word, journal and reruns
(recovery: recovery.py). Every size is a runtime value in the ring's
header: a resize keeps the compiled kernel and its launcher.

The launch: the first run per configuration goes through the JIT (and
compiles); later ones call the compiled kernel's launcher directly (~8 us
against ~50 us for the JIT's dispatch with this signature,
tools/experiments/launch_cost.py). The cache is keyed by everything that
selects the compiled variant and dropped when the buffers change.
"""

import contextlib
import ctypes
import math

import torch
import triton
from triton import knobs

from ..history import EmissionHistory
from ..ring import Ring
from ..schedule import RUN_WORDS, write_entry
from ..trace import Trace
from ..transpiler.templates.fused import FUSED_TRACE_TAGS, WALK, FusedPlan
from .ledger import Ledger, RunParams
from .recovery import recovery
from .sizing import RingSizer


def _direct_launch(kernel, n_programs, consts):
    """A compiled kernel's launcher, called directly with its runtime
    arguments (consts: the constexprs' values, in signature order -- they
    come last)."""
    run, function, packed = kernel.run, kernel.function, kernel.packed_metadata
    get_stream = triton.runtime.driver.active.get_current_stream
    device = torch.cuda.current_device()

    def launch(args, stream=None):
        stream = stream if stream is not None else get_stream(device)
        enter, leave = knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook
        meta = kernel.launch_metadata((n_programs, 1, 1), stream, *args, *consts) if enter or leave else None
        run(n_programs, 1, 1, stream, function, packed, meta, enter, leave, *args, *consts)

    return launch


def _memory_halves(props) -> int:
    """The parts a multiprocessor's shared memory comes in, each as large as the device properties say, a program's
    within one: 2 on AMD's RDNA (gfx10 on: a work-group processor, two compute units' 64 KiB -- the driver counts
    one; measured on the 780M: tools/experiments/occupancy_lds.py), else 1."""
    return 2 if torch.version.hip and props.major >= 10 else 1


def _resident(compiled, props) -> int:
    """The programs of a compiled kernel resident at once on one multiprocessor: the driver's own count --
    registers, threads and shared memory with what it reserves a program, which a quotient of the sizes misses."""
    compiled.run  # (loads the kernel, if it isn't yet: its function, registers and spills are there only then)
    if torch.version.hip:
        from triton.backends.amd.driver import _get_path_to_hip_runtime_dylib
        query = ctypes.CDLL(_get_path_to_hip_runtime_dylib()).hipModuleOccupancyMaxActiveBlocksPerMultiprocessor
    else:
        query = ctypes.CDLL("libcuda.so.1").cuOccupancyMaxActiveBlocksPerMultiprocessor

    def count(shared):
        n = ctypes.c_int(0)
        error = query(ctypes.byref(n), ctypes.c_void_p(compiled.function),
                      compiled.metadata.num_warps * props.warp_size, ctypes.c_size_t(shared))
        if error:
            raise RuntimeError(f"the driver's count of resident programs: error {error}")
        return n.value

    halves = _memory_halves(props)
    fit = halves * count(compiled.metadata.shared)
    return fit if halves == 1 else min(fit, count(0))  # (0: the registers and threads alone, not halved)


def _options_for(resident: int, num_warps: int, props) -> dict | None:
    """The compile options that leave each thread the registers it has with so many programs resident on a
    multiprocessor (None: more than it can hold): its warps spread over 4 schedulers, each its own registers --
    AMD's SIMDs, NVIDIA's partitions. AMD: the waves a SIMD; NVIDIA: the registers a thread."""
    warps = -(-resident * num_warps // 4)
    if warps * 4 * props.warp_size > props.max_threads_per_multi_processor:
        return None
    if torch.version.hip:
        return {"waves_per_eu": warps}
    cap = props.regs_per_multiprocessor // (4 * warps * props.warp_size) // 8 * 8  # (given out in units of 8)
    return {"maxnreg": cap} if cap >= 16 else None  # (16: ptxas' least)


def compile_options(compile, n_programs: int, waves_per_eu: int, maxnreg: int | None, device) -> dict:
    """The backend's compile options of a kernel launched as n_programs programs. compile(options): the kernel
    compiled with them, nothing launched (Triton's warmup: cached).

    waves_per_eu (AMD) or maxnreg (NVIDIA) where set. Else fewer registers only where they make room for free: a
    compiler may allocate more than a kernel needs (ptxas, Brunel: 128 or 160 on small changes -- 4 programs a
    multiprocessor of the 4090 or 3). So where the programs don't all fit on this device at once and registers are
    what limits them, the kernel is compiled again for one more program a multiprocessor, and that one taken if
    more do fit and it spills no more -- repeated while it helps. What fits is asked of the device at hand: a small
    one, holding few programs, gets further than a large one, where they may all fit as compiled."""
    if device.type != "cuda":
        return {}
    if torch.version.hip and waves_per_eu:
        return {"waves_per_eu": waves_per_eu}
    if not torch.version.hip and maxnreg:
        return {"maxnreg": maxnreg}
    props = torch.cuda.get_device_properties(device)
    options: dict = {}
    best = compile(options)
    fit = _resident(best, props)
    in_memory = _memory_halves(props) * (props.shared_memory_per_multiprocessor // max(best.metadata.shared, 1))
    while 0 < fit < in_memory and fit * props.multi_processor_count < n_programs:
        tighter = _options_for(fit + 1, best.metadata.num_warps, props)
        if tighter is None:
            break
        other = compile(tighter)
        room = _resident(other, props)
        if other.n_spills > best.n_spills or room <= fit:
            break
        options, best, fit = tighter, other, room
    return options


def _warp_cap(device) -> int:
    """The most warps a program gets by default: 4, on every device for now (a per-device choice -- an
    autotuning at startup -- is a later feature, TODO.md). Measured: PD14 at G=256 replayed from captured
    windows on the 4090 ~29 us a round at 4 warps against ~35-40 at 8 (4 warps: a round's 309 programs all
    resident at once, 4 a multiprocessor by registers; 8: 2, the rest a second wave -- tools/pd14_occupancy.py);
    the 780M ~425 us stepped at 4 against ~470 at 8. The RX 6600 (14 WGPs) was faster at 8 when stepped
    (~280 us a round against ~465 at 4, host-bound): its loss, until the warps are chosen per device."""
    return 4


class PopulationRuntime:
    """See the module docstring. kernel: a FusedKernel; n: the population's
    size; state: initial values per dynamic attr (a scalar or an [n]
    tensor; default 0)."""

    def __init__(self, kernel, n: int, group_size: int = 256, depth: int = 3, device="cuda",
                 state: dict | None = None, history_cap: int | None = None):
        self.kernel, self.n, self.group_size, self.device = kernel, n, group_size, torch.device(device)
        self.n_groups = -(-n // group_size)
        self.state = {}
        for a in kernel.attrs:
            v = (state or {}).get(a, 0.0)
            if isinstance(v, torch.Tensor):  # used as is (shared with its owner) once on the device, any dtype
                if v.shape != (n,):
                    raise ValueError(f"state '{a}' must have shape ({n},), not {tuple(v.shape)}")
                self.state[a] = v if v.device == self.device else v.to(self.device)
            else:
                self.state[a] = torch.full((n,), float(v), device=self.device)
        # depth from the scheduler (naer2/history.py); history_cap: the spikes a run can emit (default: one per
        # neuron -- D-3: more where neurons fire inside delivery)
        # (a region per program, merged once by the run's last program -- a uniform producer's concatenated:
        # history.py)
        self.history = EmissionHistory(n, depth, self.device, cap=history_cap, group_size=group_size,
                                       uniform=kernel.uniform_emission)
        self.run_id = 0
        self.stream_block, self.unroll = WALK["stream"], WALK["unroll"]
        # delivery's owner lists (fused.py _walk_batch, SPIKES.md: one delivery): the neurons sharing one list, a
        # power of 2 up to a warp's; None: the layout's default (_owner_width)
        self.owner_width: int | None = None
        self.waves_per_eu = 0  # AMD: waves a SIMD the registers are allocated for (0: compile_options)
        self.max_warps: int | None = None  # a program's warps at most (None: the device's cap, _warp_cap)
        # per-link attr slots staged in the inbox (D-7) -- every one, or none: only each entry's reference, the
        # slots loaded through it at receive; None: every one where the program fits the device's shared memory,
        # else references (connect: _direct_slots)
        self.direct_slots: int | None = None
        self._nd = 1
        self.maxnreg: int | None = None  # NVIDIA: registers per thread at most (None: compile_options)
        self.seed = 0  # random.*'s stream (the population's own seed: Population.seed)
        self.trace = None
        self.overrun = torch.zeros(1, device=self.device, dtype=torch.int32)
        self.ring_pos_on_device = False  # (its delivery position the device's: after a window's gated runs --
        # they decide what they deliver; read back when needed, sync_ring_pos)
        self._launchers = {}
        self.recovery = recovery(self.device)
        self.ledger = Ledger(self, self.n_groups, self.device)
        self.sizer = RingSizer()
        signature = kernel.kernel.params
        self._constexpr_names = [p.name for p in signature if p.is_constexpr]
        self.connect([], [], n_slots=1)
        self.recovery.runtimes.add(self)

    @property
    def uniform_emission(self) -> bool:
        return self.kernel.uniform_emission

    def connect(self, sources: list, topologies: list, n_slots: int, slot_width: float = 0.1, log_cap: int = 0,
                arena: tuple[int, int] | None = None, min_delays: list[float] | None = None, queues: bool = False):
        """arena: (block, blocks per group) of the ring (Ring; default: 256-record blocks, the smallest arena --
        a block a slot and one more -- grown to the runs' need). min_delays: per connection its minimum
        delay as the host schedules with it (a gated run's due time; default 0). queues: a queue per connection
        (n_slots: the connections; fused.py _pull, QUEUES); else the slotted ring (any sources: fused.py _pull). log_cap: the delivery log's records (a development aid; 0: none)."""
        self.ledger.judge_pending(wait=True)  # (the old ring's)
        self.queues = queues
        self.ring = Ring(self.n_groups, n_slots, slot_width, self.device,
                         arena or (256, n_slots + 1), queues=queues)
        self.wmark = torch.full((self.n_groups,), -math.inf, device=self.device)
        self.plan = FusedPlan([s.history for s in sources], topologies, self.n_groups, self.device,
                              min_delays=min_delays)
        # the event state (fused.py: _gate_skip, _ev_close): per run parity the delivery position, the runs
        # made, per group its first slot still holding records
        self.ev = torch.full((2, 2 + self.n_groups), 2147483647, device=self.device, dtype=torch.int32)
        self.ev[:, :2] = 0
        self.log_cap = log_cap
        self.log = torch.zeros(1 + 5 * max(log_cap, 1), device=self.device, dtype=torch.int32)
        self._launchers = {}  # new buffers (their sizes are part of the AMD backend's specialization)
        self.sizer.reset()
        self._nd = self._direct_slots()

    def _direct_slots(self) -> int:
        """ND, the per-link attr slots the kernel stages in the inbox (D-7): direct_slots where set (0 .. NA; between,
        the first staged, the rest through each entry's reference); else NA -- every one staged, the faster (PD14
        split in 2 to 10 attrs: staged 20.3 to 49.0 us a round, referenced 35.7 to 55.4 -- each walk step waits out
        its references' loads) -- unless that program needs more shared memory than the device gives one: then 0,
        only each entry's reference (its link and source word), the slots loaded through it at receive. One attr:
        always staged."""
        na = getattr(self.kernel, "n_attr_slots", 1)
        if na <= 1 or self.device.type != "cuda":
            return min(na, 1)  # (0: no attr read -- nothing staged)
        if self.direct_slots is not None:
            return max(0, min(int(self.direct_slots), na))
        props = torch.cuda.get_device_properties(self.device)
        most = (getattr(props, "shared_memory_per_block_optin", 0) or getattr(props, "shared_memory_per_block", 0)
                or 65536)
        return na if self._compiled(na, self._warps(None)).metadata.shared <= most else 0

    def _compiled(self, nd: int, num_warps: int):
        """The kernel compiled with nd attr slots staged directly (Triton's warmup -- cached, the chosen one reused
        at the first launch), nothing launched."""
        sched = torch.zeros(1, RUN_WORDS, dtype=torch.int32, device=self.device)
        args, _ = self.launch_args(self.entry_params(sched, 0, 0, num_warps))
        consts = dict(self.constexprs(num_warps), ND=nd)
        opts = {"waves_per_eu": self.waves_per_eu} if torch.version.hip else (
            {"maxnreg": self.maxnreg} if self.maxnreg else {})
        return self.kernel.kernel.warmup(*args, **consts, num_warps=num_warps, grid=(self.n_groups,), **opts)

    # ---- running

    def run(self, t_start, t_end, deliver_until=None, round_id=None, num_warps=None, stream=None):
        """One run over [t_start, t_end) in round `round_id` (default: the
        run id): take in what the sources emitted in earlier rounds, deliver
        every ring slot that ends by `deliver_until` (default t_end), update,
        send, emit. stream: a torch.cuda.Stream to launch on (default: the
        current one). num_warps: default one lane per neuron, up to 8 warps;
        never more lanes than the group has neurons (see _warps)."""
        self.start(self.direct_params(t_start, t_end, deliver_until, round_id, num_warps), stream)

    def direct_params(self, t_start, t_end, deliver_until=None, round_id=None, num_warps=None,
                      gated: int = 0) -> RunParams:
        """The next run's launch from the direct schedule (run()'s): its entry written into its status slot's
        row of the ledger's pinned host schedule (the slot judged free first), the run id and the ring's
        delivery position moved on (after a window's gated runs: the device's first, sync_ring_pos). gated:
        its kernel decides whether it delivers, so the delivery position comes back from the device before it
        is used next."""
        num_warps = self._warps(num_warps)
        self.ledger.judge_pending(wait=False)
        if self.ring_pos_on_device:
            self.settle()
            self.sync_ring_pos()
        self.ledger.free_slot()  # (the slot this run's kernel writes)
        self.run_id += 1
        k_lo, k_hi = self.ring.ring_pos, self.delivers_until(deliver_until if deliver_until is not None else t_end)
        slot = self.ledger.slot(self.run_id)
        write_entry(self.ledger.sched_np[slot], self.run_id, round_id if round_id is not None else self.run_id,
                    k_lo, k_hi, t_start, t_end, gated)
        self.ring.ring_pos = max(k_lo, k_hi + 1)
        self.ring_pos_on_device = gated != 0
        return RunParams(self.ledger.sched_host, slot, self.run_id, num_warps, self._state())

    def entry_params(self, sched: torch.Tensor, i: int, run_id: int, num_warps=None, status=None) -> RunParams:
        """A planned run's launch (RunParams): entry i of schedule sched; status: where the kernel writes its
        status (None: the ledger's host slots)."""
        return RunParams(sched, i, run_id, self._warps(num_warps), self._state(), status)

    def _state(self) -> tuple:
        return tuple(self.state[a] for a in self.kernel.attrs)

    def start(self, params: RunParams, stream=None) -> None:
        """A run launched and kept until known complete: its status slot judged free, the launch, the run
        pending and journaled for a rerun (Ledger.launched)."""
        self.ledger.free_slot()
        self.launch(params, stream)
        self.ledger.launched(params)

    def launch(self, params: RunParams, stream) -> None:
        """One run's kernel launch (run(): the direct schedule; a planned window: naer2/schedule.py; a rerun:
        Recovery.recover)."""
        args, aligned = self.launch_args(params)
        num_warps = params.num_warps
        key = self._variant(num_warps)
        launch = self._launchers.get(key)
        if launch is not None and aligned:
            launch(args, stream.cuda_stream if stream is not None else None)
        else:
            consts = self.constexprs(num_warps)
            options = compile_options(
                lambda opts: self.kernel.kernel.warmup(*args, **consts, num_warps=num_warps, grid=(self.n_groups,),
                                                       **opts),
                self.n_groups, self.waves_per_eu, self.maxnreg, self.device)
            with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
                compiled = self.kernel.kernel[(self.n_groups,)](*args, **consts, num_warps=num_warps, **options)
            if aligned:
                self._launchers[key] = _direct_launch(compiled, self.n_groups,
                                                      tuple(consts[c] for c in self._constexpr_names))

    def launch_args(self, params: RunParams) -> tuple[list, bool]:
        """One run's kernel arguments (the generated kernel's, constexprs aside: constexprs()), and whether its
        state tensors are 16-byte aligned (the specialization every call meets) -- for its own kernel (launch)
        or its share of a fused round's (naer2/fusion.py)."""
        status = params.status
        if status is None:
            status = self.ledger.status_host if self.device.type == "cuda" else self.overrun
        args = list(params.state) + [
            self.n, self.plan.plan, self.plan.n_conns, self.ring.header, self.wmark, self.overrun, self.recovery.ctl,
            status, self.ledger.slots, params.sched, params.index,
            self.ev, self.ring.slot_width, self.log, self.log_cap,
            self.history.buf, self.history.R, self.trace.buf if self.trace is not None else self.log, self.seed]
        return args, all(not (t.data_ptr() & 15) for t in params.state)

    def _variant(self, num_warps) -> tuple:
        """What selects the compiled variant, besides the plan, ring and history (fixed between connect()s)."""
        return (num_warps, self.waves_per_eu, self.maxnreg, self.stream_block,
                self.unroll, self.log_cap > 0, self.owner_width)

    def constexpr_values(self, num_warps) -> tuple:
        """constexprs() as values, in the kernel's order -- kept with the compiled launchers (cleared with them:
        a connect, a trace), not rebuilt every launch (a fused round's: naer2/fusion.py)."""
        key = ("constexprs",) + self._variant(num_warps)
        values = self._launchers.get(key)
        if values is None:
            c = self.constexprs(num_warps)
            values = self._launchers[key] = tuple(c[n] for n in self._constexpr_names)
        return values

    def constexprs(self, num_warps) -> dict:
        p2, lanes = triton.next_power_of_2, 32 * num_warps
        consts = dict(
            GROUP_SIZE=self.group_size, K=self.history.K, SK=self.plan.K, KP=p2(self.plan.K),
            N_SLOTS=self.ring.n_slots,
            LOG=self.log_cap > 0, STREAM=self.stream_block, U=self.unroll,
            SPT=max(self.group_size // lanes, 1), NUM_WARPS=num_warps, MAX_CONNS=p2(max(self.plan.n_conns, 1)),
            NSP=p2(self.ring.n_slots),
            TRACE=self.trace.level if self.trace is not None else 0,
            TRACE_CAP=self.trace.cap if self.trace is not None else 1,
            BLOCK=self.ring.block,
            QUEUES=self.queues,
            OW=self._owner_width(num_warps),
            GS=p2(self.n_groups),  # (its own programs: a run's merge, fused.py _merge_run)
            ND=self._nd,  # (attr slots staged in the inbox: _direct_slots)
            **self.kernel.consts)
        return {c: consts[c] for c in self._constexpr_names if c in consts}

    def _owner_width(self, num_warps: int) -> int:
        """Delivery's owner width (fused.py _walk_batch): owner_width, else the layout's default -- queues a
        neuron's inbox (1), a slotted ring a warp's list (its neurons: the per-warp walk it had)."""
        npw = max(self.group_size // num_warps, 1)
        ow = self.owner_width if self.owner_width is not None else (1 if self.queues else npw)
        if ow < 1 or ow & (ow - 1) or ow > npw:
            raise ValueError(f"owner_width {ow}: a power of 2 up to a warp's neurons ({npw})")
        return ow

    def _warps(self, num_warps: int | None) -> int:
        """A program's warps: one lane per neuron of its group, up to max_warps (None: the device's cap,
        _warp_cap). More lanes than neurons put
        every neuron's values in several lanes (a replicated layout), and the kernel's emission then
        intermittently lost spikes (PD14 at G=64 with 4 warps: a spike's slot in the history left unwritten,
        found as the uniform contract's flag; limitations.md) -- so it isn't allowed. Fewer lanes than
        neurons serialize each lane's neurons and leave fewer waves to hide the memory round trips: PD14 on
        the RX 6600 in quiet activity, G=256 at 4 warps ~465 us a round (GPU-bound), at 8 ~280 (host-bound);
        G=512 at 16 warps ~620 (1024-thread programs: fewer resident per CU). Where more warps stop paying
        depends on the device (_warp_cap)."""
        cap = self.max_warps if self.max_warps is not None else _warp_cap(self.device)
        most = max(1, min(cap, self.group_size // 32))
        if num_warps is None:
            return most
        if 32 * num_warps > self.group_size and num_warps > 1:
            raise ValueError(f"{num_warps} warps are more lanes than a group of {self.group_size} neurons "
                             f"(at most {most}: a replicated layout loses spikes, see PopulationRuntime._warps)")
        return num_warps

    def ran(self, blocks: int, lost: int, run_id: int, n_runs: int, need=None) -> None:
        """(Ledger.judge) n_runs runs complete, run_id the last: the ring follows their need (RingSizer.follow;
        lost: their lost bits -- links lost, raised by check()); a resize wanted is applied now, the device
        drained (Recovery.resize)."""
        if self.sizer.follow(self.ring, blocks, run_id, n_runs, need):
            self.recovery.resize()

    # ---- the device's positions (readbacks)

    def runs_made(self, run_id: int | None = None) -> int:
        """The runs this runtime's kernels made up to run run_id (default its run id: every run launched -- mid-
        window the device's last: Network.runs_made) -- a skipped gated run doesn't count; a sync."""
        run_id = self.run_id if run_id is None else run_id
        return int(self.ev[(run_id + 1) % 2, 1]) if run_id else 0

    def sync_ring_pos(self) -> None:
        """The ring's delivery position from the device (after gated runs: only their kernels know which ran;
        a sync)."""
        self.ring.ring_pos = int(self.ev[(self.run_id + 1) % 2, 0])
        self.ring_pos_on_device = False

    def delivers_until(self, t: float) -> int:
        """The last ring slot a run delivering up to time t delivers (its slots end by t)."""
        return int((t + 1e-6) // self.ring.slot_width) - 1

    # ---- settling, checking

    def settle(self) -> None:
        """Before reading what runs wrote (on the host): every runtime's runs complete -- a stopped one rerun
        (Recovery.settle)."""
        if self.device.type == "cuda":
            self.recovery.settle()

    def check(self) -> None:
        """Judge every run's ring status (waiting for them: settle(); a
        stopped run rerun), then raise on what remains flagged: far-future
        arrivals, the uniform contract, history overrun."""
        self.settle()
        self.ring.check()
        if int(self.overrun[0]):
            raise RuntimeError("a consumer fell behind a source's emission history: a run was overwritten "
                               "before it was read (raise the history depth K)")
        if int(self.history.overflow[0]):  # (D-3: a neuron can fire more than once a run, inside delivery)
            h = self.history
            raise RuntimeError(f"a run emitted more than its history's {h.cap} spikes ({h.cap / max(self.n, 1):.3g} "
                               f"a neuron): the rest were lost. A neuron can fire more than once a run -- inside "
                               f"delivery (D-3), or over an event-driven run's long window (up to its input bound). "
                               f"Set the population's history_cap: the spikes one run can emit")

    # ---- inspection

    def set_trace(self, cap: int | None = 1024, level: int = 1):
        """Stamp the following runs (naer2/trace.py); level 2 also inside the pull, 3 inside the append; None: stop."""
        self.trace = Trace(self.n_groups, cap, self.device, level=level) if cap else None
        self._launchers = {}

    def traced(self) -> list[dict]:
        return self.trace.decode(FUSED_TRACE_TAGS)

    def deliveries(self) -> list[tuple[int, float, int, int, int]]:
        """The delivery log, in log order: (slot, e, connection, source, target)."""
        self.settle()
        n = min(int(self.log[0]), self.log_cap)
        rec = self.log[1:1 + 4 * self.log_cap].view(-1, 4)[:n].tolist()
        e = self.log[1 + 4 * self.log_cap:].view(torch.float32)[:n].tolist()
        return [(k, ei, c, s, t) for (k, c, s, t), ei in zip(rec, e)]

    def emitted(self) -> list[tuple[float, int]]:
        """The last run's spikes, [(e, node)] in flat-list order."""
        self.settle()
        return self.history.spikes(self.run_id)

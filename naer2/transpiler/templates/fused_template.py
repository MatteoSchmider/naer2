"""
Generates a population's fused kernel from its hooks: the entry and the
receive function around the fixed template (naer2/transpiler/templates/
fused.py) -- see TODO.md for the decisions (D-n) it follows; a small
hand-written one: test/fused_reference.py.

  entry    one <attr>_ptr per dynamic node attr, then the template's fixed
           arguments; _pull; the attrs receive (or a per-delivery send)
           touches loaded as the state tuple; _deliver with the generated
           receive; the remaining attrs loaded; update then send (time =
           t = t_end); every dynamic attr stored; each n2.spike() site
           flushed with _emit_spikes, then _emit_close
  receive  _receive(state, hit, time, w, srcword) -> state: the transpiled
           receive rooted at hit, edge.<attr> = w (the connection's per-link
           attrs, a slot each: w, or w[a] -- NA slots, the most any variant
           reads, D-7), plus send where a delivery can change its outcome
           (D-2). Connections with different receive code (D-6: ports, per-link
           or constant edge attrs) are variants: the plan numbers them grouped
           by variant (FusedKernel.conn_order), and each variant's code runs
           masked to the lanes whose link is one of its connections (by
           srcword's connection id: fused.py, SRC)

Hook bodies go through HookTranspiler, then
GluonTransformer (tl -> gl). n2.spike() lowers to a fire mask and an
emission-time tensor per site (bare: t_start, D-4), flushed after send;
inside delivery (receive, a send after every delivery: D-3) straight into
the run's history (fused.py _emit_delivered; bare: the delivery time).
UNIFORM_EMISSION holds when every site is bare and none is inside
delivery. Not supported yet (NotImplementedError, each with its decision):
edge forward hooks (HOOK(forward)), source.x (D-10), edge backward (D-11).
Receive's time follows the incoming delays (D-1, BRUNEL.md): the
constexprs T_A, T_C, T_B (Population._delivery_time).
"""

import ast
import atexit
import importlib.util
import itertools
import pathlib
import shutil
import textwrap
import tempfile

from ..analyzers.used_members import ReadMemberFinder, UsedMemberFinder
from ..context import TranspilerContext
from ..hook_transpiler import HookTranspiler
from ..transformers import GluonTransformer, MaskAliasTransformer, TargetMaskTransformer

_STMTS = lambda src: ast.parse(src).body

# the entry's fixed arguments after the node attrs' pointers (the template's phases take them)
# (a run's own values -- run id, round, the slots it delivers, its window -- come from its schedule entry,
# sched[sched_i]: fused.py _run_entry, naer2/schedule.py -- sched_i < 0: from a captured window's round counter,
# _entry_index; the status slot the entry's, else the run id mod
# n_status: fused.py _status_slot)
# (seed: the population's own, for random.*: RandomLoweringTransformer)
FIXED_ARGS = ("n_neurons", "plan", "n_conns", "ring", "wmark_ptr", "oflags", "ctl", "status", "n_status", "sched",
              "sched_i", "ev", "slot_width", "log_ptr", "log_cap", "history", "hist_cap",
              "trace_ptr", "seed")
CONSTEXPRS = ("GROUP_SIZE", "K", "SK", "KP", "N_SLOTS", "LOG", "STREAM",
              "U", "SPT", "NUM_WARPS", "MAX_CONNS", "NSP", "TRACE",
              "TRACE_CAP", "BLOCK", "T_A", "T_C", "T_B", "QUEUES", "OW", "GS", "ND")
DO_NOT_SPECIALIZE = ("n_neurons", "n_conns", "n_status", "sched_i", "log_cap", "hist_cap", "seed")


def _float_constant(node) -> bool:
    """Whether an expression is a float made of number literals alone (0.1, -0.5, 2 * 0.1)."""
    if any(not isinstance(n, (ast.Constant, ast.UnaryOp, ast.BinOp, ast.operator, ast.unaryop)) or
           (isinstance(n, ast.Constant) and type(n.value) not in (int, float)) for n in ast.walk(node)):
        return False
    return isinstance(eval(compile(ast.Expression(node), "<constant>", "eval")), float)


def _lift_constants(bodies: list) -> tuple | None:
    """Bodies (statement lists) alike but for float constants: (one body, _c0, _c1, ... in place of those that
    differ, [each one's source per body]) -- None where anything else differs. A constant expression is lifted
    whole: computed as the variant's own code would."""
    lifted = []

    def same(nodes):
        first = nodes[0]
        if isinstance(first, ast.AST):
            if all(isinstance(n, ast.expr) and _float_constant(n) for n in nodes):
                sources = [ast.unparse(n) for n in nodes]
                if len(set(sources)) == 1:
                    return first
                if sources not in lifted:
                    lifted.append(sources)
                return ast.copy_location(ast.Name(f"_c{lifted.index(sources)}", ast.Load()), first)
            if any(type(n) is not type(first) for n in nodes):
                raise ValueError
            node = type(first)(**{f: same([getattr(n, f, None) for n in nodes]) for f in first._fields})
            return ast.copy_location(node, first)
        if isinstance(first, list):
            if any(not isinstance(n, list) or len(n) != len(first) for n in nodes):
                raise ValueError
            return [same(list(ns)) for ns in zip(*nodes)]
        if any(type(n) is not type(first) or n != first for n in nodes):
            raise ValueError
        return first

    try:
        return same(bodies), lifted
    except ValueError:
        return None


class _SpikeSites:
    """The fused lowering of n2.spike(): each site's fire mask and emission
    time, kept as _fire<k> / _e<k> for the entry to flush after send; inside
    delivery (D-3) each site emits right there (_emit_delivered: receive's
    ectx and nodes)."""

    def __init__(self, where: str):
        self.where = where  # "final" (update / send after update) or "delivery"
        self.sites: list[bool] = []  # per site: bare (the flushed ones, _fire<k> / _e<k>)
        self.loop_sites: list[bool] = []  # per site inside a while loop (emitted where it stands): bare

    def __call__(self, mask: str, time_expr: str, bare: bool, in_loop: bool = False) -> list[ast.stmt]:
        if self.where == "delivery":
            self.sites.append(False)  # (a spike at the delivery's time: never the window's start)
            return _STMTS(f"_emit_delivered({mask}, ({time_expr}), nodes, ectx)")
        if in_loop:  # (fires any number of times: into the history at once, D-3)
            self.loop_sites.append(bare)
            return _STMTS(f"_emit_spikes({mask}, ({time_expr}) + gl.zeros([GROUP_SIZE], gl.float32, layout=LN), "
                          f"offs, pid, n_groups, history, hist_cap, run_id, K, SPT, NUM_WARPS)")
        k = len(self.sites)
        self.sites.append(bare)
        return _STMTS(f"_fire{k} = {mask}\n_e{k} = ({time_expr}) + gl.zeros([GROUP_SIZE], gl.float32, layout=LN)")


def attr_stride(n_slots: int) -> int:
    """A link's attr block's stride for n_slots attr slots (D-7): the slots, rounded up to a multiple of 4 past two
    -- every block's start aligned to the kernel's vector loads (fused.py _slots_at: the same rule)."""
    return n_slots if n_slots <= 2 else -(-n_slots // 4) * 4


class FusedKernel:
    """A generated fused kernel: its source, the loaded entry, and what the
    runtime needs to call it -- the dynamic attrs in argument order, which
    of them the receive state holds, the per-link attrs each connection's
    receive reads (edge_attrs, conn_order; edge_attr: the first variant's
    first), and whether its emission is uniform."""

    def __init__(self, source: str | None, kernel, attrs: list[str], state_attrs: list[str], edge_attr: str | None,
                 uniform_emission: bool, consts: dict | None = None, conn_order: list[int] | None = None,
                 edge_attrs: list | None = None, n_variants: int = 1, n_attr_slots: int = 1):
        self.source, self.kernel = source, kernel
        self.attrs, self.state_attrs, self.edge_attr = attrs, state_attrs, edge_attr
        self.uniform_emission = uniform_emission
        self.consts = dict(consts or {})  # constexprs of the kernel's own, beyond the template's
        # the plan's connections: the population's incoming ones in this order (grouped by receive variant), each
        # its per-link attrs staged, slot by slot (a tuple; () its receive reads none) -- Population._ensure_runtime;
        # n_attr_slots the most of them (NA, D-7)
        self.conn_order = conn_order
        self.edge_attrs = edge_attrs
        self.n_variants = n_variants
        self.n_attr_slots = n_attr_slots
        self.attr_stride = attr_stride(n_attr_slots)  # (each link's block: its slots, padded -- topology stride)


class FusedKernelTemplate:
    """Builds a population's FusedKernel (see the module docstring)."""

    def __init__(self, population):
        self.pop = population

    # ------------------------------------------------------------------ hooks

    def _context(self) -> TranspilerContext:
        pop = self.pop
        return TranspilerContext(
            static_attrs={k: v for k, v in pop.instance.__dict__.items() if k not in pop.dynamic_attrs},
            dynamic_attrs=pop.dynamic_attrs,
        )

    def _variants(self) -> list:
        """The receive variants of the incoming connections, in order of first appearance: [(hook, a connection
        of it, its per-link attrs (a tuple, its slots' order), [its connections' indices in incoming])] --
        connections share one where
        their receive hook, per-link attr, edge constants (baked into the code) and fabric map agree (D-6)."""
        if not self.pop.incoming:
            # no connections in the DSL (a runtime wired up with topologies directly): the node's default
            # receive, every edge.<x> it reads a per-link attr
            hook = self.pop.node.receive.get("receive")
            if hook is None:
                return [(None, None, (), [])]
            if UsedMemberFinder(hook.ast, "source").run():
                raise NotImplementedError("source.<attr> in receive is unsupported for now (TODO.md, D-10)")
            return [(hook, None, tuple(sorted(UsedMemberFinder(hook.ast, "edge").run())), [])]
        groups: dict = {}
        for i, conn in enumerate(self.pop.incoming):
            if conn.fabric.dynamic_scalars:
                raise NotImplementedError(
                    f"edge attrs {sorted(conn.fabric.dynamic_scalars)} are assigned by the edge's hooks and given one "
                    f"value for every link: shared, it needs one value in memory, read and written atomically -- "
                    f"not supported yet (TODO.md, scalar dynamic attrs); give it a per-link tensor")
            forward, backward = conn.fabric.edge.get("forward"), conn.fabric.edge.get("backward")
            if forward is not None and forward.assigned_members:
                raise NotImplementedError("edge forward hooks aren't generated yet: they run on link lanes while "
                                          "staging (TODO.md, HOOK(forward), D-7 / D-8)")
            if backward is not None and backward.assigned_members:
                raise NotImplementedError("edge backward hooks are out of scope for now (TODO.md, D-11)")
            hook = self.pop.node.receive.get(conn._target_port or "receive")
            if hook is None:
                groups.setdefault((None,), [None, conn, (), []])[3].append(i)
                continue
            if UsedMemberFinder(hook.ast, "source").run():
                raise NotImplementedError("source.<attr> in receive is unsupported for now (TODO.md, D-10)")
            edge_rename = {hook_name: real for real, hook_name in (conn._fabric_map or {}).items()}
            used = {edge_rename.get(n, n) for n in UsedMemberFinder(hook.ast, "edge").run()}
            tensor = tuple(sorted(a for a in used if a in conn.fabric.tensor_attrs))
            constants = tuple(sorted((a, conn.fabric.constant_attrs[a]) for a in used
                                     if a not in conn.fabric.tensor_attrs))
            key = (id(hook), tensor, constants, tuple(sorted((conn._fabric_map or {}).items())))
            groups.setdefault(key, [hook, conn, tensor, []])[3].append(i)
        return [tuple(g) for g in groups.values()]

    # ------------------------------------------------------------------ build

    def build(self) -> FusedKernel:
        pop, ctx = self.pop, self._context()
        attrs = list(pop.dynamic_attrs)
        send = pop.node.send
        variants = self._variants()
        # the plan's connections grouped by variant: variant v's are [bounds[v], bounds[v + 1])
        conn_order = [i for v in variants for i in v[3]]
        bounds = list(itertools.accumulate([len(v[3]) for v in variants], initial=0))
        many = len(variants) > 1
        edge_attrs = [()] * len(conn_order)
        for v, (_, _, attrs_v, _) in enumerate(variants):
            edge_attrs[bounds[v]:bounds[v + 1]] = [attrs_v] * (bounds[v + 1] - bounds[v])
        n_slots = max([len(v[2]) for v in variants] + [0])  # (NA: the most per-link attrs a variant reads; 0: none --
        # no inbox for them)
        edge_attr = next((v[2][0] for v in variants if v[2]), None)  # (one is staged at all: STAGE_W)

        # which attrs the receive state holds: those receive (and a per-delivery send) touch -- a send after a
        # delivery where the variant's receive writes what send reads
        send_reads = ReadMemberFinder(send.ast, "self").run()
        sends = [hook is not None and bool(hook.assigned_members & send_reads) for hook, *_ in variants]
        send_after_delivery = any(sends)
        touched = set()
        for hook, *_ in variants:
            if hook is not None:
                touched |= UsedMemberFinder(hook.ast, "self").run()
        if send_after_delivery:
            touched |= UsedMemberFinder(send.ast, "self").run()
        state_attrs = [a for a in attrs if a in touched]
        later = [a for a in attrs if a not in touched]

        # ---- receive (and the per-delivery send), rooted at hit; a bare n2.spike() there: at the delivery time
        # the population's own names -- its node attrs (self.x) and its hooks' locals and time parameters -- each
        # prefixed (u_x, an attr's pointer u_x_ptr) on the hook's own code, before anything is lowered: the names
        # the lowering inserts (mask, offs, time, ...) and the template's own never meet them -- every name free
        user = {a: USER_PREFIX + a for a in attrs}
        u = lambda names: [user[a] for a in names]
        prefixed = dict(self_prefix=USER_PREFIX, local_prefix=USER_PREFIX)
        parts = []  # per variant: (hook, its receive body, its staged attr, its time names, its connections)
        send_body: list[ast.stmt] = []
        delivery_sites = _SpikeSites("delivery")
        for v, (hook, conn, attrs_v, _) in enumerate(variants):
            if hook is None:
                continue
            body = HookTranspiler(hook, ctx, spike_lowering=delivery_sites, default_spike_time="time",
                                  **prefixed).emit_for_spike_loop(
                set(pop.dynamic_attrs), fabric_map=conn._fabric_map if conn else None,
                source_map=conn._source_map if conn else None,
                edge_static_attrs=conn.fabric.constant_attrs if conn else {}, source_static_attrs={})
            time_name = hook.parameter_type_to_name.get(_time_type())
            parts.append((hook, GluonTransformer().transform(body), attrs_v, [time_name] if time_name else [],
                          [(bounds[v], bounds[v + 1])] if many else None, []))
        if send_after_delivery:
            send_d = HookTranspiler(send, ctx, spike_lowering=delivery_sites, default_spike_time="time",
                                    **prefixed).emit()
            send_d = MaskAliasTransformer().transform(send_d)
            send_body = GluonTransformer().transform(TargetMaskTransformer(set(u(attrs))).transform(send_d))

        # ---- update, then send, once per run (time = t = t_end), rooted at the group's mask
        sites = _SpikeSites("final")
        final: list[ast.stmt] = []
        for h in (pop.node.update, send):
            name = h.parameter_type_to_name.get(_time_type())
            if name:  # (the hook's time: the run's end)
                final += _STMTS(f"{USER_PREFIX}{name} = t_end")
            stmts = HookTranspiler(h, ctx, spike_lowering=sites, default_spike_time="t_start", **prefixed).emit()
            final += TargetMaskTransformer(set(u(attrs)), mask="mask").transform(stmts)
        final = GluonTransformer().transform(final)

        parts = self._merged_parts(parts, len(conn_order))

        # receive and the per-delivery send as one (owner lists past one neuron: send after every link), and apart
        # (inboxes: receive every input, send once a neuron's inputs at one time are in -- fused.py _walk_batch);
        # each hook's time the delivery's. The send after a delivery: where its variant's receive writes what send
        # reads (every variant's, or theirs alone); once a time's inputs are in (_send1), where any does
        send_time = send.parameter_type_to_name.get(_time_type())
        send_part = None
        if send_body:
            ranges = None if all(sends) else [(bounds[v], bounds[v + 1]) for v, s_ in enumerate(sends) if s_]
            send_part = (send, send_body, [send_time] if send_time else [], ranges)
        recv_src = (self._receive_source("_receive", u(state_attrs), parts, send_part, n_slots)
                    + "\n\n" + self._receive_source("_receive1", u(state_attrs), parts, None, n_slots)
                    + "\n\n" + self._receive_source("_send1", u(state_attrs), [],
                                                     send_part[:3] + (None,) if send_part else None, n_slots))
        # the history: a region per program where the spikes need ordering (any non-bare site: history.py)
        uniform = all(sites.sites) and all(sites.loop_sites) and not delivery_sites.sites
        source = self._module_source(u(attrs), u(state_attrs), u(later), recv_src, final, sites.sites,
                                     stage_w=edge_attr is not None, emit_delivered=bool(delivery_sites.sites),
                                     uniform=uniform, src=many, n_slots=n_slots)
        kernel = _load(source, f"naer2_fused_{type(pop.instance).__name__}_{id(pop)}")
        # receive's time (D-1): its map from a record's emission time and slot, by the incoming delays
        t_a, t_c, t_b = pop._delivery_time()
        return FusedKernel(source, kernel, attrs, state_attrs, edge_attr,
                           uniform_emission=uniform,
                           consts=dict(T_A=float(t_a), T_C=float(t_c), T_B=float(t_b)),
                           conn_order=conn_order, edge_attrs=edge_attrs, n_variants=len(variants),
                           n_attr_slots=n_slots)

    @staticmethod
    def _merged_parts(parts: list, n_conns: int) -> list:
        """_receive_source's parts, those of one receive hook (never two ports') whose code differs in float
        constants alone (Brunel's J and -g J) as one: its body once, over all their connections, each such constant
        picked by the link's connection -- not a copy of the body a variant, each run every step (their lanes hold
        different links)."""
        merged = []
        while parts:
            hook, body, attrs, times, conns, _ = parts[0]
            alike, code = [parts[0]], (body, [])
            for p in parts[1:]:
                if conns is not None and p[0] is hook and p[2] == attrs and p[3] == times:
                    tried = _lift_constants([q[1] for q in alike] + [p[1]])
                    if tried is not None:
                        alike, code = alike + [p], tried
            parts = [p for p in parts if not any(p is q for q in alike)]
            ranges = [q[4][0] for q in alike] if conns is not None else None
            picks = [list(zip(ranges, sources)) for sources in code[1]]
            if ranges is not None and sum(hi - lo for lo, hi in ranges) == n_conns:
                ranges = None  # (every connection: no mask)
            merged.append((hook, code[0], attrs, times, ranges, picks))
        return merged

    @staticmethod
    def _receive_source(name, state_attrs, parts, send=None, n_slots=1) -> str:
        """The receive function `name`: each part (hook, body, staged attrs -- slot a its a-th: w[a], or w with one
        slot --, time names, connection ranges [lo, hi) or None: every link, constants picked by connection: _c<i>,
        [(range, source)]) rooted at hit -- with ranges, at the lanes whose link's connection id (srcword's top
        byte) is in them -- then send (hook, body, time names, [connection ranges] or None: every link)."""
        unpack = f"    ({', '.join(state_attrs)},) = state\n" if state_attrs else ""
        pack = f"    return ({', '.join(state_attrs)},)\n" if state_attrs else "    return state\n"
        signature = f"@gluon.jit\ndef {name}(state, hit, time, w, srcword, ectx, nodes):\n"
        if not parts and send is None:
            return signature + "    \"\"\"Nothing (no incoming connection carries one).\"\"\"\n    return state\n"

        def root(ranges):  # (the part's lanes: hit, of its connections)
            if ranges is None:
                return "hit"
            terms = [" & ".join(c for c in ((f"(v_conn >= {lo})" if lo else ""), f"(v_conn < {hi})") if c)
                     for lo, hi in ranges]
            return f"hit & ({' | '.join(f'({t})' for t in terms)})"

        def code(body):
            return "".join("    " + line + "\n" for stmt in body for line in ast.unparse(stmt).splitlines())

        hooks = [p[0] for p in parts] + ([send[0]] if send else [])
        lines = [f"    \"\"\"The transpiled receive ({', '.join(h.function.__qualname__ for h in hooks)}), rooted at "
                 f"hit.\"\"\"\n", unpack]
        if any(p[4] is not None or p[5] for p in parts) or (send and send[3] is not None):
            lines.append("    v_conn = (srcword >> 24) & 0xFF  # (the link's connection: its variant's range)\n")
        for hook, body, attrs_p, times, ranges, picks in parts:
            lines.append(f"    # {hook.function.__qualname__}" + (
                f": connections {', '.join(f'[{lo}, {hi})' for lo, hi in ranges)}\n" if ranges else "\n"))
            lines.append(f"    is_target = {root(ranges)}\n")
            for i, options in enumerate(picks):  # (a constant of its connection's: the last range's elsewhere)
                pick = options[-1][1]
                for (lo, hi), source in reversed(options[:-1]):
                    pick = f"gl.where((v_conn >= {lo}) & (v_conn < {hi}), {source}, {pick})"
                lines.append(f"    _c{i} = {pick}\n")
            lines += [f"    {USER_PREFIX}{t} = time\n" for t in times]
            for a, attr in enumerate(attrs_p):
                lines.append(f"    edge_{attr} = {f'w[{a}]' if n_slots > 1 else 'w'}\n")
            lines.append(code(body))
        if send is not None:
            hook, body, times, ranges = send
            lines.append(f"    # {hook.function.__qualname__}, after the delivery\n")
            lines.append(f"    is_target = {root(ranges)}\n")
            lines += [f"    {USER_PREFIX}{t} = time\n" for t in times]
            lines.append(code(body))
        return signature + "".join(lines) + pack

    @staticmethod
    def _module_source(attrs, state_attrs, later, recv_src, final, sites, stage_w=True,
                       emit_delivered=False, uniform=True, src=False, n_slots=1) -> str:
        args = ",\n    ".join([f"{a}_ptr" for a in attrs] + list(FIXED_ARGS)
                              + [f"{c}: gl.constexpr" for c in CONSTEXPRS])
        names = ", ".join([f"{a}_ptr" for a in attrs] + list(FIXED_ARGS) + list(CONSTEXPRS))
        # every node attr loaded first thing in the program, with the pull's first reads (none depends on the
        # run's entry; the population's previous run wrote them): their latency under the pull, not before
        # delivery or update -- PD14 on the 4090: ~0.8 us a round (limitations.md)
        early = "".join(f"    {a} = gl.load({a}_ptr + offs, mask=mask)\n" for a in state_attrs + later)
        state_tuple = f"({', '.join(state_attrs)},)" if state_attrs else "()"
        unpack = f"    ({', '.join(state_attrs)},) = state\n" if state_attrs else ""
        final_src = "".join("    " + line + "\n" for stmt in final for line in ast.unparse(stmt).splitlines())
        stores = "".join(f"    gl.store({a}_ptr + offs, {a}, mask=mask)\n" for a in attrs)
        flush = "".join(f"    _emit_spikes(_fire{k}, _e{k}, offs, pid, n_groups, history, hist_cap, run_id, K, SPT, "
                        f"NUM_WARPS)\n"
                        for k in range(len(sites)))
        # spikes inside delivery (D-3): the run's history slot, for receive's _emit_delivered
        ectx = "_emit_ctx(pid, n_groups, history, hist_cap, run_id, K)" if emit_delivered else "()"
        inner = f'''# the node attrs receive touches (loaded first thing): the state through delivery
state = {state_tuple}
if TRACE:
    state = _pin_first(state)
    n_ev = mark(trace, n_ev, 1, 0, TRACE_CAP)
state, n_ev = _deliver(state, pid, n_groups, plan, n_conns, ring, k_lo, k_hi, offs, lane, mask, log_ptr,
                       log_cap, trace, n_ev, {ectx}, _receive, GROUP_SIZE, N_SLOTS,
                       STREAM, U, SPT, NUM_WARPS, MAX_CONNS, LOG, TRACE,
                       TRACE_CAP, BLOCK, {stage_w}, T_A, T_C, T_B, QUEUES, t_end, _receive1, _send1, OW, {src}, {n_slots}, ND)
{textwrap.dedent(unpack)}# (the run's entry re-read for what follows delivery -- not held through it: values from the program's start
# to its end held its registers up, tools/kernel_regs.py)
run_id, round_id, _k_lo, k_hi, _t_start, t_end, _gated = _run_entry(sched, sched_i)
t = t_end
time = t_end
# update, then send
{textwrap.dedent(final_src)}
{textwrap.dedent(stores)}
{textwrap.dedent(flush)}'''
        body = f'''# (QUEUES: every incoming connection one delay, a queue each -- SPIKES.md)
n_ev, ok = _pull(pid, n_groups, plan, n_conns, ring, wmark_ptr, oflags, ctl, k_lo, slot_width, round_id, parity, hdrs,
                 trace, n_ev, SK, KP, MAX_CONNS, N_SLOTS, NSP, NUM_WARPS, GROUP_SIZE, TRACE, TRACE_CAP, BLOCK, QUEUES)
# (a gated run's due time, decided after its pull -- nothing it reads, the pull writes: the sources' headers,
# this run's last-read row and event state; not live through the pull)
skip, t_start = _gate_skip(gated, plan, n_conns, ev, run_id, round_id, t_start, t_end, slot_width, n_groups, SK, KP,
                           MAX_CONNS, NUM_WARPS, QUEUES)
if ok:
    if skip:  # gated, nothing due: what it took in kept (every run pulls: its sources' runs read, whatever
        pass  # Scheduler.take relies on), nothing delivered, an empty run published -- the close below
    else:
{textwrap.indent(inner, "        ")}
    # (the close's: the entry re-read, as after delivery)
    run_id, round_id, _k_lo, k_hi, _t_start, t_end, _gated = _run_entry(sched, sched_i)
    # (the run's last program merges it -- or, uniform, concatenates its regions --, once for its consumers: SPIKES.md)
    _merge_if_last(pid, n_groups, history, hist_cap, run_id, t_end, K, NUM_WARPS, GS, _UNIFORM)
    n_ev = _emit_close(pid, n_groups, history, hist_cap, run_id, round_id, t_end, trace, n_ev, K, TRACE, TRACE_CAP)
    _run_done(ring, pid, run_id)
    # (a skipped run: nothing delivered -- the slots from k_lo still pending --, not counted as made)
    _ev_close(ev, ring, pid, run_id, k_lo, gl.where(skip, k_lo - 1, k_hi), n_groups, N_SLOTS, NSP, NUM_WARPS, BLOCK,
              QUEUES, plan, n_conns, (~skip).to(gl.int32))
    fin = fin + 1
'''
        return f'''"""Generated by naer2/transpiler/templates/fused_template.py -- do not edit."""
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from naer2.trace import mark, trace_begin
from naer2.transpiler.templates.fused import (_any_lane, _deliver, _emit_close, _emit_ctx, _emit_delivered, _emit_spikes,
                                              _merge_if_last, _region_reset,
                                              _pin_first, _pull, _pull_headers,
                                              _rand, _randn, _run_done, _entry_index, _run_entry, _status_slot, _run_gate,
                                              _run_status, _gate_skip, _ev_close, _run_from, RUN_WORDS)


# its emission uniform (every spike site bare: all at the window's start) -- its regions concatenated, not merged
_UNIFORM = gl.constexpr({uniform})

{recv_src}

@gluon.jit
def fused_run(
    pid, n_groups,
    {args},
):
    """Program pid of the population's n_groups (its group): the whole run -- its own kernel's (fused_kernel), or
    one population's share of a fused round's (naer2/fusion.py)."""
    LT: gl.constexpr = gl.BlockedLayout([SPT, U], [32, 1], [NUM_WARPS, 1], [1, 0])
    LN: gl.constexpr = gl.SliceLayout(1, LT)
    n_ev = gl.to_tensor(0)
    trace = trace_ptr
    if TRACE:
        trace = trace_begin(trace_ptr, pid, TRACE_CAP)
        n_ev = mark(trace, n_ev, 0, 0, TRACE_CAP)
    # the run's entry index (a captured block's: from its window's round counter, _entry_index) -- its load
    # issued first, with the pull's first reads -- plan -> history -> run headers (_pull_headers)
    sched_i = _entry_index(sched, sched_i)
    hdrs = _pull_headers(plan, n_conns, SK, KP, MAX_CONNS, NUM_WARPS)
    lane = gl.arange(0, GROUP_SIZE, layout=LN)
    offs = pid * GROUP_SIZE + lane
    mask = offs < n_neurons
{early}
    # a run stopped (a ring too small: the host reruns what started after), or this group done already (the
    # rerun): nothing to do -- see _run_gate, _pull
    run_id, round_id, k_lo, k_hi, t_start, t_end, gated = _run_entry(sched, sched_i)
    parity = run_id % 2
    if (gated != 0) & (not QUEUES):  # a gated run delivers from where the population's last run left off (event
        # state) -- or later, where its ring holds nothing before (an idle event-driven population: _run_from)
        k_lo = _run_from(ev, parity, pid, n_groups, gl.load(ev + parity * (2 + n_groups)), k_hi, t_start, slot_width)
    fin = gl.to_tensor(0)
    if _run_gate(ring, ctl, pid, run_id):
        _region_reset(pid, n_groups, history, hist_cap, run_id, K)  # (its region's count, before it emits: history.py)
{textwrap.indent(body, "        ")}
    # this run's status slot -- its entry re-read here, at the end (not held through the run)
    run_id = gl.load(sched + RUN_WORDS * sched_i)
    _run_status(_status_slot(status, sched, sched_i, run_id, n_status, n_groups), ring, pid, run_id, fin > 0)


@gluon.jit(do_not_specialize={list(DO_NOT_SPECIALIZE)!r})
def fused_kernel(
    {args},
):
    fused_run(gl.program_id(0), gl.num_programs(0), {names})
'''


USER_PREFIX = "u_"  # a population's own names in its generated kernel (build: u_x, an attr's pointer u_x_ptr)


def _time_type():
    from ...receives import time
    return time


_MODULE_DIR: pathlib.Path | None = None
_MODULE_IDS = itertools.count()


def module_path(name: str) -> pathlib.Path:
    """Where a generated module's source goes: one directory per process (removed at exit -- the JIT reads a
    kernel's source when its function is made, nothing reads the file after), a fresh name every time."""
    global _MODULE_DIR
    if _MODULE_DIR is None:
        _MODULE_DIR = pathlib.Path(tempfile.mkdtemp(prefix="naer2-"))
        atexit.register(shutil.rmtree, _MODULE_DIR, ignore_errors=True)
    return _MODULE_DIR / f"{name}_{next(_MODULE_IDS)}.py"


def _load(source: str, name: str):
    """The generated module, written to a file (the JIT reads kernel source from one) and imported."""
    path = module_path(name)
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.fused_kernel

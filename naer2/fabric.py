import torch

from .edges import edge_types

_INTERNAL = frozenset({
    'instance', 'edge', 'dynamic_attrs', 'static_attrs', 'topology', 'state',
    'sim', '_sim_key',
})


def _scalar(value) -> bool:
    """One value for every link: a number, or a tensor of one (0-d) -- an edge attr inlined into the receive code
    (Fabric.constant_attrs), no per-link array."""
    if isinstance(value, torch.Tensor):
        return value.dim() == 0
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class Fabric:
    """
    A fully-instantiated edge bundle: type info, CSR topology, and per-link state.

    Fabric owns everything that belongs to one directed connection:
      - edge       : hook ASTs and type annotations (from the @n2.edge decorator)
      - topology   : CSR layout (source_offsets [N+1], target_indices [M]) -- the canonical
                     Topology until simulation() builds the simulation form from it, then
                     that SimulationTopology (the same interface, its canonical order rebuilt)
      - state      : per-link tensors, e.g. state['weight'] has shape [M] -- or one value for every link (a
                     scalar: conn.weight = 0.1), inlined into the receive code as a literal (constant_attrs)
      - dynamic_attrs / static_attrs : which edge attributes are per-link vs constant

    Per-link tensors are accessed as plain attributes — fabric.weight, fabric.delay —
    and are routed to fabric.state by __setattr__/__getattr__.  The reserved names
    (topology, state, instance, edge, …) behave as normal attributes.

    Topology is set by ConnectionBuilder.target() after Topology.build() completes.
    Per-link tensors are populated by the user (or a future initializer) afterwards.

    instance=None (no @n2.edge class at all) makes a bare Fabric: no forward/
    backward hooks, no dynamic/static attrs of its own. This is what lets a
    connection skip an edge class entirely for the common "just one or more
    plain per-link tensors, no learning rule" case — see
    Connection.__setattr__, which is the validated, ergonomic way to populate
    one (conn.weight = tensor(...) rather than conn.fabric.weight = ...);
    nothing loads such a tensor unless some hook actually references
    edge.<name>, exactly as for a real edge class's unused attrs.

    The connection's SimulationTopology (built once by simulation(), for
    its consumer) holds the per-link attrs the consumer's kernel reads: from
    then on they live there only, on the device in simulation order, and
    fabric.<attr> reads / assigns them in canonical order (rebuilt at each
    access: SimulationTopology._canonical).
    """

    def __init__(self, instance=None):
        if instance is not None and instance.__class__ not in edge_types:
            raise ValueError("edge needs to be decorated by the @n2.edge decorator")

        object.__setattr__(self, 'instance', instance)
        object.__setattr__(
            self,
            'edge',
            edge_types[instance.__class__] if instance is not None else {"forward": None, "backward": None},
        )
        object.__setattr__(self, 'topology', None)
        object.__setattr__(self, 'state', {})
        object.__setattr__(self, 'sim', None)
        object.__setattr__(self, '_sim_key', None)

        dynamic_attrs: dict[str, type] = {}
        if instance is not None:
            assigned = (
                self.edge["forward"].assigned_members
                | self.edge["backward"].assigned_members
            )
            for member in sorted(assigned - instance.__dict__.keys()):
                raise ValueError(f"Edge instance needs to have a member '{member}'")
            for member in instance.__dict__:  # (declaration order: deterministic code, Population's note)
                if member in assigned:
                    dynamic_attrs[member] = instance.__dict__[member].__class__

        object.__setattr__(self, 'dynamic_attrs', dynamic_attrs)
        object.__setattr__(self, 'static_attrs', {
            k: v for k, v in (instance.__dict__.items() if instance is not None else ())
            if k not in dynamic_attrs
        })

    # ------------------------------------------------------------------ derived

    @property
    def tensor_attrs(self) -> set[str]:
        """Attrs that need a real per-link tensor: assigned by forward/backward
        (dynamic_attrs), or given an explicit per-link override from outside
        (state) even though nothing in the edge code ever assigns them — e.g.
        a static synapse's weight set as conn.fabric.weight = tensor(...).

        static_attrs is computed once at __init__ from the raw instance dict
        and never updated when a later `fabric.attr = tensor` overrides one of
        those names, so it alone isn't enough to tell "needs a load" apart from
        "inline as a literal constant"; this property is the actual answer.
        """
        sim_attrs = set(self.sim.attrs) if self.sim is not None else set()
        state = {k for k, v in self.state.items() if k != "delay" and not _scalar(v)}
        return set(self.dynamic_attrs) | state | sim_attrs

    @property
    def constant_attrs(self) -> dict[str, object]:
        """One value for every link, safe to inline as AST literals: static attrs with no tensor override, and
        scalars assigned (conn.weight = 0.1) to an attr no hook of the edge assigns -- one a hook assigns needs a
        value in memory, read and written atomically (not supported yet: TODO.md, scalar dynamic attrs;
        dynamic_scalars)."""
        out = {k: v for k, v in self.static_attrs.items() if k not in self.tensor_attrs}
        for k, v in self.state.items():
            if k != "delay" and _scalar(v) and k not in self.dynamic_attrs:
                out[k] = float(v)
        return out

    @property
    def dynamic_scalars(self) -> set[str]:
        """Attrs a hook of the edge assigns, given one value for every link (a scalar): shared by every link, so
        updated atomically in memory -- not supported yet (TODO.md, scalar dynamic attrs)."""
        return {k for k, v in self.state.items() if k in self.dynamic_attrs and _scalar(v)}

    # ------------------------------------------------------------------ the simulation topology

    def simulation(self, n_targets: int, group_size: int, device, resolution: float | None = None,
                   attrs: list[str] = (), stride: int | None = None):
        """The connection's SimulationTopology (naer2/topology.py) for its
        consumer: the canonical topology restructured at the consumer's
        group size, per-link delays quantized at `resolution` (the finest
        its consumer needs, TODO.md D-12), carrying `attrs` -- the
        per-link attrs the consumer's kernel reads, the one it stages first
        (a static attr of the edge, not overridden, broadcast to every link).
        With none, no attr block (its address 0: the kernel loads nothing).
        stride: each link's attr block's columns -- the consumer kernel's
        attr slots (D-7), the ones past its attrs 0. Built once: those attrs then live there only (fabric.<attr> reads
        and assigns them in canonical order); the same call again returns
        it, a different one raises (a connection has one consumer)."""
        from .topology import SimulationTopology

        key = (n_targets, group_size, str(torch.device(device)), resolution, tuple(attrs), stride)
        if self.sim is not None:
            if key != self._sim_key:
                raise ValueError(f"the simulation topology is already built for {self._sim_key}, not {key}")
            return self.sim
        if self.topology is None:
            raise ValueError("the connection has no topology yet")
        n_links = len(self.topology)
        delay = self.state.get("delay")
        if isinstance(delay, torch.Tensor):
            if resolution is None:
                raise ValueError("a per-link delay needs the consumer's slot resolution")
            delay = delay.float()
        values = {}
        for name in attrs:
            if name in self.state:
                values[name] = torch.as_tensor(self.state[name], dtype=torch.float32).expand(n_links)
            elif self.instance is not None and name in self.instance.__dict__:
                values[name] = torch.full((n_links,), float(getattr(self.instance, name)))
            else:
                raise ValueError(f"per-link attr '{name}' has no value on {self!r}")
        reorder = {"delay": self.state["delay"]} if isinstance(delay, torch.Tensor) else None
        sim = SimulationTopology(self.topology, n_targets, group_size, device, delay=delay,
                                 resolution=resolution if isinstance(delay, torch.Tensor) else None, attrs=values,
                                 reorder=reorder, stride=stride)
        for name in values:
            self.state.pop(name, None)  # it lives in the simulation topology from now on
        if reorder:  # (a per-link delay: its values in the simulation topology's canonical order)
            self.state["delay"] = reorder["delay"]
        # the connection's topology from now on: the simulation form, standing in for the canonical one it was
        # built from (which nothing keeps)
        object.__setattr__(self, 'topology', sim)
        object.__setattr__(self, 'sim', sim)
        object.__setattr__(self, '_sim_key', key)
        return sim

    # ------------------------------------------------------------------ state routing

    def __setattr__(self, name, value):
        if name in _INTERNAL:
            object.__setattr__(self, name, value)
        elif self.sim is not None and name in self.sim.attrs:
            value = torch.as_tensor(value, dtype=torch.float32)
            if value.shape != (self.sim.n_links,):
                raise ValueError(f"'{name}' must be a tensor of {self.sim.n_links} links, one per link")
            self.sim.write(name, value)
        elif name == "delay" and self.sim is not None:
            raise ValueError("the delay is fixed once the simulation topology is built (it is its delay buckets)")
        else:
            object.__getattribute__(self, 'state')[name] = value

    def __getattr__(self, name):
        try:
            state = object.__getattribute__(self, 'state')
        except AttributeError:
            raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")
        sim = object.__getattribute__(self, 'sim')
        if sim is not None and name in sim.attrs:
            return sim.read(name)
        if name in state:
            return state[name]
        raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")

import inspect

import torch
import triton
import triton.language as tl

from .types.box import _BaseBox
from .types.points import _BasePoints
from .types.region import Region


def _make_index_fn(target_region):
    """
    Build a coordinate → linear-index function for the given target region.

    Called once per Topology.build() invocation so per-point lookup is fast:
    - Box: row-major arithmetic (O(1) per point, no memory beyond strides).
    - Points: dict lookup built upfront (O(n_target) once, O(1) per lookup).

    Returned function signature: (coords: [n, ndim] Tensor) -> [n] int64 Tensor
    """
    if isinstance(target_region, _BaseBox):
        starts  = target_region.start.clone()
        steps   = target_region.step.clone()
        sizes   = target_region.sizes.clone()
        ndim    = len(sizes)

        if ndim == 1:
            # Fast path: single dimension — skip broadcasting and the .sum() reduction.
            s0 = int(starts[0].item())
            p0 = int(steps[0].item())
            if s0 == 0 and p0 == 1:
                def to_index(coords: torch.Tensor) -> torch.Tensor:
                    if len(coords) == 0:
                        return torch.zeros(0, dtype=torch.int64)
                    return coords[:, 0].to(torch.int64)
            else:
                def to_index(coords: torch.Tensor) -> torch.Tensor:
                    if len(coords) == 0:
                        return torch.zeros(0, dtype=torch.int64)
                    return (coords[:, 0].to(torch.int64) - s0) // p0
            return to_index

        strides = torch.ones(ndim, dtype=torch.int64)
        for d in range(ndim - 2, -1, -1):
            strides[d] = strides[d + 1] * sizes[d + 1]

        def to_index(coords: torch.Tensor) -> torch.Tensor:
            if len(coords) == 0:
                return torch.zeros(0, dtype=torch.int64)
            local = (coords.to(torch.int64) - starts) // steps  # [n, ndim]
            return (local * strides).sum(dim=1)                  # [n]

        return to_index

    if isinstance(target_region, _BasePoints):
        lookup = {
            tuple(target_region.coords[i].tolist()): i
            for i in range(len(target_region))
        }

        def to_index(coords: torch.Tensor) -> torch.Tensor:
            if len(coords) == 0:
                return torch.zeros(0, dtype=torch.int64)
            return torch.tensor(
                [lookup[tuple(c.tolist())] for c in coords], dtype=torch.int64
            )

        return to_index

    raise TypeError(f"Cannot build index function for {type(target_region).__name__}")


def _result_coords(result) -> torch.Tensor:
    """Extract [n, ndim] coordinate tensor from a pattern result."""
    if isinstance(result, _BasePoints):
        return result.coords
    if isinstance(result, _BaseBox):
        return result.points
    return torch.zeros((0, 1), dtype=torch.int64)


class _Rows:
    """A pattern's rows (targets, int32) as Topology.build gets them, one per source: copied into blocks that
    grow from 64 Ki entries to BLOCK (64 MiB), not kept a tensor each -- a block is one allocation, the large
    ones mmap'd by the allocator and returned to the system when freed (a tensor per row: tens of KiB each,
    from its heap -- kept by the process after the concatenation freed them: Brunel 100k ~5 GB a 640 M-link
    connection, 2026-11-30); concatenated once, at the end."""

    BLOCK = 1 << 24

    def __init__(self):
        self.blocks: list[torch.Tensor] = []
        self.fill = 0
        self.off = [0]

    def append(self, row: torch.Tensor) -> None:
        done, k = 0, len(row)
        while done < k:
            if not self.blocks or self.fill == len(self.blocks[-1]):
                size = min(self.BLOCK, 2 * len(self.blocks[-1]) if self.blocks else 1 << 16)
                self.blocks.append(torch.empty(size, dtype=torch.int32))
                self.fill = 0
            take = min(k - done, len(self.blocks[-1]) - self.fill)
            self.blocks[-1][self.fill:self.fill + take] = row[done:done + take]
            self.fill += take
            done += take
        self.off.append(self.off[-1] + k)

    def topology(self) -> "Topology":
        """The rows as a Topology (Topology._of_rows); the blocks given up."""
        if self.blocks:
            self.blocks[-1] = self.blocks[-1][:self.fill]
        targets = torch.cat(self.blocks) if self.blocks else torch.zeros(0, dtype=torch.int32)
        self.blocks = []
        return Topology._of_rows(targets, self.off)


def _infer_region(coord_rows: list[torch.Tensor]) -> Region:
    """
    Derive the smallest IndexBox covering all coordinates in coord_rows.

    For 1D: Region(max + 1).  For nD: Region((max_0 + 1, max_1 + 1, ...)).
    """
    non_empty = [r for r in coord_rows if len(r) > 0]
    if not non_empty:
        return Region(0)
    all_coords = torch.cat(non_empty)            # [total, ndim]
    maxes = all_coords.max(dim=0).values.tolist()
    sizes = tuple(int(m) + 1 for m in maxes)
    return Region(sizes[0] if len(sizes) == 1 else sizes)


class Topology:
    """
    Sparse directed mapping from source nodes to target nodes, in CSR format.

    Built by running a connection pattern once per source point. Patterns work
    in coordinate space — results are coordinates in the target region, converted
    to linear indices by the builder using row-major arithmetic (Box targets) or
    a pre-built dict lookup (Points targets).

    source_offsets  [N_src + 1] int64 — CSR row pointers
    target_indices  [n_links]   int32 — flat target node indices, each row sorted
                                (build() sorts a pattern's rows that aren't: stable)

    Multapses -- the same target more than once in a row -- are kept as separate
    links: each its own per-link values (weight, delay), delivered one by one, in
    link order (an edge forward would run once per link; two of them in one
    delivery stream block: D-8, TODO.md). Nothing merges or rejects them; a row's
    multapses keep the pattern's order.

    The canonical form, until the connection's consumer builds its simulation form
    from it (Fabric.simulation): from then on the SimulationTopology stands in for
    it, its canonical order (source, target, delay bucket) rebuilt when asked.

    TODO: parallelize build (multiprocessing → GPU); support Points source regions
    """

    def __init__(self, source_offsets: torch.Tensor, target_indices: torch.Tensor):
        self.source_offsets = source_offsets
        self.target_indices = target_indices

    @property
    def shape(self) -> tuple[int, ...]:
        return (len(self.target_indices),)

    def __len__(self) -> int:
        return len(self.target_indices)

    @staticmethod
    def build(pattern, source_region: Region, target_region: Region = None):
        """
        Run pattern for every source point and build CSR topology.

        Returns Topology when target_region is given.
        Returns (Topology, inferred_target_region) when target_region is None,
        collecting all output coordinates in one pass and deriving the smallest
        bounding box that covers them.

        Patterns with a third parameter receive target_region (even when None);
        patterns with only (position, source_region) never receive it.

        If the pattern class exposes target_region(source_region) analytically,
        that is called instead of the infer pass (option B — not yet implemented).
        """
        takes_target = len(inspect.signature(pattern).parameters) > 2

        def call(pos):
            return (
                pattern(pos, source_region, target_region)
                if takes_target
                else pattern(pos, source_region)
            )

        if target_region is not None:
            to_index = _make_index_fn(target_region)
            rows = _Rows()
            for pos in source_region:
                rows.append(to_index(_result_coords(call(pos))))
            return rows.topology()

        # Infer path: collect coords in one pass, derive target, convert.
        coord_rows: list[torch.Tensor] = []
        for pos in source_region:
            coord_rows.append(_result_coords(call(pos)))

        inferred = _infer_region(coord_rows)
        to_index = _make_index_fn(inferred)
        rows = _Rows()
        for r in coord_rows:
            rows.append(to_index(r))
        del coord_rows
        return rows.topology(), inferred

    SORT_LINKS = 1 << 24  # links per chunk where rows are sorted (_of_rows)

    @staticmethod
    def _of_rows(targets: torch.Tensor, off: list) -> "Topology":
        """The CSR topology of a pattern's rows (int32 targets, the rows' offsets off), every row sorted by
        target (stable: a row's multapses in the pattern's order) -- a chunk of rows at a time, only where one
        isn't."""
        offsets = torch.tensor(off, dtype=torch.int64)
        if len(targets) > 1:
            down = targets[1:] < targets[:-1]
            starts = offsets[1:-1]
            down[starts[(starts > 0) & (starts < len(targets))] - 1] = False  # (a row's start may go down)
            bad = down.nonzero().flatten()
            del down
            if len(bad):
                n_src, s = len(offsets) - 1, 0
                bad_src = torch.searchsorted(offsets, bad + 1, right=True) - 1
                while s < n_src:  # the chunks of rows holding an unsorted one
                    s1 = int(torch.searchsorted(offsets, offsets[s] + Topology.SORT_LINKS, right=True)) - 1
                    s1 = min(max(s1, s + 1), n_src)
                    if bool(((bad_src >= s) & (bad_src < s1)).any()):
                        l0, l1 = int(offsets[s]), int(offsets[s1])
                        src = torch.repeat_interleave(torch.arange(s1 - s), offsets[s:s1 + 1].diff())
                        seg = targets[l0:l1]
                        order = torch.argsort(src * (int(seg.max()) + 1) + seg, stable=True)
                        targets[l0:l1] = seg[order]
                    s = s1
        return Topology(offsets, targets)


class DelayBuckets:
    """One connection's static delay quantization (see delay_buckets).

    bucket      [n_links] int64, canonical link order: each link's bucket
    mean        [num_buckets] float32: mean delay of each bucket's links --
                the delay a bucket delivers at
    d_min       the connection's minimum delay (the scheduling lookahead)
    resolution  bucket width (grid), or the average width (equal-count;
                feedback only)
    """

    def __init__(self, bucket, mean, d_min, resolution):
        self.bucket, self.mean, self.d_min, self.resolution = bucket, mean, d_min, resolution

    @property
    def num_buckets(self) -> int:
        return len(self.mean)


class _DelayGrid:
    """A connection's delay quantization, from all its delays (see
    delay_buckets): `raw(delays)` gives any subset of them its bucket on the
    grid, before empty buckets are dropped -- so the links can be bucketed
    a chunk at a time."""

    def __init__(self, delay: torch.Tensor, resolution: float | None, num_buckets: int | None):
        if (resolution is None) == (num_buckets is None):
            raise ValueError("give exactly one of resolution or num_buckets")
        # (a connection without links: no delays, its grid at 0)
        self.d_min, self.d_max = (float(delay.min()), float(delay.max())) if delay.numel() else (0.0, 0.0)
        self.resolution, self.num_buckets, self.bounds = resolution, num_buckets, None
        if num_buckets is not None:
            sorted_res = torch.sort(delay.to(torch.float64) - self.d_min).values
            idx = (torch.arange(1, num_buckets, device=delay.device) * len(sorted_res)) // num_buckets
            bounds = torch.unique(sorted_res[idx])
            self.bounds = bounds[bounds > 0]

    def raw(self, delay: torch.Tensor) -> torch.Tensor:
        residual = delay.to(torch.float64) - self.d_min
        if self.bounds is None:
            return torch.floor(residual / self.resolution + 1e-9).to(torch.int64)
        return torch.searchsorted(self.bounds.to(residual.device), residual, right=True)

    def reported_resolution(self, n: int) -> float:
        if self.num_buckets is None:
            return self.resolution
        return (self.d_max - self.d_min) / n if self.d_max > self.d_min else 0.0


def delay_buckets(
    delay: torch.Tensor, resolution: float | None = None, num_buckets: int | None = None
) -> DelayBuckets:
    """Quantize one connection's per-link delays into buckets. Only the
    residual above the minimum delay d_min is quantized (d_min is already
    the scheduling lookahead):

      resolution    a grid anchored at d_min: bucket j holds residuals in
                    [j * resolution, (j + 1) * resolution)
      num_buckets   equal-count buckets: boundaries at quantiles of the
                    residuals, so each holds ~len(delay) / num_buckets links
                    (links with equal delays always share a bucket, so a
                    bucket can come out larger and the count smaller)

    Exactly one of the two must be given; the other is reported (for
    num_buckets, `resolution` is the average bucket width). Empty buckets
    are dropped and the ids renumbered, so every bucket has links and a
    mean delay."""
    grid = _DelayGrid(delay, resolution, num_buckets)
    used, bucket = torch.unique(grid.raw(delay), return_inverse=True)
    n = len(used)
    mean = torch.zeros(n, dtype=torch.float64, device=delay.device).index_add_(0, bucket, delay.to(torch.float64))
    mean /= torch.bincount(bucket, minlength=n).to(torch.float64)
    return DelayBuckets(bucket, mean.to(torch.float32), grid.d_min, grid.reported_resolution(n))


# ------------------------------------------------------------ simulation form

# One SimulationTopology per Connection, built from its Fabric (Fabric.simulation: topology, per-link delay,
#   and the edge attrs the consumer's kernel reads as `attrs`) at the consumer's group size and slot
#   resolution (D-12) -- the device copy of a per-link attr lives here, in simulation order, `perm` giving
#   canonical order for user access
# Per-link attrs one block per link (D-7): link l's attrs contiguous, [n_links, stride] -- a kernel reading several
#   reaches them all from one address, the link's block (fused.py _unpack); the stride its slots (padded: zeros)


@triton.jit
def topology_ptrs(buf, n_sources, n_segments, n_buckets):
    """Typed pointers into a SimulationTopology buffer: seg_offsets, seg_bucket (its
    words: a byte a segment up to 256 buckets, else two), seg_off (its words: the
    segments' link offsets in their pairs, bytes as offset_bits says -- the plan's),
    bucket_mean (link_target and attrs: through the plan's addresses,
    SimulationTopology.link_addresses -- the targets' width depends on the
    group size)."""
    seg_offsets = buf
    mean = seg_offsets + n_sources + 1
    seg_bucket = mean + n_buckets
    per_word = tl.where(n_buckets > 256, 2, 4)  # (the buckets a word: not their bits -- an int32 past 2**27)
    seg_off = seg_bucket + (n_segments + per_word - 1) // per_word
    return seg_offsets, seg_bucket, seg_off, mean.to(tl.pointer_type(tl.float32))


@triton.jit
def directory_ptrs(buf, n_sources, n_pairs):
    """Typed pointers into a SimulationTopology.directory() buffer: dir_offsets,
    the pairs' entries (int64: first segment | first link << 32), words ([n_sources,
    W, 2]: bitmap word, earlier count)."""
    dir_offs = buf + 2 * (n_pairs + 1)
    return dir_offs, buf.to(tl.pointer_type(tl.int64)), dir_offs + n_sources + 1


class SimulationTopology:
    """A connection's simulation-side topology: the user's canonical links,
    restructured once, on the device, into what the fused kernel's pull and
    delivery walk (see naer2/transpiler/templates/fused.py).

    Canonical form (what the user and Topology.build give): one row per source
    neuron, its links sorted by target index; every per-link tensor (targets,
    delays, weights, ...) in that order. Simulation form: links sorted by
    (source, target group, delay bucket), target order kept within each piece
    -- one stable sort. Each non-empty (source, group, bucket) piece is a
    SEGMENT, a contiguous range of links all going into one group with one
    delay. Delays are consumed by this: only each bucket's mean delay is kept,
    and which bucket a link belongs to is where it sits.

    One int32 buffer, layout reached through `topology_ptrs`:
      seg_offsets [n_sources + 1]   segments of source s: seg_offsets[s] : seg_offsets[s + 1]
      bucket_mean [n_buckets]       mean delay of each bucket's links (float32)
      seg_bucket  [n_segments]      each segment's delay bucket: uint8, four per word, up to 256
                                    buckets, else uint16, two per word (bucket_bits)
      seg_off     [n_segments]      each segment's first link, from its pair's (directory()):
                                    uint8 where every pair holds at most 256 links, else uint16
                                    (offset_bits); none with one bucket (a pair: one segment)
    The pull reaches a segment through its (source, group) pair (directory(), built with the
    topology), whose entry holds the pair's first segment and first link: a segment's links
    start at the pair's first + its offset and end where the next one's start (the pair's
    last: where the next pair's start). Neither a segment's group nor its absolute link
    start is kept -- only the host asks for them: links_per_group, segments.
      link_target [n_links]         target within its group: uint8, four per word, for a
                                    group size up to 256 (target_bits 8), else uint16, two per word
      attrs       [n_links, stride] per-link attributes in simulation order (float32): a block per
                                    link, attr i at column i (16-byte aligned; columns past the attrs: 0)
    Everything is linear in sources, segments and links -- nothing dense over
    (source, group, bucket).

    Built, it stands in for the canonical topology it was made from (which its
    connection no longer keeps): its canonical order is (source, target, delay
    bucket), a target's links in one bucket in the build's order -- the build's
    order itself unless a multapse's links lie in different buckets. Nothing maps
    the two orders: per-link attributes read and written in canonical order, and
    source_offsets / target_indices, rebuild it from the directory a chunk of
    sources at a time (_canonical: a sort where there are several buckets) --
    a cost at access, not memory.

    topology      the canonical Topology (CSR, rows sorted by target)
    n_targets     target population size
    group_size    neurons per update-kernel program (<= 65536)
    delay         None (no delay), a float (homogeneous), or a per-link
                  tensor in canonical order, quantized with exactly one of
                  resolution / num_buckets (see delay_buckets)
    attrs         per-link tensors in canonical order (e.g. weight)
    stride        columns of a link's attr block (default: the attrs; more -- a kernel's attr slots, D-7 -- padded)
    reorder       per-link host tensors in canonical order (a per-link delay: the
                  connection keeps it) -- replaced by the same values in the built
                  topology's canonical order, where that differs
    """

    def __init__(
        self,
        topology: Topology,
        n_targets: int,
        group_size: int,
        device,
        delay: torch.Tensor | float | None = None,
        resolution: float | None = None,
        num_buckets: int | None = None,
        attrs: dict[str, torch.Tensor] | None = None,
        reorder: dict[str, torch.Tensor] | None = None,
        stride: int | None = None,
    ):
        attrs = attrs or {}
        self.attr_stride = max(stride or 0, len(attrs)) if attrs else 0  # (no attrs: no block)
        device = torch.device(device)
        if group_size > 65536:
            raise ValueError("group_size must fit a uint16 target index (<= 65536)")
        self.group_size = group_size
        self.target_bits = 8 if group_size <= 256 else 16  # the kernel's choice too (from its GROUP_SIZE)
        self.n_sources = len(topology.source_offsets) - 1
        self.n_groups = -(-n_targets // group_size)
        self.n_links = len(topology.target_indices)
        if self.n_groups >= 65536:
            raise ValueError("more than 65535 target groups: past what a consumer's groups are counted in")

        # Built a range of sources at a time (`_chunks`, ~CHUNK_LINKS links each): the simulation order is
        # source-major like the canonical one, so a range of sources holds the same link range in both, and
        # the build's link-sized temporaries (~90 bytes per link) stay bounded by the chunk, not the connection.
        offsets = topology.source_offsets.cpu()
        self._chunks = self._source_chunks(offsets)
        if isinstance(delay, torch.Tensor):
            delay = delay.reshape(-1)
            grid = _DelayGrid(delay, resolution, num_buckets)
            counts = torch.zeros(0, device=device, dtype=torch.int64)
            sums = torch.zeros(0, device=device, dtype=torch.float64)
            for s0, s1 in self._chunks:  # pass 1: which buckets are used, and their mean delays
                d = delay[offsets[s0]:offsets[s1]].to(device)
                raw = grid.raw(d)
                n = max(len(counts), int(raw.max()) + 1 if len(raw) else 0)
                counts = torch.nn.functional.pad(counts, (0, n - len(counts)))
                sums = torch.nn.functional.pad(sums, (0, n - len(sums)))
                counts += torch.bincount(raw, minlength=n)
                sums.index_add_(0, raw, d.to(torch.float64))
                del d, raw
            used = counts > 0
            remap = torch.cumsum(used, 0) - 1  # grid bucket -> bucket id, empty buckets dropped
            mean = (sums[used] / counts[used]).to(torch.float32)
            self.d_min, self.d_max, self.resolution = grid.d_min, grid.d_max, grid.reported_resolution(len(mean))
            bucket_of = lambda l0, l1: remap[grid.raw(delay[l0:l1].to(device))]
        else:
            d = float(delay) if delay is not None else 0.0
            mean = torch.tensor([d], device=device, dtype=torch.float32)
            self.d_min, self.d_max, self.resolution = d, d, 0.0
            bucket_of = lambda l0, l1: torch.zeros(l1 - l0, device=device, dtype=torch.int64)
        self.n_buckets = len(mean)
        if self.n_buckets > 65536:
            raise ValueError("more than 65536 delay buckets don't fit a segment's 16-bit bucket")
        self.bucket_bits = 8 if self.n_buckets <= 256 else 16  # (the kernel's choice too: from n_buckets)
        bucket_dtype = torch.uint8 if self.bucket_bits == 8 else torch.int16

        # pass 2, per chunk: (source, group, bucket); canonical order is (source, target), so a stable sort
        # keeps target order within every segment
        seg_counts, seg_starts, seg_groups, seg_buckets, link_targets, perms = [], [], [], [], [], []
        for s0, s1 in self._chunks:
            l0, l1 = int(offsets[s0]), int(offsets[s1])
            target = topology.target_indices[l0:l1].to(device=device, dtype=torch.int64)
            source = torch.repeat_interleave(torch.arange(s1 - s0, device=device), offsets[s0:s1 + 1].diff().to(device))
            key = (source * self.n_groups + target // group_size) * self.n_buckets + bucket_of(l0, l1)
            del source
            perm = torch.argsort(key, stable=True)
            sorted_key = key[perm]
            del key
            first = torch.ones(l1 - l0, device=device, dtype=torch.bool)
            first[1:] = sorted_key[1:] != sorted_key[:-1]
            seg_first = first.nonzero().flatten()
            seg_key = sorted_key[seg_first]
            del sorted_key, first
            # each chunk's results wait on the host until the buffer (sized by the segment count) exists
            seg_counts.append(torch.bincount(seg_key // (self.n_groups * self.n_buckets), minlength=s1 - s0).cpu())
            seg_starts.append((seg_first + l0).to(torch.int32).cpu())
            seg_groups.append(((seg_key // self.n_buckets) % self.n_groups).to(torch.int32).cpu())
            seg_buckets.append((seg_key % self.n_buckets).to(bucket_dtype).cpu())
            link_targets.append((target[perm] % group_size).to(self._target_dtype).cpu())
            perms.append((perm + l0).to(torch.int32).cpu())
            del target, perm, seg_first, seg_key
        self.n_segments = sum(len(x) for x in seg_starts)

        # the directory first, from every segment's group and first link (temporaries, dropped after it): it
        # decides the offsets' width, so the buffer's layout
        seg_offsets = torch.zeros(self.n_sources + 1, device=device, dtype=torch.int64)
        if self._chunks:
            seg_offsets[1:] = torch.cumsum(torch.cat(seg_counts), 0).to(device)
        cat = lambda xs: torch.cat(xs).to(device) if xs else torch.zeros(0, device=device, dtype=torch.int32)
        seg_group, seg_start = cat(seg_groups), cat(seg_starts)
        del seg_counts, seg_starts, seg_groups
        self._directory, seg_off, self._links_per_group = self._build_directory(seg_offsets, seg_group, seg_start)
        del seg_group, seg_start
        off_dtype = {8: torch.uint8, 16: torch.int16}.get(self.offset_bits)

        n_attr_words = self.attr_stride * self.n_links
        per_word = 32 // self.target_bits
        link_words = (self.n_links + per_word - 1) // per_word
        bucket_words = (self.n_segments * self.bucket_bits + 31) // 32
        off_words = (self.n_segments * self.offset_bits + 31) // 32
        size = (self.n_sources + 1) + self.n_buckets + bucket_words + off_words + link_words + 3 + n_attr_words
        self.buf = torch.zeros(size, device=device, dtype=torch.int32)
        o = 0
        self.seg_offsets = self.buf[o:o + self.n_sources + 1]; o += self.n_sources + 1
        self.bucket_mean = self.buf[o:o + self.n_buckets].view(torch.float32); o += self.n_buckets
        self.seg_bucket = self.buf[o:o + bucket_words].view(bucket_dtype)[: self.n_segments]; o += bucket_words
        self.seg_off = self.buf[o:o + off_words].view(off_dtype)[: self.n_segments] if off_dtype else None
        o += off_words
        self.link_target = self.buf[o:o + link_words].view(self._target_dtype)[: self.n_links]; o += link_words
        o = -(-o // 4) * 4  # (the blocks 16-byte aligned: a link's of 2 or 4 one aligned load)
        self._attr_offset = o
        attr_block = self.buf[o:o + n_attr_words].view(torch.float32).view(self.n_links, self.attr_stride)

        self.seg_offsets.copy_(seg_offsets)
        if self._chunks:
            self.seg_bucket.copy_(torch.cat(seg_buckets))
            self.link_target.copy_(torch.cat(link_targets))
        if self.seg_off is not None:
            self.seg_off.copy_(seg_off)
        del seg_offsets, seg_off
        self.bucket_mean.copy_(mean)
        del seg_buckets, link_targets
        # the build's order (perms: simulation position -> the topology's link, per chunk) places what comes in
        # in the topology's order; nothing keeps it -- canonical access later rebuilds its own (_canonical)
        self.attrs = {}
        for i, (name, values) in enumerate(attrs.items()):
            self.attrs[name] = attr_block[:, i]
            values = torch.as_tensor(values)
            for (s0, s1), perm in zip(self._chunks, perms):
                l0, l1 = int(offsets[s0]), int(offsets[s1])
                idx = (perm - l0).long().to(values.device)
                attr_block[l0:l1, i] = values[l0:l1][idx].to(device=device, dtype=torch.float32)
        if reorder and self.n_buckets > 1:  # (one bucket: the canonical order is the topology's)
            for name, values in reorder.items():
                out = torch.empty_like(values)
                for (s0, s1), perm in zip(self._chunks, perms):
                    l0, l1, order = self._canonical(s0, s1)[:3]
                    idx = (perm - l0).long()
                    out[l0:l1] = values[l0:l1][idx if order is None else idx[order.cpu()]]
                reorder[name] = out

    def directory(self) -> tuple[torch.Tensor, int, int]:
        """Per source, which groups it reaches and where their segments
        start -- for pull intake, which needs a source's segments into ONE
        group (see naer2/transpiler/templates/fused.py). Built with the topology (_build_directory), as one
        int32 buffer (directory_ptrs):
          entries     [n_pairs + 1]    per (source, group) pair, int64: its first segment | its first
                                       link << 32, in segment order (the last: n_segments | n_links);
                                       a pair's segments and links end where the next pair's start
          dir_offsets [n_sources + 1]  pairs of source s: dir_offsets[s] : dir_offsets[s + 1]
          words       [n_sources, W, 2] per source and 32-group word: its bitmap of reached
                                       groups, and how many reached groups the earlier words hold
        A spike of source s finds group g's segments in three dependent
        steps: word (s, g // 32) and dir_offsets[s] -> the entries at
        dir_offsets[s] + earlier count + popcount of the lower bits (and the
        next) -> the segments; a clear bit means no segments in g. Memory: two
        words per (source, reached group) pair plus 2 * ceil(n_groups / 32)
        per source. Returns (buffer, n_pairs, W)."""
        return self._directory

    def _build_directory(self, seg_offsets: torch.Tensor, seg_group: torch.Tensor, seg_start: torch.Tensor):
        """directory(), from the segments per source and every segment's group and first link (the build's:
        the topology keeps neither); the segments' offsets in their pairs (sets offset_bits: 0 with one
        bucket, else 8 or 16 -- what the longest pair needs), the links per group. Returns (directory,
        offsets, links per group)."""
        dev = seg_group.device
        counts = seg_offsets.diff().to(torch.int64)
        seg_source = torch.repeat_interleave(torch.arange(self.n_sources, device=dev), counts)
        seg_group = seg_group.to(torch.int64)
        key = seg_source * self.n_groups + seg_group
        first = torch.ones(self.n_segments, device=dev, dtype=torch.bool)
        first[1:] = key[1:] != key[:-1]
        pair_seg = first.nonzero().flatten()
        n_pairs = len(pair_seg)
        pair_source, pair_group = seg_source[pair_seg], seg_group[pair_seg]
        del key, seg_source
        # the pairs' links: from their first segment's first link to the next pair's
        seg_start = seg_start.to(torch.int64)
        link0 = seg_start[pair_seg]
        link1 = torch.cat([link0[1:], torch.tensor([self.n_links], device=dev, dtype=torch.int64)])
        pair_links = link1 - link0
        longest = int(pair_links.max()) if n_pairs else 0
        self.offset_bits = 0 if self.n_buckets == 1 else 8 if longest <= 256 else 16
        if longest > 65536 and self.offset_bits:
            raise ValueError(f"a source has {longest} links into one target group: more than a segment's 16-bit "
                             "offset in its pair holds (65536)")
        pair_of = torch.cumsum(first.to(torch.int64), 0) - 1
        seg_off = seg_start - link0[pair_of]  # (< the pair's links: fits offset_bits)
        if self.offset_bits == 8:
            seg_off = seg_off.to(torch.uint8)
        elif self.offset_bits == 16:
            seg_off = seg_off.to(torch.int16)  # (a uint16's bits: read & 0xFFFF)
        del first, pair_of, seg_start
        links_per_group = torch.bincount(pair_group, weights=pair_links.double(), minlength=self.n_groups).long().cpu()
        self._segments_per_group = torch.bincount(seg_group, minlength=self.n_groups).cpu()
        W = -(-self.n_groups // 32)
        bits = torch.zeros(self.n_sources * W, device=dev, dtype=torch.int64)
        word = pair_source * W + pair_group // 32
        bits.index_add_(0, word, torch.ones_like(word) << (pair_group % 32))  # distinct bits: sum = or
        per_word = torch.bincount(word, minlength=self.n_sources * W).view(self.n_sources, W)
        prefix = per_word.cumsum(1) - per_word
        buf = torch.zeros(2 * (n_pairs + 1) + (self.n_sources + 1) + 2 * self.n_sources * W, device=dev,
                          dtype=torch.int32)
        entries = buf[:2 * (n_pairs + 1)].view(torch.int64)  # (8-byte aligned: the buffer's start)
        entries[:n_pairs] = pair_seg | (link0 << 32)
        entries[n_pairs] = self.n_segments | (self.n_links << 32)
        o = 2 * (n_pairs + 1)
        buf[o:o + self.n_sources + 1] = torch.searchsorted(pair_source,
                                                           torch.arange(self.n_sources + 1, device=dev))
        o += self.n_sources + 1
        words = buf[o:].view(self.n_sources, W, 2)
        words[:, :, 0] = (((bits + 2**31) % 2**32) - 2**31).to(torch.int32).view(self.n_sources, W)
        words[:, :, 1] = prefix.to(torch.int32)
        return (buf, n_pairs, W), seg_off, links_per_group

    def links_per_group(self) -> torch.Tensor:
        """[n_groups] int64 (host): the links into every target group (counted at the build)."""
        return self._links_per_group

    def segments_per_group(self) -> torch.Tensor:
        """[n_groups] int64 (host): the segments into every target group -- the records a ring holds for them
        if every source fired once (a record: one spike's segment)."""
        return self._segments_per_group

    def link_addresses(self) -> tuple[int, int]:
        """Device addresses of link_target and the attribute block (attribute
        i of link l at attrs + 4 * (l * stride + i)), for kernels that keep
        them per connection instead of recomputing the layout -- 0 for the attribute block where there is none
        (a connection whose receive reads no per-link attr, next to one whose does: fused.py _unpack)."""
        attrs = self.buf.data_ptr() + 4 * self._attr_offset if self.attrs else 0
        return self.link_target.data_ptr(), attrs

    CHUNK_LINKS = 1 << 22  # links per build / write / read chunk (see __init__)

    @property
    def _target_dtype(self):
        return torch.uint8 if self.target_bits == 8 else torch.int16  # int16: a uint16's bits (read & 0xFFFF)

    def _source_chunks(self, offsets: torch.Tensor) -> list[tuple[int, int]]:
        """Source ranges of ~CHUNK_LINKS links each (a source with more is a chunk of its own)."""
        chunks, s0, n = [], 0, self.n_sources
        while s0 < n:
            s1 = int(torch.searchsorted(offsets, offsets[s0] + self.CHUNK_LINKS, right=True)) - 1
            s1 = min(max(s1, s0 + 1), n)
            chunks.append((s0, s1))
            s0 = s1
        return chunks

    def write(self, name: str, canonical: torch.Tensor) -> None:
        """Set a per-link attribute from canonical link order (a chunk of sources at a time: _canonical)."""
        view = self.attrs[name]
        canonical = torch.as_tensor(canonical)
        for s0, s1 in self._chunks:  # (the same link range in both orders: both source-major)
            l0, l1, order = self._canonical(s0, s1)[:3]
            values = canonical[l0:l1].to(device=view.device, dtype=torch.float32)
            if order is None:
                view[l0:l1] = values
            else:
                view[l0:l1][order] = values

    def read(self, name: str) -> torch.Tensor:
        """A per-link attribute in canonical link order (a device gather, a chunk of sources at a time)."""
        view = self.attrs[name]
        out = torch.empty_like(view)
        for s0, s1 in self._chunks:
            l0, l1, order = self._canonical(s0, s1)[:3]
            out[l0:l1] = view[l0:l1] if order is None else view[l0:l1][order]
        return out

    # ---- the canonical topology it stands in for (rebuilt when asked)

    def __len__(self) -> int:
        return self.n_links

    @property
    def shape(self) -> tuple[int, ...]:
        return (self.n_links,)

    @property
    def source_offsets(self) -> torch.Tensor:
        """[n_sources + 1] int64 (host): CSR row pointers -- every source's first link (its first pair's)."""
        buf, n_pairs, _ = self._directory
        entries = buf[:2 * (n_pairs + 1)].view(torch.int64)
        dir_offs = buf[2 * (n_pairs + 1):2 * (n_pairs + 1) + self.n_sources + 1].long()
        return (entries[dir_offs] >> 32).cpu()

    @property
    def target_indices(self) -> torch.Tensor:
        """[n_links] int32 (host): every link's target, in canonical order (rebuilt: _canonical)."""
        out = torch.empty(self.n_links, dtype=torch.int32)
        for s0, s1 in self._chunks:
            l0, l1, order, target = self._canonical(s0, s1)
            out[l0:l1] = (target if order is None else target[order]).to(torch.int32).cpu()
        return out

    def _canonical(self, s0: int, s1: int):
        """Sources s0..s1's links (l0, l1: the same range in both orders), their canonical order -- `order`:
        canonical position i holds simulation link l0 + order[i]; None: the simulation's own (one bucket) --
        and every link's target in simulation order. From the directory: each pair's source, its group (the
        sources' bitmap words, decoded), its links; each segment's bucket where there are several."""
        buf, n_pairs, W = self._directory
        dev = buf.device
        entries = buf[:2 * (n_pairs + 1)].view(torch.int64)
        o = 2 * (n_pairs + 1)
        dir_offs = buf[o:o + self.n_sources + 1]
        words = buf[o + self.n_sources + 1:].view(self.n_sources, W, 2)
        p0, p1 = int(dir_offs[s0]), int(dir_offs[s1])
        e = entries[p0:p1 + 1]
        pair_seg, pair_link = e & 0xFFFFFFFF, e >> 32
        l0, l1 = int(pair_link[0]), int(pair_link[-1])
        # the pairs' groups: every set bit of the sources' words, in (source, word, bit) order -- the pairs'
        # (a range of sources at a time: its bits expanded, ~64 M at most)
        srcs, groups, step = [], [], max(1, (1 << 26) // (W * 32))
        for a in range(s0, s1, step):
            bits = words[a:min(a + step, s1), :, 0].to(torch.int64) & 0xFFFFFFFF
            hit = ((bits.unsqueeze(-1) >> torch.arange(32, device=dev)) & 1).bool()
            s, w, b = hit.nonzero(as_tuple=True)
            srcs.append(s + (a - s0))
            groups.append(w * 32 + b)
        pair_src, pair_group = torch.cat(srcs), torch.cat(groups)
        del srcs, groups
        link_pair = torch.repeat_interleave(torch.arange(p1 - p0, device=dev), pair_link.diff())
        target = pair_group[link_pair] * self.group_size + (self.link_target[l0:l1].long() & 0xFFFF)
        if self.n_buckets == 1:  # (the simulation order: (source, group), targets in order -- canonical)
            return l0, l1, None, target
        seg_pair = torch.repeat_interleave(torch.arange(p1 - p0, device=dev), pair_seg.diff())
        g0, g1 = int(pair_seg[0]), int(pair_seg[-1])
        seg_start = pair_link[seg_pair] + (self.seg_off[g0:g1].long() & 0xFFFF)
        seg = torch.searchsorted(seg_start, torch.arange(l0, l1, device=dev), right=True) - 1
        bucket = (self.seg_bucket[g0:g1].long() & 0xFFFF)[seg]
        key = (pair_src[link_pair] * (self.n_groups * self.group_size) + target) * self.n_buckets + bucket
        return l0, l1, torch.argsort(key, stable=True), target

    def segments(self) -> list[tuple[int, int, int, int, int]]:
        """(source, group, bucket, link start, link end) of every segment,
        in order -- for inspection and tests, not the simulation."""
        bucket = [b & 0xFFFF for b in self.seg_bucket.long().tolist()]
        off = ([o & 0xFFFF for o in self.seg_off.long().tolist()] if self.seg_off is not None
               else [0] * self.n_segments)
        buf, n_pairs, W = self._directory
        entries = buf[:2 * (n_pairs + 1)].view(torch.int64).tolist()
        d = buf[2 * (n_pairs + 1):].tolist()
        dir_offsets, words = d[:self.n_sources + 1], d[self.n_sources + 1:]
        out = []
        for s in range(self.n_sources):  # its pairs: the groups its bitmap words name, in order
            groups = [w * 32 + b for w in range(W) for b in range(32) if (words[2 * (s * W + w)] >> b) & 1]
            for p, g in zip(range(dir_offsets[s], dir_offsets[s + 1]), groups):
                a, b = entries[p] & 0xFFFFFFFF, entries[p + 1] & 0xFFFFFFFF
                lb, le = entries[p] >> 32, entries[p + 1] >> 32
                for i in range(a, b):
                    out.append((s, g, bucket[i], lb + off[i], lb + off[i + 1] if i + 1 < b else le))
        return out

    def locality(self) -> float:
        """Links per segment: how well connectivity and delays line up with
        target groups (higher is better; ~1 is the per-link regime).

        TODO (choosing group_size automatically, at reintegration): with the
        scalar receive every wave of a program executes every link (~9 VALU
        per link per wave), so delivery's ALU work is ~ links * group_size /
        32, independent of locality; per-entry costs (headers, the stream
        gather) and intake's work are ~ entries = links / locality(group_size),
        and fewer, larger programs shorten the per-program chains. The
        optimum is set by latency and occupancy more than by ALU work and
        depends on the device: PD14, 0.1ms buckets, full round trip -- 780M:
        G=32 3.40, 128 1.76, 256 1.31, 512 1.29 ms/round (one-hot receive
        before: best 3.11 at G=128); RX 6600 (one-hot): best at G=32. Model
        it as  a * links * G + b * entries(G) + latency(n_groups, per-program
        chain), fitted per device, subject to n_groups >= a few programs per
        compute unit; entries(G) can be estimated by building at a small G
        and counting how many of a source's segments share a larger group."""
        return self.n_links / max(self.n_segments, 1)

"""
naer2.topology.SimulationTopology: canonical topology -> simulation layout
(source, group, bucket segments). Pure torch on the CPU: every segment must
be exactly one non-empty (source, group, bucket) piece of the canonical
links, in that order, with target order kept inside; attributes must round
trip through the simulation order.
"""

import torch
import pytest

from naer2.topology import Topology
from naer2.topology import SimulationTopology


def _random_topology(n_src, n_tgt, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    rows = [torch.sort(torch.randperm(n_tgt, generator=g)[: torch.randint(0, k + 1, (1,), generator=g).item()]).values
            for _ in range(n_src)]
    offsets = torch.tensor([0] + [len(r) for r in rows]).cumsum(0)
    return Topology(offsets, torch.cat(rows) if rows else torch.zeros(0, dtype=torch.int64))


def _expected_segments(topo, n_groups_size, bucket):
    """Canonical links grouped into (source, group, bucket) pieces."""
    src = torch.repeat_interleave(torch.arange(len(topo.source_offsets) - 1), topo.source_offsets.diff())
    pieces = {}
    for i, (s, t, b) in enumerate(zip(src.tolist(), topo.target_indices.tolist(), bucket.tolist())):
        pieces.setdefault((s, t // n_groups_size, b), []).append(i)
    return pieces


@pytest.mark.parametrize("group_size", [4, 16, 64])
def test_segments_are_exactly_the_non_empty_source_group_bucket_pieces(group_size):
    topo = _random_topology(30, 100, 20)
    delay = torch.rand(len(topo), generator=torch.Generator().manual_seed(1)) * 1.0 + 0.1
    t = SimulationTopology(topo, 100, group_size, "cpu", delay=delay, resolution=0.2)
    bucket = torch.floor((delay.double() - delay.double().min()) / 0.2 + 1e-9).long()
    _, bucket = torch.unique(bucket, return_inverse=True)
    want = _expected_segments(topo, group_size, bucket)

    segs = t.segments()
    assert len(segs) == t.n_segments == len(want)
    assert [s[:3] for s in segs] == sorted(want)  # ordered by (source, group, bucket)
    perm = t.perm.tolist()
    for s, g, b, lo, hi in segs:
        assert perm[lo:hi] == want[(s, g, b)]  # exactly its links, target order kept
        assert t.link_target[lo:hi].tolist() == [topo.target_indices[i].item() % group_size for i in perm[lo:hi]]
    assert t.seg_offsets[-1].item() == t.n_segments
    assert [s[3] for s in segs] == [0] + [s[4] for s in segs[:-1]] and segs[-1][4] == len(topo)  # tiling the links


def test_bucket_means_and_minimum_delay():
    topo = Topology(torch.tensor([0, 4]), torch.tensor([0, 1, 2, 3]))
    t = SimulationTopology(topo, 4, 4, "cpu", delay=torch.tensor([0.15, 0.2, 0.27, 0.46]), resolution=0.1)
    assert t.d_min == pytest.approx(0.15)
    assert t.bucket_mean.tolist() == pytest.approx([0.175, 0.27, 0.46])
    assert [s[2] for s in t.segments()] == [0, 1, 2]


@pytest.mark.parametrize("n_links", [200, 600], ids=["byte", "two bytes"])
def test_a_segment_s_bucket_takes_a_byte_up_to_256_buckets_else_two(n_links):
    """seg_bucket: a byte a segment up to 256 delay buckets, two past them (the kernel reads the width off
    n_buckets) -- every segment's bucket as built, its group from the directory (the topology keeps none)."""
    topo = Topology(torch.tensor([0, n_links]), torch.arange(n_links))
    t = SimulationTopology(topo, n_links, 8, "cpu", delay=1.0 + torch.arange(n_links).float(),
                           resolution=1.0)
    assert t.n_buckets == n_links and t.bucket_bits == (8 if n_links <= 256 else 16)
    assert t.seg_bucket.element_size() * 8 == t.bucket_bits
    assert [s[1:3] for s in t.segments()] == [(i // 8, i) for i in range(n_links)]
    assert t.links_per_group().tolist() == [8] * (n_links // 8)


@pytest.mark.parametrize("group_size, buckets, bits", [(16, 1, 0), (16, 4, 8), (512, 4, 16)],
                         ids=["one bucket", "bytes", "two bytes"])
def test_a_segment_s_link_offset_in_its_pair_fits_the_longest_pair(group_size, buckets, bits):
    """seg_off: each segment's first link from its pair's (the directory entry's), in a byte where every
    (source, group) pair holds at most 256 links, else two (512-neuron groups: a pair of 512); none with one
    bucket (a pair is one segment). The segments' link ranges as built, either way."""
    n = 1024
    topo = Topology(torch.tensor([0, n, 2 * n]), torch.cat([torch.arange(n), torch.arange(n)]))
    delay = 1.0 + (torch.arange(2 * n) % buckets).float()
    t = SimulationTopology(topo, n, group_size, "cpu", delay=delay, resolution=1.0)
    assert (t.n_buckets, t.offset_bits) == (buckets, bits)
    assert (t.seg_off is None) == (bits == 0) and (bits == 0 or t.seg_off.element_size() * 8 == bits)
    segs = t.segments()
    assert len(segs) == 2 * (n // group_size) * buckets
    perm = t.perm.tolist()
    for s, g, b, lo, hi in segs:  # exactly the source's links into the group with that delay
        assert sorted(perm[lo:hi]) == [s * n + i for i in range(g * group_size, (g + 1) * group_size)
                                       if i % buckets == b]


@pytest.mark.parametrize("delay", [None, 1.5])
def test_no_or_homogeneous_delay_is_one_segment_per_source_and_group(delay):
    topo = _random_topology(20, 64, 30, seed=2)
    t = SimulationTopology(topo, 64, 16, "cpu", delay=delay)
    assert t.n_buckets == 1
    assert t.bucket_mean.tolist() == [delay or 0.0]
    assert t.d_min == (delay or 0.0)
    want = _expected_segments(topo, 16, torch.zeros(len(topo), dtype=torch.long))
    assert [s[:3] for s in t.segments()] == sorted(want)
    assert t.perm.tolist() == list(range(len(topo)))  # already in (source, group) order


def test_attributes_round_trip_through_simulation_order():
    topo = _random_topology(25, 80, 15, seed=3)
    delay = torch.rand(len(topo)) + 0.1
    weight = torch.randn(len(topo))
    t = SimulationTopology(topo, 80, 8, "cpu", delay=delay, num_buckets=4, attrs={"weight": weight})
    assert torch.equal(t.read("weight"), weight)
    assert torch.equal(t.attrs["weight"], weight[t.perm.long()])  # simulation order
    t.write("weight", weight * 2)
    assert torch.equal(t.read("weight"), weight * 2)


def test_large_groups_and_targets_survive_the_packing():
    """group ids >= 32768 (past a signed 16-bit field) survive the directory; targets >= 32768 wrap in int16."""
    n_tgt = 40000 * 2
    topo = Topology(torch.tensor([0, 3]), torch.tensor([1, 39999, 79999]))
    t = SimulationTopology(topo, n_tgt, 2, "cpu")  # 40000 groups
    assert [s[1] for s in t.segments()] == [0, 19999, 39999]
    t2 = SimulationTopology(topo, n_tgt, 65536, "cpu")
    assert (t2.link_target.to(torch.int32) & 0xFFFF).tolist() == [1, 39999, 79999 % 65536]


def test_locality_is_links_per_segment():
    topo = Topology(torch.tensor([0, 8]), torch.arange(8))
    assert SimulationTopology(topo, 8, 8, "cpu").locality() == 8.0
    assert SimulationTopology(topo, 8, 1, "cpu").locality() == 1.0


@pytest.mark.parametrize("group_size", [4, 8, 64])
def test_group_directory_finds_every_source_group_range(group_size):
    """directory(): for every (source, group), bit set iff the source has
    segments in the group, and the pair's first / next-pair's first segment
    bracket exactly those segments (the lookup the pull intake does)."""
    torch.manual_seed(3)
    topo = _random_topology(40, 300, 12, seed=3)
    delay = torch.rand(len(topo)) * 0.5 + 0.1
    t = SimulationTopology(topo, 300, group_size, "cpu", delay=delay, resolution=0.1)
    buf, n_pairs, W = t.directory()
    entries = buf[:2 * (n_pairs + 1)].view(torch.int64).tolist()  # first segment | first link << 32
    first, link = [x & 0xFFFFFFFF for x in entries], [x >> 32 for x in entries]
    offs = buf[2 * (n_pairs + 1):2 * (n_pairs + 1) + t.n_sources + 1].tolist()
    words = buf[2 * (n_pairs + 1) + t.n_sources + 1:].view(t.n_sources, W, 2).tolist()
    by_pair = {}
    for s, g, _b, lo, hi in t.segments():
        by_pair.setdefault((s, g), []).append((lo, hi))
    seg_index = {(lo, hi): i for i, (_s, _g, _b, lo, hi) in enumerate(t.segments())}
    for s in range(t.n_sources):
        for g in range(t.n_groups):
            bits, earlier = words[s][g // 32]
            has = (bits >> (g % 32)) & 1
            assert bool(has) == ((s, g) in by_pair), (s, g)
            if has:
                pair = offs[s] + earlier + bin(bits & ((1 << (g % 32)) - 1) & 0xFFFFFFFF).count("1")
                segs = [seg_index[x] for x in by_pair[(s, g)]]
                assert (first[pair], first[pair + 1]) == (min(segs), max(segs) + 1), (s, g)
                lo, hi = min(x[0] for x in by_pair[(s, g)]), max(x[1] for x in by_pair[(s, g)])
                assert (link[pair], link[pair + 1]) == (lo, hi), (s, g)  # the pair's links


@pytest.mark.parametrize("chunk", [1, 7, 64])
@pytest.mark.parametrize("quantile", [False, True])
def test_a_build_in_chunks_is_the_one_piece_build(monkeypatch, chunk, quantile):
    """The build, write and read go a range of sources at a time (CHUNK_LINKS
    links each, a source with more alone): every chunking gives the layout,
    the bucket means and the attribute round trip of a one-chunk build."""
    topo = _random_topology(40, 90, 25, seed=3)
    delay = torch.rand(len(topo), generator=torch.Generator().manual_seed(4)) * 2.0 + 0.1
    weight = torch.rand(len(topo), generator=torch.Generator().manual_seed(5))
    q = dict(num_buckets=6) if quantile else dict(resolution=0.3)
    whole = SimulationTopology(topo, 90, 16, "cpu", delay=delay, attrs={"weight": weight}, **q)
    monkeypatch.setattr(SimulationTopology, "CHUNK_LINKS", chunk)
    parts = SimulationTopology(topo, 90, 16, "cpu", delay=delay, attrs={"weight": weight}, **q)
    assert len(parts._chunks) > 1
    assert torch.equal(parts.buf, whole.buf) and torch.equal(parts.perm, whole.perm)
    assert (parts.n_segments, parts.n_buckets, parts.d_min, parts.resolution) == \
        (whole.n_segments, whole.n_buckets, whole.d_min, whole.resolution)
    assert torch.equal(parts.read("weight"), weight)
    parts.write("weight", weight * 2)
    assert torch.equal(parts.read("weight"), weight * 2)

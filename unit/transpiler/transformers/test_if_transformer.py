"""
Unit tests for naer2.transpiler.transformers.if_transformer.

Pure AST rewriting — no network, no Triton compile. n2.spike() lowers
through a stub that records each site's (mask, time, bare) as a call, the
way the fused template's _SpikeSites collects them.
"""

import ast

import pytest

from naer2.transpiler.transformers import IfTransformer, MaskAliasTransformer


def _site(mask, time_expr, bare):
    return ast.parse(f"_site({mask}, {time_expr}, {bare})").body


def _lower(src, **kw):
    return ast.unparse(IfTransformer(_site, **kw).visit(ast.parse(src)))


def test_top_level_spike_lowered():
    out = _lower("def f(self):\n    n2.spike()\n")
    assert "n2.spike" not in out, "top-level n2.spike() must be lowered, not passed through"
    assert "_site(mask, t, True)" in out, "fires every lane the hook runs on: the root mask, at the default time"


def test_the_default_spike_time():
    assert "_site(mask, t_start, True)" in _lower("def f(self):\n    n2.spike()\n", default_spike_time="t_start")


def test_top_level_spike_explicit_time():
    assert "_site(mask, time + 1.0, False)" in _lower("def f(self):\n    n2.spike(time + 1.0)\n")
    assert "_site(mask, time, False)" in _lower("def f(self):\n    n2.spike(time=time)\n")


def test_top_level_spike_aliases_to_is_target_inside_a_link():
    # inside a per-link receive/send only the delivered neurons may fire: the root mask is rewritten to is_target
    tree = IfTransformer(_site).visit(ast.parse("def f(self):\n    n2.spike()\n"))
    aliased = ast.unparse(MaskAliasTransformer().visit(tree))
    assert "_site(is_target, t, True)" in aliased


def test_if_nested_spike_keeps_its_own_branch_mask():
    nested = _lower("def f(self):\n    if x > 1:\n        n2.spike()\n")
    assert "_m0 = mask & (x > 1)" in nested
    assert "_site(_m0, t, True)" in nested


def test_a_spike_without_a_lowering_raises():
    with pytest.raises(ValueError, match="spike_lowering"):
        IfTransformer().visit(ast.parse("def f(self):\n    n2.spike()\n"))


# ---- early returns: the rest of the hook runs where no return was taken (IfTransformer._absorb_returns)


def test_an_early_return_masks_the_rest_of_the_hook():
    out = _lower("def f(self):\n    x = a\n    if c:\n        return\n    p = x + 1\n", attrs={"p"})
    assert "return" not in out.split("\n", 1)[1], out  # (no bare return left)
    assert "_m0 = mask & c" in out and "p = tl.where(~_m0 & mask, x + 1, p)" in out, out


def test_a_nested_early_return_keeps_the_other_paths():
    """if c1: (if c2: return; p = 1); q = 2 -- p where c1 and not c2, q wherever no return was taken: under
    c1 and not c2, and under not c1 (a copy each)."""
    out = _lower("def f(self):\n    if c1:\n        if c2:\n            return\n        p = 1\n    q = 2\n",
                 attrs={"p", "q"})
    assert "_m0 = mask & c1" in out and "_m1 = _m0 & c2" in out, out
    assert "p = tl.where(~_m1 & _m0, 1, p)" in out and "q = tl.where(~_m1 & _m0, 2, q)" in out, out
    assert "q = tl.where(~_m0 & mask, 2, q)" in out, out


def test_a_temporary_after_an_early_return_is_computed_on_every_lane():
    # (its first assignment, now inside a branch: plain -- a where() would read it before it exists)
    out = _lower("def f(self):\n    if c:\n        return\n    t = 2 * a\n    p = t\n", attrs={"p"})
    assert "t = 2 * a" in out and "p = tl.where(~_m0 & mask, t, p)" in out, out


def test_a_spike_after_an_early_return_fires_where_no_return_was_taken():
    out = _lower("def f(self):\n    if c:\n        return\n    n2.spike()\n")
    assert "_site(~_m0 & mask, t, True)" in out, out


def test_a_hook_returns_nothing():
    with pytest.raises(NotImplementedError, match="returns nothing"):
        _lower("def f(self):\n    if c:\n        return 1\n")

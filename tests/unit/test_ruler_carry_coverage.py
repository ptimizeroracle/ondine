"""The carry-coverage benchmark's own logic: controls, verdict and the write guard.

The benchmark proves nothing unless its negative controls are the errors they
claim to be and its verdict needs them to fail. These tests pin that, with no
sampling run.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

PATH = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "ruler" / "carry_coverage.py"
)
spec = importlib.util.spec_from_file_location("carry_coverage", PATH)
bench = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bench
spec.loader.exec_module(bench)


def _cell(coverage=0.96, bias=0.0, se=0.001, draws=2000):
    return {"coverage": coverage, "bias": bias, "se": se, "draws": draws}


@pytest.fixture
def design():
    return bench.make_design("escalation (U_A inside U_B)", 1_000, seed=1)


def test_design_sizes_follow_the_pattern(design):
    assert design.in_b.sum() == 1_000
    assert design.in_a.sum() == 375
    assert design.s1.sum() == 375
    assert design.s2.sum() == 625


def test_naive_keeps_every_labelled_s1_row(design):
    rng = np.random.default_rng(0)
    rows_a = np.sort(rng.choice(np.flatnonzero(design.in_a), 200, replace=False))
    rows, kept = bench.naive_rows(rng, design, rows_a, 200)
    assert kept == 200  # A's rows fill the sample, so no top-up: the bias source
    assert set(rows_a) <= set(rows)
    assert design.s2[rows].sum() == 0


def test_naive_tops_up_from_the_rest_of_u_b(design):
    rng = np.random.default_rng(0)
    rows_a = np.sort(rng.choice(np.flatnonzero(design.s1), 50, replace=False))
    rows, kept = bench.naive_rows(rng, design, rows_a, 200)
    assert kept == 50
    assert len(rows) == 200
    assert len(set(rows)) == 200
    assert design.in_b[rows].all()


def test_leakage_fixes_only_rows_a_sampled_and_found_wrong(design):
    rng = np.random.default_rng(0)
    a_right = bench.exact_right(rng, design.in_a, 0.6)
    base = a_right & design.s1
    rows_a = np.sort(rng.choice(np.flatnonzero(design.in_a), 200, replace=False))
    right = bench.leak_right(rng, design, rows_a, a_right, base)
    changed = np.flatnonzero(right != base)
    wrong_sampled = rows_a[~a_right[rows_a]]
    assert set(changed) <= set(wrong_sampled)
    assert len(changed) == pytest.approx(0.5 * len(wrong_sampled), abs=1)
    assert (right | ~base).all()  # nothing that was right turned wrong


def test_exact_right_is_exact(design):
    right = bench.exact_right(np.random.default_rng(0), design.s2, 0.7)
    assert right.sum() == round(0.7 * design.s2.sum())
    assert not right[~design.s2].any()


def test_score_matches_the_rulers_estimate(design):
    rng = np.random.default_rng(0)
    right = bench.exact_right(rng, design.in_b, 0.8)
    unres = bench.unresolved_mask(rng, design.in_b, right, 0.05, 5.0)
    rows = np.sort(rng.choice(np.flatnonzero(design.in_b), 200, replace=False))
    got = bench.score(rows, right, unres, 1_000)
    want = bench.ruler_estimate(rows, right, unres, 1_000)
    assert got == pytest.approx(want)


@pytest.mark.parametrize(
    ("real", "controls", "expected"),
    [
        ([_cell()], [_cell(coverage=0.5, bias=0.3)], True),
        ([_cell(coverage=0.93)], [_cell(coverage=0.5)], False),  # real cell fails
        ([_cell(bias=0.004)], [_cell(coverage=0.5)], False),  # 4 SE of bias
        ([_cell()], [_cell()], False),  # a control that passes: no power
        ([_cell()], [], False),  # no control run
        ([], [_cell(coverage=0.5)], False),  # no real cell run
        ([_cell()], [_cell(coverage=0.99, bias=0.01)], True),  # caught by bias alone
    ],
)
def test_verdict_needs_real_cells_to_pass_and_controls_to_fail(
    real, controls, expected
):
    ok, _ = bench.verdict(real, controls)
    assert ok is expected


def test_zero_spread_zero_bias_passes_and_zero_spread_bias_does_not():
    assert bench.bias_ok(0.0, 0.0)
    assert not bench.bias_ok(0.01, 0.0)


def test_a_smoke_run_may_not_write_into_results():
    inside = bench.RESULTS / "carry-coverage.md"
    assert bench.refuse_results(inside, full=False) is not None
    assert bench.refuse_results(inside, full=True) is None
    assert bench.refuse_results(Path("/tmp/smoke.md"), full=False) is None


def test_quick_run_exits_2_when_aimed_at_results(capsys):
    assert bench.main(["--quick", "--sizes", "200"]) == 2
    assert "not a result" in capsys.readouterr().err


def test_coverage_rule_is_bonferroni_calibrated_at_2000_draws():
    # A correct sampler sits at 95% or above; the floor must be low enough
    # that 120 cells rarely fail by chance (about 93.4%), yet catch 93%.
    assert bench.coverage_ok(0.934, 2000)
    assert not bench.coverage_ok(0.930, 2000)
    assert bench.low_tail(1900, 2000) > 0.5


def test_bias_limit_is_the_bonferroni_normal_quantile():
    assert 3.5 < bench.SE_LIMIT < 3.56

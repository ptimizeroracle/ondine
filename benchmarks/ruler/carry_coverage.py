"""Step 4 of the Ruler's proof: coverage when labels are carried to a re-run.

A re-run (run B) of the same inputs as an earlier certified run (run A) reuses
A's blind labels. Its sample is drawn by ``ondine.ruler.sample.draw_carried``:
one simple random sample of B's delivered rows, of which the rows A's labels
cover are "carried" and the others are new. Certifying B from that sample
uses the same interval as any single field. This benchmark checks that the
interval still covers the truth.

PRE-REGISTRATION. Fixed before any full run; written and committed first.

Draws. Every draw is a run through the shipped code: A's sample comes from
``draw`` and B's from ``draw_carried``, with a different ``run_id`` for A and B
in every draw, so every draw has its own seed. The range is the Ruler's own:
``ondine.ruler.ruler._estimate`` on the sample's outcomes. For speed the loop
reads the same bounds from tables built by ``hypergeom_bounds`` (as simulate.py
does), and the first 3 draws of every cell are compared with ``_estimate``
itself; any difference stops the run.

Populations. One input row per row of U_A or U_B; U_A and U_B are the rows each
run delivered. S1 = U_A and U_B (labels can be carried), S2 = U_B and not U_A
(always new), A-only = U_A and not U_B (A's sample may hold them; B drops
them). Sizes, with N_B = |U_B|:

* escalation, U_A inside U_B: |U_A| = 0.375 N_B, so S1 = 0.375 N_B and
  S2 = 0.625 N_B (N_B = 200: the plan's 75 of 200 census case).
* drops, U_B inside U_A: |U_A| = 1.25 N_B, so S1 = N_B and S2 is empty.
* partial overlap: S1 = 0.7 N_B, S2 = 0.3 N_B, A-only = 0.3 N_B.

Cells. 3 patterns × N_B in {200, 1,000, 10,000, 100,000} × accuracy of B on S1
in {90%, 99.5%} × accuracy of B on S2 in {50%, 70%} (not for drops: S2 is
empty) × unresolved rows in {none, 5% at random, 5% with wrong rows 5 times as
likely} = 120 cells. Counts are exact (the right rows are a fixed number of
S1 and of S2 rows, placed at random), so the truth is a number, not an
estimate. An unresolved row is a property of the row (a label that does not
resolve), so a carried row keeps it. A is the earlier run: its own accuracy
does not matter here, only which rows it sampled.

Samples are shared by the cells of one (pattern, N_B): the sample does not
depend on who is right, so each draw is evaluated against every accuracy and
unresolved setting. Cells of one design are therefore not independent.
At N_B = 200 B's sample is a census, so coverage there is 100% by
construction; it is kept for the carried count, not for power.

Draws per cell: 2,000 at every N_B. The timing run showed no need to reduce
it at 100,000: sampling costs about 34 ms per draw there (under 4 ms at
10,000 and below), so the full run is projected at about 4 minutes.

Truth, for coverage: B's accuracy over all of U_B, counting an unresolved row
as the right or wrong it truly is: the range must cover it, as in simulate.py.
Truth, for bias: B's accuracy over the resolved rows of U_B. This is what the
Ruler's point estimate (right over resolved sampled rows, pooled over carried
and new rows) estimates when unresolved rows are drawn like any other. With
5% unresolved at random or among wrong rows it is not the all-rows accuracy,
and the benchmark does not pretend it is.

PASS rule for a real cell. The rule is calibrated so that a correct sampler
fails the whole benchmark by chance at most 5% of the time (family-wise, by
Bonferroni over the K = 120 real cells of the full design):

* coverage: the cell fails if its coverage is significantly below the
  interval's 95%: P(Binomial(draws, 0.95) <= covered draws) < 0.05 / 120. At
  2,000 draws that fails a cell under about 93.4%.
* bias: the cell fails if |mean point estimate − truth for bias| is at least
  z × sd / sqrt(draws), with z = the normal quantile at 1 − 0.05 / (2 × 120)
  (about 3.53); an exact zero with no spread passes.

A cell must pass both. A failure is never fixed by re-running with another
seed; a re-run with ``--seed`` is only reported next to it. (Amended before
any full run: the first draft used 94% and 3 SE per cell, which fails a
correct sampler by chance in about 1 run in 4.)

Negative controls. They must FAIL under the same rule (coverage or bias)
to show the simulation can see an error. Each is run in every cell listed.

(a) naive: keep ALL of A's labelled rows in S1, then top up with a simple
    random draw of the other rows of U_B until the sample has N_B's size (no
    top-up if A's rows already fill it), and treat the whole as one simple
    random sample. Cells: escalation, N_B in {1,000, 10,000, 100,000}, S1
    99.5%, S2 50%, no unresolved rows. It is not run on drops (S2 is empty,
    so over-representing S1 changes nothing) nor on partial overlap (there A's
    S1 rows are about as many as B's sample would hold, so the bias is small
    and this is not a test of power).
(b) leakage: the real ``draw_carried``, but B was tuned on A's sampled wrong
    rows: B shares A's mistakes on S1 (A is right on 60% of U_A, B right on
    the same rows) and is right on 70% of S2; then B is right on half of the
    rows A's sample found wrong (chosen at random per draw). The truth is B's
    accuracy including those fixed rows. Cells: all three patterns × N_B in
    {1,000, 10,000}, no unresolved rows.

VERDICT: PASS only if every real cell passes AND every control cell fails.
A real cell that fails is FAIL (the carried sample is not valid). A control
cell that passes is FAIL as well (the simulation could not see the error, so a
pass of the real cells proves nothing).

    uv run python benchmarks/ruler/carry_coverage.py

About 4 minutes (the report states the measured time). Writes
``results/carry-coverage.md`` and exits 1 if the verdict is FAIL. Options:
``--draws N`` (fewer draws), ``--quick`` (a tiny smoke run), ``--sizes`` (some
N_B only), ``--seed``, ``--out PATH``. A run with ``--quick``, fewer than 2,000
draws or only some N_B is not a result: it refuses to write ``results/``.
No API call is made.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from ondine.harness.status import RowStatus
from ondine.ruler.delivered import DeliveredValues
from ondine.ruler.intervals import hypergeom_bounds
from ondine.ruler.ruler import _estimate
from ondine.ruler.sample import DEFAULT_SIZE, draw, draw_carried

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ALPHA = 0.05
NOMINAL = 0.95  # the interval's coverage
FAMILY_ALPHA = 0.05  # chance a correct sampler fails the benchmark, at most
K_CELLS = 120  # real cells of the full design: the Bonferroni divisor
SE_LIMIT = NormalDist().inv_cdf(1 - FAMILY_ALPHA / (2 * K_CELLS))
DRAWS = 2000
CHECKED = 3  # draws per cell compared with the Ruler's own estimate
SEED = 20261209
SIZES = (200, 1_000, 10_000, 100_000)
FIELDS = ("label",)

#: Rows B delivered / A delivered, as shares of N_B: (|U_A|, |S1|).
PATTERNS = {
    "escalation (U_A inside U_B)": {"u_a": 0.375, "s1": 0.375},
    "drops (U_B inside U_A)": {"u_a": 1.25, "s1": 1.0},
    "partial overlap": {"u_a": 1.0, "s1": 0.7},
}
ACC1 = (0.90, 0.995)
ACC2 = (0.50, 0.70)
UNRESOLVED = (
    ("none", 0.0, 1.0),
    ("5% at random", 0.05, 1.0),
    ("5%, wrong rows 5x as likely", 0.05, 5.0),
)
NAIVE_SIZES = (1_000, 10_000, 100_000)
LEAK_SIZES = (1_000, 10_000)
LEAK_A_ACC = 0.60
LEAK_S2_ACC = 0.70
LEAK_FIXED = 0.5


# ── designs: who delivered what ──────────────────────────────────────────


@dataclass(frozen=True)
class Design:
    """One (pattern, N_B): the populations and the two runs' delivered views."""

    pattern: str
    N: int
    in_a: np.ndarray
    in_b: np.ndarray
    a: DeliveredValues
    b: DeliveredValues
    inputs: pd.DataFrame

    @property
    def name(self) -> str:
        return f"{self.pattern.split()[0]}-{self.N}"

    @property
    def s1(self) -> np.ndarray:
        return self.in_a & self.in_b

    @property
    def s2(self) -> np.ndarray:
        return self.in_b & ~self.in_a


def _view(run_id: str, delivers: np.ndarray, tag: str) -> DeliveredValues:
    """A view of what one run delivered: a value on delivered rows, None elsewhere."""
    count = delivers.size
    cells = tuple(1 if d else None for d in delivers.tolist())
    digest = hashlib.sha256(
        f"{tag}:{np.flatnonzero(delivers).tobytes().hex()}".encode()
    )
    return DeliveredValues(
        run_id=run_id,
        row_count=count,
        statuses=(RowStatus.ACCEPTED,) * count,
        models=("sim",) * count,
        values={FIELDS[0]: cells},
        fingerprint=digest.hexdigest(),
        checked=True,
        contract_fingerprint="sim",
    )


def make_design(pattern: str, N: int, seed: int) -> Design:
    shape = PATTERNS[pattern]
    u_a = round(shape["u_a"] * N)
    s1 = round(shape["s1"] * N)
    s2 = N - s1
    a_only = u_a - s1
    rows = s1 + s2 + a_only
    kind = np.random.default_rng([seed, N, len(pattern)]).permutation(rows)
    in_a = np.zeros(rows, bool)
    in_b = np.zeros(rows, bool)
    in_a[kind[:s1]] = in_b[kind[:s1]] = True  # S1
    in_b[kind[s1 : s1 + s2]] = True  # S2
    in_a[kind[s1 + s2 :]] = True  # A only
    return Design(
        pattern=pattern,
        N=N,
        in_a=in_a,
        in_b=in_b,
        a=_view("a", in_a, f"{pattern}:{N}:a"),
        b=_view("b", in_b, f"{pattern}:{N}:b"),
        inputs=pd.DataFrame({"x": np.arange(rows)}),
    )


@dataclass
class Draws:
    """The samples drawn for one design, by the shipped code."""

    rows_a: list[np.ndarray]
    rows_b: list[np.ndarray]
    carried: list[np.ndarray]
    seconds: float


def draw_samples(design: Design, draws: int) -> Draws:
    """``draw`` for A and ``draw_carried`` for B, a new run id for each draw."""
    rows_a, rows_b, carried = [], [], []
    started = time.time()
    s1, in_b = design.s1, design.in_b
    for i in range(draws):
        a = replace(design.a, run_id=f"carry-bench:{design.name}:{i}:a")
        b = replace(design.b, run_id=f"carry-bench:{design.name}:{i}:b")
        sample_a = draw(a, FIELDS, design.inputs)
        sample_b = draw_carried(b, FIELDS, design.inputs, sample_a, a)
        ra = np.array(sample_a.rows, dtype=np.int64)
        rb = np.array(sample_b.rows, dtype=np.int64)
        cr = np.array(sample_b.carried, dtype=np.int64)
        _check_draw(design, ra, rb, cr, s1, in_b)
        rows_a.append(ra)
        rows_b.append(rb)
        carried.append(cr)
    return Draws(rows_a, rows_b, carried, time.time() - started)


def _check_draw(design, rows_a, rows_b, carried, s1, in_b) -> None:
    """The invariants the benchmark relies on; a break is a bug, not a result."""
    want = min(DEFAULT_SIZE, int(in_b.sum()))
    ok = (
        in_b[rows_b].all()
        and len(rows_b) == want
        and np.isin(carried, rows_a).all()
        and np.isin(carried, rows_b).all()
        and s1[carried].all()
    )
    if not ok:
        raise SystemExit(f"{design.name}: draw_carried broke an invariant")


# ── intervals, per sample size ───────────────────────────────────────────


@cache
def bounds(n: int, N: int) -> tuple[np.ndarray, np.ndarray]:
    return hypergeom_bounds(np.arange(n + 1), n, N, ALPHA)


def score(rows: np.ndarray, right: np.ndarray, unres: np.ndarray, N: int):
    """The range and the point estimate for one sample, as the Ruler gives them.

    Returns (low, high, accuracy); accuracy is nan when no sampled row resolved.
    """
    n = len(rows)
    gone = unres[rows]
    x = int((right[rows] & ~gone).sum())
    u = int(gone.sum())
    low, high = bounds(n, N)
    resolved = n - u
    accuracy = x / resolved if resolved else math.nan
    return low[x] / N, high[x + u] / N, accuracy


def ruler_estimate(rows, right, unres, N):
    """The same numbers from the Ruler's own function, for the cross-check."""
    outcomes = [
        "unresolved" if unres[r] else "right" if right[r] else "wrong" for r in rows
    ]
    est = _estimate(N, outcomes, check=False)
    return est.low, est.high, est.accuracy


# ── labels ───────────────────────────────────────────────────────────────


def exact_right(rng, mask: np.ndarray, accuracy: float) -> np.ndarray:
    """Right on exactly round(accuracy × rows) of the ``mask`` rows, placed at random."""
    idx = np.flatnonzero(mask)
    out = np.zeros(mask.size, bool)
    out[rng.permutation(idx)[: round(accuracy * idx.size)]] = True
    return out


def unresolved_mask(rng, in_b, right, rate, wrong_weight) -> np.ndarray:
    """``rate`` of the rows of U_B unresolved; wrong rows ``wrong_weight`` times as likely."""
    out = np.zeros(in_b.size, bool)
    if rate == 0:
        return out
    idx = np.flatnonzero(in_b)
    weight = np.where(right[idx], 1.0, wrong_weight)
    pick = rng.choice(
        idx.size, round(rate * idx.size), replace=False, p=weight / weight.sum()
    )
    out[idx[pick]] = True
    return out


# ── results of a cell ────────────────────────────────────────────────────


@dataclass
class Tally:
    """One cell's draws: covered or not, width, and the point estimate's error."""

    covered: list[bool]
    width: list[float]
    error: list[float]
    truth: list[float]

    @classmethod
    def empty(cls) -> Tally:
        return cls([], [], [], [])

    def add(self, low, high, accuracy, truth_all, truth_resolved) -> None:
        self.covered.append(bool(low <= truth_all <= high))
        self.width.append(high - low)
        self.truth.append(truth_all)
        if not math.isnan(accuracy):
            self.error.append(accuracy - truth_resolved)

    def summary(self) -> dict:
        err = np.array(self.error)
        se = float(err.std(ddof=1) / math.sqrt(err.size)) if err.size > 1 else 0.0
        return {
            "draws": len(self.covered),
            "coverage": float(np.mean(self.covered)),
            "width": float(np.mean(self.width)),
            "truth": float(np.mean(self.truth)),
            "bias": float(err.mean()),
            "se": se,
        }


def bias_ok(bias: float, se: float) -> bool:
    """Within SE_LIMIT Monte Carlo SE of the truth; an exact zero with no spread passes."""
    return abs(bias) < SE_LIMIT * se or abs(bias) < 1e-12


def low_tail(covered: int, draws: int, p: float = NOMINAL) -> float:
    """P(Binomial(draws, p) <= covered), summed exactly in log space."""
    logs = [
        math.lgamma(draws + 1)
        - math.lgamma(k + 1)
        - math.lgamma(draws - k + 1)
        + k * math.log(p)
        + (draws - k) * math.log1p(-p)
        for k in range(covered + 1)
    ]
    top = max(logs)
    return min(1.0, math.exp(top) * sum(math.exp(x - top) for x in logs))


def coverage_ok(coverage: float, draws: int) -> bool:
    """Not significantly below 95%, Bonferroni over the design's real cells."""
    return low_tail(round(coverage * draws), draws) >= FAMILY_ALPHA / K_CELLS


def passes(cell: dict) -> bool:
    return coverage_ok(cell["coverage"], cell["draws"]) and bias_ok(
        cell["bias"], cell["se"]
    )


def z_of(cell: dict) -> float:
    if cell["se"] > 0:
        return cell["bias"] / cell["se"]
    return 0.0 if abs(cell["bias"]) < 1e-12 else math.inf


def verdict(real: list[dict], controls: list[dict]) -> tuple[bool, str]:
    """PASS only if every real cell passes and every control cell fails."""
    broken = [c for c in real if not passes(c)]
    blind = [c for c in controls if passes(c)]
    if not broken and not blind and real and controls:
        return True, "every cell covers and is unbiased; both controls are caught"
    why = []
    if broken:
        why.append(f"{len(broken)} real cell(s) fail")
    if blind:
        why.append(f"{len(blind)} control cell(s) were not caught (no power there)")
    if not real or not controls:
        why.append("no real or no control cell was run")
    return False, "; ".join(why)


# ── cells ────────────────────────────────────────────────────────────────


def real_cells(design: Design, samples: Draws, rng) -> list[dict]:
    """Every accuracy × unresolved cell of one design, on the shared samples."""
    out = []
    N = design.N
    s2_accs = ACC2 if design.s2.any() else (None,)
    for acc1 in ACC1:
        for acc2 in s2_accs:
            right = exact_right(rng, design.s1, acc1)
            if acc2 is not None:
                right |= exact_right(rng, design.s2, acc2)
            for label, rate, weight in UNRESOLVED:
                unres = unresolved_mask(rng, design.in_b, right, rate, weight)
                truth_all = right[design.in_b].sum() / N
                kept = design.in_b & ~unres
                truth_res = right[kept].sum() / kept.sum()
                tally = Tally.empty()
                for i, rows in enumerate(samples.rows_b):
                    got = score(rows, right, unres, N)
                    if i < CHECKED:
                        _agree(got, ruler_estimate(rows, right, unres, N), design)
                    tally.add(*got, truth_all, truth_res)
                out.append(
                    {
                        "family": "real",
                        "pattern": design.pattern,
                        "N": N,
                        "acc1": acc1,
                        "acc2": acc2,
                        "unresolved": label,
                        "carried": float(np.mean([len(c) for c in samples.carried])),
                        "size": len(samples.rows_b[0]),
                        **tally.summary(),
                    }
                )
    return out


def _agree(got, ruler, design) -> None:
    """The table-based range must be the Ruler's own; a gap is a bug here."""
    same = (
        math.isclose(got[0], ruler[0], abs_tol=1e-12)
        and math.isclose(got[1], ruler[1], abs_tol=1e-12)
        and (
            (math.isnan(got[2]) and ruler[2] is None)
            or (ruler[2] is not None and math.isclose(got[2], ruler[2], abs_tol=1e-12))
        )
    )
    if not same:
        raise SystemExit(f"{design.name}: tables differ from the Ruler: {got} {ruler}")


def naive_rows(rng, design: Design, rows_a: np.ndarray, n: int):
    """Control (a): all of A's labelled S1 rows, topped up at random to ``n``.

    Returns the sample's rows and how many of them are A's labelled rows.
    """
    keep = rows_a[design.s1[rows_a]]
    taken = np.zeros(design.in_b.size, bool)
    taken[keep] = True
    rest = np.flatnonzero(design.in_b & ~taken)
    need = max(n - keep.size, 0)
    extra = rest[rng.choice(rest.size, min(need, rest.size), replace=False)]
    return np.sort(np.concatenate([keep, extra])), keep.size


def naive_cell(design: Design, samples: Draws, rng) -> dict:
    N = design.N
    right = exact_right(rng, design.s1, 0.995) | exact_right(rng, design.s2, 0.50)
    unres = np.zeros(right.size, bool)
    truth = right[design.in_b].sum() / N
    n = len(samples.rows_b[0])
    tally = Tally.empty()
    kept = []
    for rows_a in samples.rows_a:
        rows, labelled = naive_rows(rng, design, rows_a, n)
        kept.append(labelled)
        tally.add(*score(rows, right, unres, N), truth, truth)
    return {
        "family": "naive",
        "pattern": design.pattern,
        "N": N,
        "acc1": 0.995,
        "acc2": 0.50,
        "unresolved": "none",
        "carried": float(np.mean(kept)),
        "size": n,
        **tally.summary(),
    }


def leak_right(rng, design: Design, rows_a: np.ndarray, a_right, base) -> np.ndarray:
    """Control (b): B right on half the rows A's sample found wrong."""
    wrong = rows_a[~a_right[rows_a]]
    fixed = rng.permutation(wrong)[: round(LEAK_FIXED * wrong.size)]
    right = base.copy()
    right[fixed] = True
    return right


def leak_cell(design: Design, samples: Draws, rng) -> dict:
    N = design.N
    a_right = exact_right(rng, design.in_a, LEAK_A_ACC)
    base = (a_right & design.s1) | exact_right(rng, design.s2, LEAK_S2_ACC)
    unres = np.zeros(base.size, bool)
    tally = Tally.empty()
    for rows_a, rows_b in zip(samples.rows_a, samples.rows_b, strict=True):
        right = leak_right(rng, design, rows_a, a_right, base)
        truth = right[design.in_b].sum() / N
        tally.add(*score(rows_b, right, unres, N), truth, truth)
    return {
        "family": "leakage",
        "pattern": design.pattern,
        "N": N,
        "acc1": LEAK_A_ACC,
        "acc2": LEAK_S2_ACC,
        "unresolved": "none",
        "carried": float(np.mean([len(c) for c in samples.carried])),
        "size": len(samples.rows_b[0]),
        **tally.summary(),
    }


# ── report ───────────────────────────────────────────────────────────────


def _acc(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _flag(cell: dict) -> str:
    if passes(cell):
        return "ok"
    if not coverage_ok(cell["coverage"], cell["draws"]):
        return "fail (coverage)"
    return "fail (bias)"


def _table(cells: list[dict], pattern: bool = False) -> list[str]:
    head = (
        ("| pattern " if pattern else "")
        + "| N_B | B on S1 | B on S2 | unresolved | accuracy | carried | coverage "
        "| mean width | bias (points) | bias (MC SE) | |"
    )
    rule = (
        "|---" if pattern else ""
    ) + "|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|"
    lines = [head, rule]
    for c in cells:
        lines.append(
            (f"| {c['pattern']} " if pattern else "")
            + f"| {c['N']:,} | {_acc(c['acc1'])} | {_acc(c['acc2'])} | {c['unresolved']} "
            f"| {c['truth']:.1%} | {c['carried']:.1f} of {c['size']} "
            f"| {c['coverage']:.2%} | {c['width']:.4f} "
            f"| {100 * c['bias']:+.3f} | {z_of(c):+.1f} | {_flag(c)} |"
        )
    return lines


def write_report(real, controls, ok, why, draws, seconds, seed, out) -> list[str]:
    lowest = min(real, key=lambda c: c["coverage"])
    widest = max(real, key=lambda c: abs(z_of(c)))
    lines = [
        "# Coverage of carried labels",
        "",
        f"{len(real)} real cells and {len(controls)} control cells, {draws:,} draws "
        f"per cell, seed {seed}, {seconds:.0f} s. Pass rule: coverage not "
        f"significantly below 95% and |bias| < {SE_LIMIT:.2f} Monte Carlo SE in "
        f"every real cell (Bonferroni over {K_CELLS} cells, family-wise "
        f"{FAMILY_ALPHA:.0%}); both "
        "negative controls must fail. Pre-registered in the docstring of "
        "`benchmarks/ruler/carry_coverage.py`.",
        "",
        f"**{'PASS' if ok else 'FAIL'}**: {why}.",
        "",
        f"Lowest real coverage {lowest['coverage']:.2%} "
        f"({lowest['pattern']}, N_B={lowest['N']:,}, S1 {_acc(lowest['acc1'])}, "
        f"S2 {_acc(lowest['acc2'])}, unresolved {lowest['unresolved']}). "
        f"Largest bias {z_of(widest):+.1f} MC SE "
        f"({widest['pattern']}, N_B={widest['N']:,}).",
        "",
        "Accuracy is B's accuracy over all of U_B (unresolved rows counted as "
        "they truly are); bias is the mean pooled point estimate minus B's "
        "accuracy over its resolved rows. Carried is the mean number of "
        "carried rows of the sample. At N_B=200 the sample is a census, so "
        "coverage is 100% by construction. Cells of one pattern and N_B share "
        "their draws.",
    ]
    for pattern in PATTERNS:
        cells = [c for c in real if c["pattern"] == pattern]
        if cells:
            lines += ["", f"## {pattern}", "", *_table(cells)]
    lines += [
        "",
        "## Negative controls (must fail)",
        "",
        "A control fails under the same rule as a real cell (coverage "
        f"significantly below 95%, or bias at {SE_LIMIT:.2f} MC SE or more). "
        "`fail` below means the simulation saw the error.",
    ]
    for family, title in (
        (
            "naive",
            "Naive: all of A's labelled S1 rows plus a random top-up, as one simple random sample",
        ),
        (
            "leakage",
            "Leakage: B tuned on A's sampled wrong rows (A right 60%, B right on half of them)",
        ),
    ):
        cells = [c for c in controls if c["family"] == family]
        if cells:
            lines += ["", f"### {title}", "", *_table(cells, pattern=True)]
    lines += ["", f"**Verdict: {'PASS' if ok else 'FAIL'}**"]
    text = "\n".join(lines) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return lines


# ── main ─────────────────────────────────────────────────────────────────


def refuse_results(out: Path, full: bool) -> str | None:
    """Why a run may not write into ``results/``, or None. Only a full run is a result."""
    inside = RESULTS.resolve() in out.resolve().parents
    if inside and not full:
        return (
            "a smoke run (--quick, fewer than 2,000 draws or some N_B only) "
            "is not a result: pass --out outside results/"
        )
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--quick", action="store_true", help="a tiny smoke run")
    parser.add_argument("--sizes", type=lambda s: tuple(int(v) for v in s.split(",")))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=RESULTS / "carry-coverage.md")
    args = parser.parse_args(argv)

    draws = 25 if args.quick else args.draws
    sizes = args.sizes or SIZES
    full = not args.quick and draws >= DRAWS and set(sizes) == set(SIZES)
    reason = refuse_results(args.out, full)
    if reason:
        print(reason, file=sys.stderr)
        return 2

    started = time.time()
    real: list[dict] = []
    controls: list[dict] = []
    for p, pattern in enumerate(PATTERNS):
        for N in sizes:
            rng = np.random.default_rng([args.seed, p, N])
            design = make_design(pattern, N, args.seed)
            samples = draw_samples(design, draws)
            real += real_cells(design, samples, rng)
            if pattern.startswith("escalation") and N in NAIVE_SIZES:
                controls.append(naive_cell(design, samples, rng))
            if N in LEAK_SIZES:
                controls.append(leak_cell(design, samples, rng))
            print(
                f"{design.name}: {draws} draws, sampling {samples.seconds:.1f} s "
                f"({1000 * samples.seconds / draws:.1f} ms per draw)",
                flush=True,
            )

    ok, why = verdict(real, controls)
    seconds = time.time() - started
    lines = write_report(real, controls, ok, why, draws, seconds, args.seed, args.out)
    print("\n".join(lines[:9]))
    shown = args.out.resolve()
    print(
        f"wrote {shown.relative_to(HERE.parent.parent) if HERE.parent.parent in shown.parents else shown}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

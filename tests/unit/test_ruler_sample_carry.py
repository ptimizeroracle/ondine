"""A sample that carries an earlier run's labelled rows, and stays an exact SRS.

Run B re-runs the inputs of run A. B's sample is one simple random sample of
B's own delivered rows (U_B); the rows A's labels already cover are reused
where the draw allows it. If the coordination kept every carried row, the
sample would over-represent the rows A happened to draw, so the first tests
check uniformity, not only counts.

Design: the carry plan, build step 1 (coordinated SRS).
"""

from __future__ import annotations

import copy
import json
import math
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from ondine.harness.status import RowStatus
from ondine.ruler import CertificationError
from ondine.ruler.delivered import DeliveredValues, _fingerprint
from ondine.ruler.sample import (
    Sample,
    _coordinate,
    draw,
    draw_carried,
)

FIELDS = ["intent"]


def _view(run_id: str, delivered, rows: int) -> DeliveredValues:
    """A run of ``rows`` input rows that delivered ``intent`` on ``delivered``."""
    present = set(delivered)
    values = {"intent": tuple("refund" if r in present else None for r in range(rows))}
    return DeliveredValues(
        run_id=run_id,
        row_count=rows,
        statuses=(RowStatus.ACCEPTED,) * rows,
        models=(None,) * rows,
        values=values,
        fingerprint=_fingerprint(values),
        checked=True,
        contract_fingerprint="c",
    )


def _inputs(rows: int) -> pd.DataFrame:
    return pd.DataFrame({"x": range(rows)})


def _pair(a_rows, b_rows, rows, *, size_a, size_b=None, run_b="run-b"):
    """Run A with its sample, and run B's carried sample."""
    view_a = _view("run-a", a_rows, rows)
    sample_a = draw(view_a, FIELDS, _inputs(rows), size=size_a)
    view_b = _view(run_b, b_rows, rows)
    sample_b = draw_carried(
        view_b, FIELDS, _inputs(rows), sample_a, view_a, size=size_b
    )
    return view_a, sample_a, view_b, sample_b


# ---------------------------------------------------------------------------
# t1: the sample is an exact SRS of U_B
# ---------------------------------------------------------------------------


def _trial_rng(seed: int):
    return np.random.default_rng(seed)


def _all_subsets_seen(counts, universe: int, n: int) -> tuple[float, int]:
    """Chi-squared of the subset counts against uniform, and its degrees of freedom."""
    trials = sum(counts.values())
    cells = math.comb(universe, n)
    expected = trials / cells
    chi = sum((c - expected) ** 2 / expected for c in counts.values())
    chi += (cells - len(counts)) * expected
    return chi, cells - 1


def _simulate(coordinate, trials: int):
    """Draw s_A from U_A, coordinate B's sample from it, count what B drew."""
    union_a = list(range(8))
    union_b = list(range(2, 12))
    n_a, n_b = 3, 4
    rng = _trial_rng(2026)
    subsets: Counter = Counter()
    inclusion: Counter = Counter()
    for _ in range(trials):
        earlier = sorted(rng.choice(union_a, size=n_a, replace=False).tolist())
        rows, _ = coordinate(rng, earlier, union_a, union_b, n_b)
        subsets[frozenset(rows)] += 1
        inclusion.update(rows)
    return subsets, inclusion


def _keep_every_carried_row(rng, earlier_rows, union_a, union_b, n):
    """The tempting wrong rule: keep all of s_A inside U_B, fill up from the rest."""
    kept = [r for r in earlier_rows if r in set(union_b)]
    rest = [r for r in union_b if r not in set(kept)]
    extra = rng.choice(rest, size=max(0, n - len(kept)), replace=False).tolist()
    rows = sorted([*kept, *extra][:n])
    return tuple(int(r) for r in rows), tuple(kept)


def test_the_coordinated_sample_is_uniform_over_every_subset_and_every_row():
    trials = 100_000
    subsets, inclusion = _simulate(_coordinate, trials)

    chi, degrees = _all_subsets_seen(subsets, 10, 4)

    assert len(subsets) == math.comb(10, 4)  # every subset of U_B is reachable
    # 99.9th percentile of chi-squared at 209 degrees of freedom is about 272.
    assert chi < 275, (chi, degrees)
    expected = trials * 4 / 10
    spread = math.sqrt(trials * 0.4 * 0.6)
    for row in range(2, 12):  # rows only A could label and rows only B can
        assert abs(inclusion[row] - expected) < 5 * spread, row
    assert set(inclusion) == set(range(2, 12))


def test_the_test_has_the_power_to_see_a_sample_that_keeps_every_carried_row():
    subsets, inclusion = _simulate(_keep_every_carried_row, 20_000)

    chi, _ = _all_subsets_seen(subsets, 10, 4)
    expected = 20_000 * 4 / 10

    assert chi > 1_000  # nowhere near uniform
    # A's rows in the overlap (2..7) are over-sampled against B-only rows (8..11).
    assert inclusion[3] > expected * 1.05 or inclusion[10] < expected * 0.95


# ---------------------------------------------------------------------------
# t2, t3: what is carried
# ---------------------------------------------------------------------------


def test_an_escalation_that_adds_rows_is_a_census_of_b_with_a_carried_and_the_rest_new():
    # A delivered 75 of 200 rows and sampled them all (a census); B delivers all 200.
    a_rows = range(0, 75)
    view_a, sample_a, view_b, sample_b = _pair(a_rows, range(200), 200, size_a=200)

    assert sample_a.census
    assert sample_b.census
    assert sample_b.rows == tuple(range(200))
    assert sample_b.carried == tuple(range(75))
    assert len(sample_b.rows) - len(sample_b.carried) == 125
    assert sample_b.carried_from == "run-a"
    assert sample_b.population_size == 200


def test_carried_rows_are_only_rows_a_labelled_that_b_also_delivered():
    # B delivers rows 30..99 only: A's rows below 30 are no longer in U_B.
    a_rows = range(0, 100)
    for run_b in ("run-b", "run-b2", "run-b3", "run-b4", "run-b5"):
        _, sample_a, _, sample_b = _pair(
            a_rows, range(30, 100), 100, size_a=40, size_b=50, run_b=run_b
        )

        carried = set(sample_b.carried)
        assert carried <= set(sample_a.rows)
        assert carried <= set(range(30, 100))
        assert carried <= set(sample_b.rows)
        assert set(sample_b.rows) <= set(range(30, 100))
        assert len(sample_b.rows) == 50


# ---------------------------------------------------------------------------
# t4: derived, never chosen
# ---------------------------------------------------------------------------


def test_the_same_pair_of_runs_always_gives_the_same_carried_sample():
    first = _pair(range(150), range(200), 200, size_a=60, size_b=80)[3]
    again = _pair(range(150), range(200), 200, size_a=60, size_b=80)[3]
    other = _pair(range(150), range(200), 200, size_a=60, size_b=80, run_b="run-c")[3]

    assert (first.seed, first.rows, first.carried) == (
        again.seed,
        again.rows,
        again.carried,
    )
    assert other.seed != first.seed
    assert other.rows != first.rows


# ---------------------------------------------------------------------------
# t5: restore redraws, and refuses what was edited
# ---------------------------------------------------------------------------


def test_restore_redraws_a_carried_sample_and_refuses_an_edited_one():
    view_a, sample_a, view_b, sample_b = _pair(
        range(150), range(200), 200, size_a=60, size_b=80
    )
    saved = json.loads(json.dumps(sample_b.to_dict()))

    back = Sample.restore(saved, view_b, FIELDS, sample_a, view_a)

    assert (back.rows, back.carried, back.carried_from, back.seed) == (
        sample_b.rows,
        sample_b.carried,
        sample_b.carried_from,
        sample_b.seed,
    )
    assert back.inputs.empty

    swapped = copy.deepcopy(saved)
    swapped["rows"][0] = next(r for r in range(200) if r not in saved["rows"])
    with pytest.raises(CertificationError, match="cannot be redrawn"):
        Sample.restore(swapped, view_b, FIELDS, sample_a, view_a)

    # A carried row that was not carried is the same kind of edit.
    claimed = copy.deepcopy(saved)
    claimed["carried"] = saved["carried"][:-1]
    with pytest.raises(CertificationError, match="cannot be redrawn"):
        Sample.restore(claimed, view_b, FIELDS, sample_a, view_a)

    with pytest.raises(CertificationError, match="earlier"):
        Sample.restore(saved, view_b, FIELDS)


# ---------------------------------------------------------------------------
# t6: a plain sample is as it was
# ---------------------------------------------------------------------------


def test_a_plain_sample_draws_and_saves_exactly_as_before():
    rows = 40
    values = {"intent": tuple(None if r % 5 == 0 else "refund" for r in range(rows))}
    view = DeliveredValues(
        "run-a",
        rows,
        (RowStatus.ACCEPTED,) * rows,
        (None,) * rows,
        values,
        _fingerprint(values),
        True,
        "c",
    )

    sample = draw(view, FIELDS, _inputs(rows), size=12)

    assert sample.to_dict() == {
        "seed": 15091631316384851180,
        "fields": ["intent"],
        "population_size": 32,
        "rows": [1, 6, 7, 8, 9, 12, 16, 17, 19, 21, 22, 27],
        "rule": "12 rows",
    }
    assert sample.carried == ()
    assert sample.carried_from is None
    again = Sample.restore(sample.to_dict(), view, FIELDS)
    assert again.rows == sample.rows


# ---------------------------------------------------------------------------
# What a carried sample refuses
# ---------------------------------------------------------------------------


def test_a_carried_sample_refuses_what_would_make_the_labels_not_apply():
    view_a = _view("run-a", range(100), 100)
    sample_a = draw(view_a, FIELDS, _inputs(100), size=30)
    view_b = _view("run-b", range(100), 100)

    longer = _view("run-b", range(100), 120)
    with pytest.raises(CertificationError, match="rows"):
        draw_carried(longer, FIELDS, _inputs(120), sample_a, view_a, size=30)

    with pytest.raises(CertificationError, match="same run"):
        draw_carried(view_a, FIELDS, _inputs(100), sample_a, view_a, size=30)

    with pytest.raises(CertificationError, match="fields"):
        draw_carried(view_b, ["other"], _inputs(100), sample_a, view_a, size=30)

    chained = draw_carried(view_b, FIELDS, _inputs(100), sample_a, view_a, size=30)
    third = _view("run-c", range(100), 100)
    with pytest.raises(CertificationError, match="carried"):
        draw_carried(third, FIELDS, _inputs(100), chained, view_b, size=30)

    with pytest.raises(CertificationError, match="not both"):
        draw_carried(
            view_b, FIELDS, _inputs(100), sample_a, view_a, size=30, precision=0.05
        )

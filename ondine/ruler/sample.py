"""The rows drawn to certify a run.

One sample per run, drawn by Ondine from the rows that delivered a value for
at least one certifiable field. Each field's sample is the drawn rows inside
that field's population: a simple random sample of it, given its size.

The seed is derived from the run (its id and the fingerprint of what it
delivered), never chosen by the caller: drawing again on the same result
returns the same rows, so a sample cannot be redrawn until the number looks
good.

A re-run of the same inputs can reuse an earlier run's labelled rows
(:func:`draw_carried`). Its sample is one simple random sample of its own
delivered rows, averaged over the earlier run's random draw, and on one
condition: what the re-run delivered must not depend on which rows the earlier
run drew. (Given an earlier sample that was seen, and a re-run changed by
looking at it, the sample is not a simple random sample.) The earlier sample
only decides which of the drawn rows already have a label. Keeping every
earlier row would over-represent them, so the draw is coordinated, never "all
earlier rows plus a top-up". :mod:`ondine.ruler.carry` checks the condition as
far as it can be checked.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ondine.ruler.delivered import CertificationError
from ondine.ruler.intervals import hypergeom_bounds

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ondine.ruler.delivered import DeliveredValues

DEFAULT_SIZE = 200


@dataclass(frozen=True, eq=False)
class Sample:
    """Rows Ondine drew from one run, bound to what that run delivered.

    Attributes:
        run_id: The run the rows were drawn from.
        fingerprint: The delivered values they were drawn from. Certifying a
            result whose values differ is refused.
        seed: Derived from the run; recorded, never chosen.
        fields: The certifiable fields the population was built from.
        population_size: Rows that delivered at least one of ``fields``.
        rows: The drawn rows, in input order.
        rule: How the size was set, in words.
        inputs: The drawn rows' input columns, indexed by row: what a person
            needs to label them. Never the model's answer.
        carried: The drawn rows an earlier run's labels cover, when this
            sample was drawn by :func:`draw_carried`; empty otherwise.
        carried_from: The earlier run those labels are from; None for a plain
            sample.
    """

    run_id: str
    fingerprint: str
    seed: int
    fields: tuple[str, ...]
    population_size: int
    rows: tuple[int, ...]
    rule: str
    inputs: pd.DataFrame = field(repr=False)
    carried: tuple[int, ...] = ()
    carried_from: str | None = None

    @property
    def census(self) -> bool:
        """True when every row of the population was drawn: no sampling range."""
        return len(self.rows) == self.population_size

    def check(self, delivered: DeliveredValues, fields: Sequence[str]) -> None:
        """Refuse a run, values or fields this sample was not drawn for.

        Raises:
            CertificationError: The sample is of another run, the delivered
                values changed since it was drawn, or it was not drawn for
                one of ``fields``.
        """
        if self.run_id != delivered.run_id:
            raise CertificationError(
                f"the sample was drawn from run {self.run_id[:8]}…, not this run "
                f"({delivered.run_id[:8]}…); draw a sample from this result"
            )
        if self.fingerprint != delivered.fingerprint:
            raise CertificationError(
                "the delivered values changed since the sample was drawn; "
                "the sample no longer represents the column"
            )
        outside = [name for name in fields if name not in self.fields]
        if outside:
            raise CertificationError(
                f"the sample was not drawn for {', '.join(map(repr, outside))}"
            )

    def to_dict(self) -> dict[str, Any]:
        """What :meth:`restore` needs to redraw this sample: plain data, no inputs.

        What only a carried sample has is left out of a plain one, so a plain
        sample's data is as it always was.
        """
        data: dict[str, Any] = {
            "seed": self.seed,
            "fields": list(self.fields),
            "population_size": self.population_size,
            "rows": list(self.rows),
            "rule": self.rule,
        }
        if self.carried_from is not None:
            data["carried_from"] = self.carried_from
            data["carried"] = list(self.carried)
        return data

    @classmethod
    def restore(
        cls,
        saved: Mapping[str, Any],
        delivered: DeliveredValues,
        fields: Sequence[str],
        earlier: Sample | None = None,
        earlier_delivered: DeliveredValues | None = None,
    ) -> Sample:
        """The sample saved by :meth:`to_dict`, redrawn from ``delivered`` and compared.

        The draw is derived from the run, so redrawing with the saved size
        must give the saved rows. If it does not (another numpy, or other
        values), the saved rows are refused: they are not a random sample of
        what is certified. The restored sample holds no input columns.

        A carried sample is redrawn from the earlier run's sample and values
        too, and the rows it carried must be the saved ones.

        Args:
            saved: The data :meth:`to_dict` made.
            delivered: The run's delivered values.
            fields: The certifiable fields.
            earlier: For a carried sample: the earlier run's sample.
            earlier_delivered: For a carried sample: the earlier run's values.

        Raises:
            CertificationError: The redraw differs from the saved sample, or a
                carried sample is restored without its earlier run (or a plain
                one with it).
        """
        rows = tuple(saved["rows"])
        carried_from = saved.get("carried_from")
        if (carried_from is None) != (earlier is None):
            raise CertificationError(
                "a carried sample is restored with the earlier run's sample and "
                "values, a plain one without; the saved sample is "
                f"{'carried' if carried_from is not None else 'plain'}"
            )
        carried: tuple[int, ...] = ()
        if earlier is None:
            seed, redrawn, _, population = _pick(delivered, fields, len(rows), None)
            matches = True
        else:
            if earlier_delivered is None:
                raise CertificationError(
                    "restoring a carried sample needs the earlier run's values"
                )
            seed, redrawn, _, population, carried = _pick_carried(
                delivered, fields, earlier, earlier_delivered, len(rows), None
            )
            matches = (
                carried == tuple(saved["carried"]) and earlier.run_id == carried_from
            )
        if (
            not matches
            or (seed, redrawn, population)
            != (saved["seed"], rows, saved["population_size"])
            or list(fields) != list(saved["fields"])
        ):
            raise CertificationError(
                "the saved sample cannot be redrawn from this run's values "
                f"(redraw gives {len(redrawn)} rows of {population}, seed {seed}; "
                f"saved: {len(rows)} rows of {saved['population_size']}, "
                f"seed {saved['seed']}); it is not a random sample of them"
            )
        return cls(
            run_id=delivered.run_id,
            fingerprint=delivered.fingerprint,
            seed=seed,
            fields=tuple(fields),
            population_size=population,
            rows=rows,
            rule=str(saved["rule"]),
            inputs=pd.DataFrame(index=list(rows)),
            carried=carried,
            carried_from=carried_from,
        )


def draw(
    delivered: DeliveredValues,
    fields: Sequence[str],
    inputs: pd.DataFrame,
    *,
    size: int | None = None,
    precision: float | None = None,
) -> Sample:
    """Draw the run's sample.

    Args:
        delivered: The run's delivered values.
        fields: The certifiable fields.
        inputs: The run's input columns, one row per input row, in order.
        size: Rows to draw (default 200). Exclusive with ``precision``.
        precision: Half-width the range should not exceed at worst (50%
            accuracy), as a share, e.g. 0.03; sets the size before drawing.

    Raises:
        CertificationError: Both or a non-positive ``size``/``precision``, or
            no delivered row to draw from.
    """
    seed, rows, rule, population = _pick(delivered, fields, size, precision)
    return Sample(
        run_id=delivered.run_id,
        fingerprint=delivered.fingerprint,
        seed=seed,
        fields=tuple(fields),
        population_size=population,
        rows=rows,
        rule=rule,
        inputs=inputs.iloc[list(rows)].copy(),
    )


def draw_carried(
    delivered: DeliveredValues,
    fields: Sequence[str],
    inputs: pd.DataFrame,
    earlier: Sample,
    earlier_delivered: DeliveredValues,
    *,
    size: int | None = None,
    precision: float | None = None,
) -> Sample:
    """Draw a re-run's sample so that rows an earlier run's labels cover are reused.

    The result is a simple random sample of this run's delivered rows, of the
    size :func:`draw` would give, averaged over the earlier run's random draw
    and provided that this run's delivered values do not depend on which rows
    that draw picked. If they do (the run was tuned on the earlier sample), the
    sample is biased towards the rows it was tuned on. The earlier sample only
    decides which drawn rows are ``carried``: they already have a label. The
    other drawn rows are new.

    Args:
        delivered: This run's delivered values.
        fields: The certifiable fields; those the earlier sample was drawn for.
        inputs: This run's input columns, one row per input row, in order.
        earlier: The earlier run's plain sample, on the same inputs.
        earlier_delivered: The earlier run's delivered values.
        size: Rows to draw (default 200). Exclusive with ``precision``.
        precision: As for :func:`draw`.

    Raises:
        CertificationError: Both or a non-positive ``size``/``precision``, no
            delivered row, or an earlier sample that cannot be carried (the
            same run, other fields or row count, or itself carried).
    """
    seed, rows, rule, population, carried = _pick_carried(
        delivered, fields, earlier, earlier_delivered, size, precision
    )
    return Sample(
        run_id=delivered.run_id,
        fingerprint=delivered.fingerprint,
        seed=seed,
        fields=tuple(fields),
        population_size=population,
        rows=rows,
        rule=rule,
        inputs=inputs.iloc[list(rows)].copy(),
        carried=carried,
        carried_from=earlier.run_id,
    )


def _union(delivered: DeliveredValues, fields: Sequence[str]) -> list[int]:
    """The rows that delivered at least one of ``fields``, in input order."""
    return sorted({row for name in fields for row in delivered.population(name)})


def _exclusive(size: int | None, precision: float | None) -> None:
    """Refuse both a size and a precision, before anything else is looked at."""
    if size is not None and precision is not None:
        raise CertificationError("give a size or a precision, not both")


def _size_and_rule(
    size: int | None, precision: float | None, population: int
) -> tuple[int, str]:
    """The rows to draw and how that was set, from a size or a precision."""
    if precision is not None:
        if not 0 < precision < 0.5:
            raise CertificationError("precision must be between 0 and 0.5, e.g. 0.03")
        size = size_for_precision(precision, population)
        return size, f"precision ±{precision:.1%} at worst ({size} rows)"
    size = DEFAULT_SIZE if size is None else size
    if size < 1:
        raise CertificationError("size must be at least 1")
    return size, f"{size} rows"


def _pick(
    delivered: DeliveredValues,
    fields: Sequence[str],
    size: int | None,
    precision: float | None,
) -> tuple[int, tuple[int, ...], str, int]:
    """The derived seed, the drawn rows, the rule and the population size.

    The one draw: :func:`draw` makes a sample of it, :meth:`Sample.restore`
    redraws it to compare.
    """
    # The size rule is read first, so a conflicting size and precision is
    # refused whatever the run delivered.
    _exclusive(size, precision)
    union = _union(delivered, fields)
    if not union:
        raise CertificationError("no row delivered a value to certify")
    size, rule = _size_and_rule(size, precision, len(union))
    seed = int(
        hashlib.sha256(
            f"{delivered.run_id}:{delivered.fingerprint}".encode()
        ).hexdigest()[:16],
        16,
    )
    if size >= len(union):
        rows = tuple(union)
        rule = f"census: all {len(union)} delivered rows"
    else:
        picked = np.random.default_rng(seed).choice(
            len(union), size=size, replace=False
        )
        rows = tuple(union[i] for i in sorted(picked))
    return seed, rows, rule, len(union)


def _pick_carried(
    delivered: DeliveredValues,
    fields: Sequence[str],
    earlier: Sample,
    earlier_delivered: DeliveredValues,
    size: int | None,
    precision: float | None,
) -> tuple[int, tuple[int, ...], str, int, tuple[int, ...]]:
    """:func:`_pick` for a re-run: also the drawn rows the earlier labels cover.

    The seed is derived from the earlier sample's seed and this run, so the
    draw is as fixed as a plain one.
    """
    _exclusive(size, precision)
    if earlier.carried_from is not None:
        raise CertificationError(
            "the earlier sample was itself carried from another run; carrying "
            "from a carried sample is not supported, carry from the review that "
            "labelled it"
        )
    if earlier.run_id == delivered.run_id:
        raise CertificationError(
            "the earlier sample is of the same run; certify this run with its "
            "own sample"
        )
    if tuple(fields) != earlier.fields:
        raise CertificationError(
            f"the earlier sample was drawn for {', '.join(earlier.fields)}, not "
            f"for {', '.join(fields)}; carry between runs of the same fields"
        )
    if earlier_delivered.row_count != delivered.row_count:
        raise CertificationError(
            f"the earlier run has {earlier_delivered.row_count} input rows and "
            f"this run {delivered.row_count}; labels are carried between runs "
            "on the same rows"
        )
    earlier.check(earlier_delivered, fields)
    union = _union(delivered, fields)
    if not union:
        raise CertificationError("no row delivered a value to certify")
    size, rule = _size_and_rule(size, precision, len(union))
    seed = int(
        hashlib.sha256(
            f"{earlier.seed}:carry:{delivered.run_id}:{delivered.fingerprint}".encode()
        ).hexdigest()[:16],
        16,
    )
    rows, carried = _coordinate(
        np.random.default_rng(seed),
        earlier.rows,
        _union(earlier_delivered, fields),
        union,
        size,
    )
    if size >= len(union):
        rule = f"census: all {len(union)} delivered rows"
    return seed, rows, rule, len(union), carried


def _coordinate(
    rng: np.random.Generator,
    earlier_rows: Sequence[int],
    union_earlier: Sequence[int],
    union: Sequence[int],
    n: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """A simple random sample of ``union`` of size ``n``, and the rows that are carried.

    Let S1 be the rows both runs delivered and S2 the rest of ``union``; the
    earlier sample is a simple random sample of ``union_earlier``, so what it
    holds of S1 is a uniform subset of S1 (m1 rows).

    1. Draw a fresh simple random sample of ``union``. Keep its S2 rows. Of
       its S1 rows keep only their number, K1.
    2. K1 <= m1: the S1 part is a uniform K1-subset of the earlier rows in S1;
       all are carried.
       K1 > m1: it is all m1 of them (carried) plus a uniform (K1 - m1)-subset
       of the other S1 rows (new).

    A uniform subset of a uniform subset is uniform, and a uniform subset
    extended by a uniform draw from its complement is uniform; K1 has the
    split a simple random sample has. So the whole is a simple random sample
    of ``union``, taken over the random draw of the earlier sample. That holds
    only if ``union`` (what the re-run delivered) is fixed independently of
    which rows the earlier sample holds; for one seen earlier sample and a run
    that depends on it, it does not. Keeping every earlier row is never
    uniform: it over-represents them.

    Returns:
        The sample's rows and the carried rows, each in input order.
    """
    population = list(union)
    if n >= len(population):
        drawn = population
    else:
        drawn = [population[i] for i in rng.choice(len(population), n, replace=False)]
    shared = set(union_earlier)
    earlier_set = set(earlier_rows)
    overlap = [row for row in population if row in shared]
    labelled = [row for row in overlap if row in earlier_set]
    k1 = sum(1 for row in drawn if row in shared)
    fresh = [row for row in drawn if row not in shared]
    if k1 <= len(labelled):
        carried = _subset(rng, labelled, k1)
        part = carried
    else:
        carried = labelled
        unlabelled = [row for row in overlap if row not in earlier_set]
        part = [*labelled, *_subset(rng, unlabelled, k1 - len(labelled))]
    return tuple(sorted(int(r) for r in [*fresh, *part])), tuple(
        sorted(int(r) for r in carried)
    )


def _subset(rng: np.random.Generator, pool: Sequence[int], k: int) -> list[int]:
    """A uniform ``k``-subset of ``pool``."""
    if k == 0:
        return []
    return [pool[i] for i in rng.choice(len(pool), k, replace=False)]


def size_for_precision(precision: float, population: int) -> int:
    """Smallest sample whose exact 95% range is at most ±``precision`` at 50%."""
    low, high = 1, population
    while low < high:
        n = (low + high) // 2
        lo, hi = hypergeom_bounds([n // 2], n, population)
        if (hi[0] - lo[0]) / population / 2 <= precision:
            high = n
        else:
            low = n + 1
    return low

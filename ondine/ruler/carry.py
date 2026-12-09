"""Labels carried from an earlier review to a re-run of the same inputs.

Run A was certified from a blind review. Run B re-runs the same inputs (with
an escalation, or a stronger model) and has new values. B's review reuses A's
labels for the sampled rows they cover and asks people to label only the
rest. B's sample is still one simple random sample of B's own delivered rows
(:func:`~ondine.ruler.sample.draw_carried`), so the Ruler and its ranges are
unchanged; this module decides whether carrying is allowed, and keeps what
B's review needs to be read without A's folder.

B's sample is a simple random sample of U_B *averaged over A's random draw*,
and only if what B delivered does not depend on which rows A drew. For one
A sample that has been seen (and read: it was labelled), it is not exact: if B
was changed by looking at A's rows, B's sample is biased towards the rows it
was fixed on. So carrying is allowed only under condition 2.

Four conditions, each checked here or named in the certificate:

1. **Same inputs.** A carried label is for the input a person saw. Every row A
   labelled must have the same inputs in B (compared by the sheets' hashes).
2. **B's values were not chosen by reading A's labels.** Ondine cannot see
   that, so it checks two signs. If B's prompt differs from A's, the caller
   must declare ``tuned_on_labels=False``; ``True`` is always refused (the
   labels would be in-sample). And the rows whose value B changed since A must
   not concentrate on A's sample: if no one looked, how many of them A drew is
   hypergeometric, and an upper-tail p below 0.01 is refused whatever was
   declared. Both are recorded in the certificate. The test has power only
   against heavy concentration, and it cannot be run when A's sample is every
   row A delivered or nothing changed.
3. **Winner's curse.** Each new look at A's labels makes the lucky one more
   likely. A ledger in A's folder counts the distinct runs; the certificate
   prints which look this is. It catches mistakes, not forgery.
4. **One label standard.** New rows get A's task text, so a carried label and
   a new one mean the same thing.

This module sits above the review sheet (:mod:`ondine.ruler.sheet`): the sheet
reads and writes through a :class:`CarrySnapshot` and never decides.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ondine.ruler.delivered import CertificationError, DeliveredValues
from ondine.ruler.sample import DEFAULT_SIZE, Sample, draw_carried
from ondine.ruler.sheet import (
    CARRIED_FILE,
    FOR_LABELLERS,
    KEEP_PRIVATE,
    TASK_FILE,
    ReviewSheetError,
    input_hash,
    load_review,
    read_labels,
    sheet_text,
    task_fingerprint,
)
from ondine.ruler.sheet_files import read_task
from ondine.ruler.source import ABSENT, NOT_LABELLED, Carry

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pandas as pd

    from ondine.harness.contract import OutputContract
    from ondine.ruler.sheet import Manifest, ReviewLabels

LEDGER_FILE = "carries.json"
SNAPSHOT_VERSION = "carried-v1"
LEDGER_VERSION = "carries-v1"

#: How the prompt condition was met: the prompt is unchanged, or the caller said so.
CHECKED = "checked"
DECLARED = "declared"

#: Below this upper-tail p-value, B's changes follow A's sample: refused.
LEAK_P = 0.01

#: Rows listed in a message; the rest are counted.
SHOWN = 10


# ---------------------------------------------------------------------------
# The snapshot: what B's review keeps of A's, so it reads without A's folder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CarrySnapshot:
    """A's review as far as B needs it: its run, its sample and the carried answers.

    Attributes:
        from_sheet: A's sheet id.
        from_run: A's run.
        from_fingerprint: A's delivered values.
        from_sample: A's sample, as saved in its manifest.
        from_view: A's saved view, to redraw A's sample.
        from_labellers: How many people labelled A (1 or 2).
        answers: Field -> carried row -> A's first labeller's raw answer.
        second: Field -> carried doubled row -> A's second labeller's answer.
        causes: Field -> carried row -> why it has no answer.
        doubled: Carried rows both of A's labellers were given.
        task_fingerprint: A's task text, hashed.
        task_source: "task" or "prompt": where A's task text came from.
        task_text: A's task text when it was read back from A's folder and
            matched; None otherwise.
        ordinal: Certificates made on A's sample, this one included.
        earlier_runs: The runs that looked at A's labels before this one.
        declaration: :data:`CHECKED` or :data:`DECLARED`.
        prompt_changed: Whether B's prompt differs from A's.
        changed: Rows of A's population whose value B changed.
        inside: Of those, rows in A's sample.
        expected: ``inside`` expected by chance, or None when not testable.
        p_value: P(at least ``inside`` | no looking), or None when not testable.
    """

    from_sheet: str
    from_run: str
    from_fingerprint: str
    from_sample: Mapping[str, Any]
    from_view: Mapping[str, Any]
    from_labellers: int
    answers: Mapping[str, Mapping[int, Any]]
    second: Mapping[str, Mapping[int, Any]]
    causes: Mapping[str, Mapping[int, str]]
    doubled: tuple[int, ...]
    task_fingerprint: str
    task_source: str
    task_text: str | None
    ordinal: int
    earlier_runs: tuple[str, ...]
    declaration: str
    prompt_changed: bool
    changed: int
    inside: int
    expected: float | None
    p_value: float | None

    def _payload(self) -> dict[str, Any]:
        return {
            "version": SNAPSHOT_VERSION,
            "from_sheet": self.from_sheet,
            "from_run": self.from_run,
            "from_fingerprint": self.from_fingerprint,
            "from_sample": dict(self.from_sample),
            "from_view": dict(self.from_view),
            "from_labellers": self.from_labellers,
            "answers": _encode_rows(self.answers),
            "second": _encode_rows(self.second),
            "causes": _encode_rows(self.causes),
            "doubled": list(self.doubled),
            "task": {
                "fingerprint": self.task_fingerprint,
                "source": self.task_source,
                "text": self.task_text,
            },
            "ordinal": self.ordinal,
            "earlier_runs": list(self.earlier_runs),
            "declaration": self.declaration,
            "prompt_changed": self.prompt_changed,
            "changes": {
                "changed": self.changed,
                "inside": self.inside,
                "expected": self.expected,
                "p_value": self.p_value,
            },
        }

    @property
    def digest(self) -> str:
        """A hash of the whole snapshot; the manifest names it."""
        return _digest(self._payload())

    def to_dict(self) -> dict[str, Any]:
        """The snapshot as plain data that ``json.dumps`` writes and :meth:`from_dict` restores."""
        payload = self._payload()
        return {**payload, "digest": _digest(payload)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CarrySnapshot:
        """Restore a snapshot saved by :meth:`to_dict`, checking it was not altered.

        The digest is recomputed from the whole data and must equal the saved
        one. It catches a mistake (an edited or damaged file), not forgery.

        Raises:
            CertificationError: The data is of another version, malformed, or
                was changed after it was saved.
        """
        if data.get("version") != SNAPSHOT_VERSION:
            raise CertificationError(
                f"{CARRIED_FILE} is version {data.get('version')!r}; "
                f"this Ondine reads {SNAPSHOT_VERSION!r}"
            )
        try:
            task = data["task"]
            snapshot = cls(
                from_sheet=_text(data["from_sheet"]),
                from_run=_text(data["from_run"]),
                from_fingerprint=_text(data["from_fingerprint"]),
                from_sample=_mapping(data["from_sample"]),
                from_view=_mapping(data["from_view"]),
                from_labellers=_whole(data["from_labellers"]),
                answers=_decode_rows(data["answers"]),
                second=_decode_rows(data["second"]),
                causes=_decode_rows(data["causes"]),
                doubled=tuple(_whole(row) for row in data["doubled"]),
                task_fingerprint=_text(task["fingerprint"]),
                task_source=_text(task["source"]),
                task_text=None if task["text"] is None else _text(task["text"]),
                ordinal=_whole(data["ordinal"]),
                earlier_runs=tuple(_text(run) for run in data["earlier_runs"]),
                declaration=_text(data["declaration"]),
                prompt_changed=_flag(data["prompt_changed"]),
                changed=_whole(data["changes"]["changed"]),
                inside=_whole(data["changes"]["inside"]),
                expected=_real(data["changes"]["expected"]),
                p_value=_real(data["changes"]["p_value"]),
            )
            intact = snapshot.to_dict() == dict(data)
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise CertificationError(
                f"{CARRIED_FILE} is malformed: {type(error).__name__}: {error}"
            ) from error
        if not intact:
            raise CertificationError(
                f"{CARRIED_FILE} does not match its digest; it was changed or "
                "damaged after it was saved"
            )
        return snapshot

    def manifest_block(self) -> dict[str, str]:
        """What B's manifest says of its carry: whose labels, and the snapshot's digest."""
        return {
            "from_sheet": self.from_sheet,
            "from_run": self.from_run,
            "snapshot": self.digest,
        }

    def restore_earlier(self, names: Sequence[str]) -> tuple[Sample, DeliveredValues]:
        """A's sample and values, redrawn and compared, to redraw B's sample from.

        Raises:
            CertificationError: A's saved view or sample does not redraw.
        """
        view = DeliveredValues.from_dict(self.from_view)
        if (view.run_id, view.fingerprint) != (self.from_run, self.from_fingerprint):
            raise CertificationError(
                f"the saved view in {CARRIED_FILE} is not the run it names"
            )
        return Sample.restore(self.from_sample, view, names), view

    def record(self, carried: int, new: int, new_labellers: int) -> Carry:
        """What a certificate says of this carry.

        Args:
            carried: Sampled rows that keep A's labels.
            new: Sampled rows labelled on B's own sheets.
            new_labellers: How many people labelled those (B's manifest).
        """
        return Carry(
            from_sheet=self.from_sheet,
            from_run=self.from_run,
            carried=carried,
            new=new,
            ordinal=self.ordinal,
            earlier_runs=self.earlier_runs,
            declaration=self.declaration,
            prompt_changed=self.prompt_changed,
            changed=self.changed,
            inside=self.inside,
            expected=self.expected,
            p_value=self.p_value,
            earlier_labellers=self.from_labellers,
            new_labellers=new_labellers,
        )

    def label_standard(self, body: str, *, given: bool) -> str:
        """The task text B's new rows are labelled by: A's.

        Args:
            body: The task text B's export would have written.
            given: Whether the caller wrote the task (``task=``) rather than
                taking the prompt's.

        Raises:
            CertificationError: A's text cannot be read and ``body`` is not
                it, or the caller's task is not A's.
        """
        same = task_fingerprint(body) == self.task_fingerprint
        if given and not same:
            raise CertificationError(
                "the task text differs from the one review "
                f"{self.from_sheet} was labelled by, so a new label would not "
                "mean what a carried one does; leave task out, or pass the "
                "same text"
            )
        if self.task_text is not None:
            return self.task_text
        if not same:
            raise CertificationError(
                f"the task text of review {self.from_sheet} cannot be read from "
                "its folder (task.txt or the Task worksheet is missing or "
                "edited), and this run's prompt would give another; pass "
                "task= with the text that review was labelled by"
            )
        return body


def _digest(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _encode(raw: Any) -> Any:
    """A raw answer as JSON: text, a list of them, or the absent marker."""
    if raw is ABSENT:
        return {"absent": True}
    if isinstance(raw, list):
        return [_encode(part) for part in raw]
    return raw


def _decode(data: Any) -> Any:
    if data == {"absent": True}:
        return ABSENT
    if isinstance(data, list):
        return [_decode(part) for part in data]
    if isinstance(data, str):
        return data
    raise TypeError(f"an answer is text, a list or the absent marker, not {data!r}")


def _encode_rows(rows: Mapping[str, Mapping[int, Any]]) -> dict[str, Any]:
    encoded: dict[str, Any] = {}
    for name, cells in rows.items():
        encoded[name] = {str(row): _encode(cells[row]) for row in sorted(cells)}
    return encoded


def _decode_rows(data: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[int, Any]]:
    if not isinstance(data, dict):
        raise TypeError("answers are an object")
    return {
        str(name): {int(row): _decode(cell) for row, cell in cells.items()}
        for name, cells in data.items()
    }


def _text(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"expected text, not {value!r}")
    return value


def _whole(value: Any) -> int:
    if type(value) is not int:
        raise TypeError(f"expected a whole number, not {value!r}")
    return value


def _flag(value: Any) -> bool:
    if type(value) is not bool:
        raise TypeError(f"expected true or false, not {value!r}")
    return value


def _real(value: Any) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float):
        raise TypeError(f"expected a number or null, not {value!r}")
    return float(value)


def _mapping(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("expected an object")
    return value


def load_snapshot(folder: str | Path, manifest: Manifest) -> CarrySnapshot | None:
    """The snapshot a carried review was exported with, or None for a plain review.

    Raises:
        ReviewSheetError: The review was carried and ``carried.json`` is
            missing, malformed or changed. :func:`~ondine.ruler.sheet.read_labels`
            checks it is the one the manifest names.
    """
    if manifest.carry is None:
        return None
    path = Path(folder) / KEEP_PRIVATE / CARRIED_FILE
    if not path.is_file():
        raise ReviewSheetError.refuse(
            f"this review carries labels from review {manifest.carry['from_sheet']} "
            f"but {KEEP_PRIVATE}/{CARRIED_FILE} is missing; restore it from the "
            "export"
        )
    try:
        return CarrySnapshot.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except CertificationError as error:
        raise ReviewSheetError.refuse(str(error)) from error
    except (OSError, ValueError) as error:
        raise ReviewSheetError.refuse(
            f"{CARRIED_FILE} cannot be read: {error}"
        ) from error


# ---------------------------------------------------------------------------
# The ledger: how many runs have looked at A's labels
# ---------------------------------------------------------------------------


def _ledger(folder: Path) -> list[dict[str, str]]:
    path = folder / KEEP_PRIVATE / LEDGER_FILE
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        runs = data["runs"]
        if data["version"] != LEDGER_VERSION or not all(
            isinstance(run["run_id"], str) and isinstance(run["fingerprint"], str)
            for run in runs
        ):
            raise ValueError(f"not a {LEDGER_VERSION} ledger")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise CertificationError(
            f"{path} cannot be read ({type(error).__name__}: {error}); it counts "
            "the runs that looked at this review's labels. Restore it, or "
            "carry from a fresh review"
        ) from error
    return [
        {"run_id": run["run_id"], "fingerprint": run["fingerprint"]} for run in runs
    ]


def _ordinal(
    folder: Path, run_id: str, fingerprint: str
) -> tuple[int, tuple[str, ...]]:
    """This run's place among the looks at A's labels, and the runs before it.

    A's own certificate is the first look, so the first carry is the second.
    A run already in the ledger keeps its place.
    """
    runs = [(run["run_id"], run["fingerprint"]) for run in _ledger(folder)]
    key = (run_id, fingerprint)
    at = runs.index(key) if key in runs else len(runs)
    return at + 2, tuple(run for run, _ in runs[:at])


def _append(folder: Path, run_id: str, fingerprint: str) -> None:
    """Add a run to the ledger. Not locked: two exports at once may share an ordinal."""
    runs = _ledger(folder)
    if any(run == {"run_id": run_id, "fingerprint": fingerprint} for run in runs):
        return
    runs.append({"run_id": run_id, "fingerprint": fingerprint})
    path = folder / KEEP_PRIVATE / LEDGER_FILE
    scratch = path.with_suffix(".tmp")
    try:
        scratch.write_text(
            json.dumps({"version": LEDGER_VERSION, "runs": runs}, indent=1) + "\n",
            encoding="utf-8",
        )
        os.replace(scratch, path)
    except BaseException:
        scratch.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------


def upper_tail(population: int, changed: int, drawn: int, inside: int) -> float:
    """P(X >= ``inside``) for X the changed rows among ``drawn`` of ``population``.

    The hypergeometric upper tail, exact: how likely a draw of ``drawn`` rows
    holds at least ``inside`` of the ``changed`` rows by chance alone.
    """
    top = min(drawn, changed)
    total = math.comb(population, drawn)
    hits = sum(
        math.comb(changed, x) * math.comb(population - changed, drawn - x)
        for x in range(inside, top + 1)
    )
    return hits / total


def _changes(
    earlier: Sample,
    earlier_delivered: DeliveredValues,
    delivered: DeliveredValues,
    names: Sequence[str],
) -> tuple[int, int, float | None, float | None]:
    """How many rows B changed since A, how many A drew, and how unlikely that is.

    Changed means a delivered value of A's population (any field) that B
    delivers differently, or no longer. If B's values were not chosen by
    reading A's draw, which rows changed is independent of it, so the changed
    rows in A's sample are hypergeometric. Returns (changed, inside, expected,
    p), with no expectation and no p when A's sample is every delivered row or
    nothing changed.
    """
    population = sorted({r for n in names for r in earlier_delivered.population(n)})
    moved = [
        row
        for row in population
        if any(
            earlier_delivered.values[n][row] != delivered.values[n][row] for n in names
        )
    ]
    inside = len(set(moved) & set(earlier.rows))
    if not moved or earlier.census:
        return len(moved), inside, None, None
    drawn = len(earlier.rows)
    expected = drawn * len(moved) / len(population)
    return (
        len(moved),
        inside,
        expected,
        upper_tail(len(population), len(moved), drawn, inside),
    )


def require_untuned(*, prompt_changed: bool, tuned_on_labels: bool | None) -> str:
    """Condition 2: CHECKED or DECLARED, or refuse.

    Ondine cannot tell whether B's settings were chosen by reading A's labels.
    A changed prompt is the sign it can see.

    Raises:
        CertificationError: ``tuned_on_labels`` is True (the labels would be
            in-sample), or the prompt changed and the caller did not declare
            ``tuned_on_labels=False``.
    """
    if tuned_on_labels:
        raise CertificationError(
            "labels the run was tuned on are in-sample: they cannot certify it. "
            "Label fresh rows with a new review instead of carrying"
        )
    if tuned_on_labels is False:
        return DECLARED
    if prompt_changed:
        raise CertificationError(
            "the prompt differs from the one the carried labels were made for. "
            "If you did not change it by reading those labels, pass "
            "tuned_on_labels=False; if you did, label fresh rows instead"
        )
    return CHECKED


def _require_same_inputs(manifest: Manifest, inputs: pd.DataFrame) -> None:
    """Condition 1: every row A labelled has the inputs A's labellers saw."""
    if set(inputs.columns) != set(manifest.inputs):
        raise CertificationError(
            f"the input columns differ: review {manifest.sheet_id} shows "
            f"{', '.join(manifest.inputs)}, this run has "
            f"{', '.join(map(str, inputs.columns))}; labels carry between runs "
            "on the same inputs"
        )
    changed = sorted(
        {
            item.row
            for plan in manifest.sheets.values()
            for item in plan.items
            if any(
                input_hash(sheet_text(inputs[column].iloc[item.row])) != digest
                for column, digest in item.inputs.items()
            )
        }
    )
    if changed:
        listing = ", ".join(f"row {row}" for row in changed[:SHOWN])
        more = f" and {len(changed) - SHOWN} more" if len(changed) > SHOWN else ""
        raise CertificationError(
            f"the inputs of {listing}{more} differ from what review "
            f"{manifest.sheet_id}'s labellers saw; a label is for one input, so "
            "carry only between runs on the same inputs"
        )


def _require_finished(labels: ReviewLabels, manifest: Manifest) -> None:
    """A row nobody labelled would stay unlabelled in B: finish A's review first."""
    missing = {
        row
        for cells in labels.reference.causes.values()
        for row, cause in cells.items()
        if cause == NOT_LABELLED
    }
    if missing:
        sheets = [
            manifest.sheets[progress.sheet].file
            for progress in labels.progress
            if any(count.empty for count in progress.counts.values())
        ]
        raise CertificationError(
            f"finish review {manifest.sheet_id} first: {len(missing)} sampled "
            f"rows have no label (sheet {', '.join(sheets)}); a carried gap "
            "would stay a gap in every later certificate"
        )


def _earlier_task(folder: Path, manifest: Manifest) -> str | None:
    """A's task text, read back from its folder, if it still hashes to A's fingerprint."""
    public = folder / FOR_LABELLERS
    text: str | None
    try:
        if manifest.format == "csv":
            text = (public / TASK_FILE).read_text(encoding="utf-8").removesuffix("\n")
        else:
            text = read_task(public / next(iter(manifest.sheets.values())).file)
    except (OSError, StopIteration, ValueError):
        return None
    if text is None or task_fingerprint(text) != manifest.task_fingerprint:
        return None
    return text


# ---------------------------------------------------------------------------
# Preparing a carried export
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Carrying:
    """A carried export, decided and not yet written.

    Attributes:
        sample: B's sample, with the carried rows.
        snapshot: What B's review keeps of A's.
        earlier: A's review folder.
    """

    sample: Sample
    snapshot: CarrySnapshot
    earlier: Path

    def commit(self) -> None:
        """Count this run among those that looked at A's labels.

        Call it after B's review is written: a run that was never exported
        does not count. A run already counted is not counted again.
        """
        _append(self.earlier, self.sample.run_id, self.sample.fingerprint)


def prepare(
    folder: str | Path,
    delivered: DeliveredValues,
    names: Sequence[str],
    contract: OutputContract,
    inputs: pd.DataFrame,
    *,
    prompt_fingerprint: str,
    size: int | None = None,
    precision: float | None = None,
    tuned_on_labels: bool | None = None,
) -> Carrying:
    """Check that B can carry A's labels, then draw B's sample and keep A's answers.

    Nothing is written. Hand ``sample`` and ``snapshot`` to
    :func:`ondine.ruler.sheet.export`, then call :meth:`Carrying.commit`.

    Args:
        folder: A's review folder, labelled.
        delivered: B's delivered values.
        names: The certifiable fields.
        contract: The output contract; A's must have been exported under it.
        inputs: B's input columns, one row per input row, in order.
        prompt_fingerprint: B's prompt, hashed.
        size: Rows to draw (default 200). Exclusive with ``precision``.
        precision: As for :func:`~ondine.ruler.sample.draw`.
        tuned_on_labels: Whether B's settings were chosen by reading A's
            labels. Required as False if the prompt changed; True is refused.

    Raises:
        CertificationError: Any of the four conditions fails, A's sheets have
            problems, or A was itself carried.
    """
    root = Path(folder)
    saved = load_review(root)
    manifest = saved.manifest
    if manifest.carry is not None:
        raise CertificationError(
            f"review {manifest.sheet_id} was itself carried from review "
            f"{manifest.carry['from_sheet']}; carrying from a carried review is "
            "not supported. Carry from the review that was labelled"
        )
    changed = prompt_fingerprint != manifest.prompt_fingerprint
    declaration = require_untuned(
        prompt_changed=changed, tuned_on_labels=tuned_on_labels
    )
    if manifest.row_count != delivered.row_count:
        raise CertificationError(
            f"review {manifest.sheet_id} is of a run with {manifest.row_count} "
            f"input rows and this run has {delivered.row_count}; labels carry "
            "between runs on the same input rows"
        )
    labels = read_labels(saved, contract, names, root)
    _require_finished(labels, manifest)
    _require_same_inputs(manifest, inputs)
    moved, inside, expected, p_value = _changes(
        labels.sample, labels.run, delivered, names
    )
    if p_value is not None and p_value < LEAK_P:
        raise CertificationError(
            f"run B changed {inside} of the {moved} rows it differs on from A's "
            f"run inside A's sample, against {expected:.1f} expected by chance "
            f"(p={p_value:.4f}); its changes concentrate on rows review "
            f"{manifest.sheet_id} saw, so those labels are in-sample for B. "
            "Reading the rows a review marked wrong and fixing them counts as "
            "tuning. Certify B with a fresh review"
        )
    if size is None and precision is None:
        # As many rows as A's review: B's precision is then A's, not worse.
        rows = len(labels.sample.rows)
        size = max(rows, DEFAULT_SIZE) if labels.sample.census else rows
    sample = draw_carried(
        delivered,
        names,
        inputs,
        labels.sample,
        labels.run,
        size=size,
        precision=precision,
    )
    ordinal, earlier_runs = _ordinal(root, sample.run_id, sample.fingerprint)
    snapshot = _snapshot(
        labels,
        manifest,
        sample,
        _earlier_task(root, manifest),
        ordinal,
        earlier_runs,
        declaration,
        changed,
        (moved, inside, expected, p_value),
    )
    return Carrying(sample, snapshot, root)


def _snapshot(
    labels,
    manifest,
    sample,
    task_text,
    ordinal,
    earlier_runs,
    declaration,
    changed,
    moved,
) -> CarrySnapshot:
    """A's answers on the carried rows, with what is needed to read them later."""
    carried = set(sample.carried)
    reference = labels.reference
    people = reference.labellers
    keep = {
        name: {row: raw for row, raw in cells.items() if row in carried}
        for name, cells in reference.answers.items()
    }
    again = {
        name: {row: raw for row, raw in cells.items() if row in carried}
        for name, cells in (people.second if people else {}).items()
    }
    why = {
        name: {row: cause for row, cause in cells.items() if row in carried}
        for name, cells in reference.causes.items()
    }
    return CarrySnapshot(
        from_sheet=manifest.sheet_id,
        from_run=manifest.run_id,
        from_fingerprint=manifest.fingerprint,
        from_sample=dict(manifest.sample),
        from_view=labels.run.to_dict(),
        from_labellers=manifest.labellers,
        answers=keep,
        second=again,
        causes=why,
        doubled=tuple(sorted(carried & set(manifest.doubled))),
        task_fingerprint=manifest.task_fingerprint,
        task_source=manifest.task_source,
        task_text=task_text,
        ordinal=ordinal,
        earlier_runs=earlier_runs,
        declaration=declaration,
        prompt_changed=changed,
        changed=moved[0],
        inside=moved[1],
        expected=moved[2],
        p_value=moved[3],
    )

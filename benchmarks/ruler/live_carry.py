"""Carry labels to a live re-run: certify run B with the labels paid for on run A.

Runs a weak model on the golden faithfulness dev split (run A), then the same
model with an escalation to a strong one (run B). Both runs use the loose
prompt, ``re_ask=0`` and no early stop, as the escalation benchmark does, so
the weak model's failures are escalated.

- A is certified from a blind review (default sample settings).
- B is exported with ``carry=`` A's review: only the sampled rows A's people did
  not label go on B's sheets.
- Both reviews are filled from the dataset's labels, the way a person would:
  only the rows on a sheet are looked up. Both are read back and certified.
- Each certificate's range is compared with the true accuracy over the rows
  that run delivered, computed from every label.

Plumbing proof, not statistics: one live run proves nothing about coverage (see
``carry_coverage.py`` and ``results/carry-coverage.md``).

    uv run python benchmarks/ruler/live_carry.py \\
        --weak openrouter/openai/gpt-oss-20b --strong luna

Needs OPENROUTER_API_KEY (the weak model) and OPENAI_API_KEY (luna). About
$0.07 in all; a hard cap stops each run at $0.50. Review folders go to a
temporary directory, or to ``--workdir`` if you want to keep them.
Writes ``results/live-carry-faithfulness-<weak>-<strong>.md``.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "escalation"))
from live_escalation import _model, _task  # noqa: E402

from ondine import PipelineBuilder  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ondine.ruler import Certificate, ReviewExport, ReviewLabels

FIELD = "answer"
TASK = "faithfulness"
STYLE = "loose"

#: What a labeller types into: the sheet's item id column and the label column.
ITEM_COLUMN = "item"
LABEL_COLUMN = f"label: {FIELD}"


@dataclass
class GoldBook:
    """The dataset's labels, handed out one row at a time and remembered."""

    labels: Sequence[str]
    looked_up: set[int] = field(default_factory=set)

    def label(self, row: int) -> str:
        self.looked_up.add(row)
        return self.labels[row]


@dataclass(frozen=True)
class Truth:
    """What a run delivered, scored against every label of the dataset."""

    delivered: int
    right: int

    @property
    def accuracy(self) -> float:
        return self.right / self.delivered if self.delivered else 0.0


@dataclass(frozen=True)
class Run:
    """One live run: its result, what it cost and how it scored."""

    name: str
    result: Any
    seconds: float
    cost: float
    truth: Truth


@dataclass(frozen=True)
class Review:
    """One review: what was filled, read back and certified."""

    export: ReviewExport
    labels: ReviewLabels
    certificate: Certificate
    filled: frozenset[int]

    @property
    def range(self) -> tuple[float, float]:
        estimate = self.certificate[FIELD].estimate
        return estimate.low, estimate.high

    def covers(self, truth: Truth) -> bool:
        low, high = self.range
        return low <= truth.accuracy <= high


# ---------------------------------------------------------------------------
# The runs
# ---------------------------------------------------------------------------


def build_pipeline(args: argparse.Namespace, escalate: bool):
    """The escalation benchmark's weak run, or its weak + escalation run."""
    frame, inputs, prompt, labels = _task(TASK, STYLE)
    model, params = _model(args.weak)
    builder = (
        PipelineBuilder.create()
        .from_dataframe(frame, input_columns=inputs, output_columns=[FIELD])
        .with_prompt(prompt)
        .with_llm(model=model, **params)
        .with_output_field(FIELD, allowed=labels)
        .with_contract_policy(re_ask=0, early_stop_fraction=None)
        .with_concurrency(4)
        .with_max_budget(args.budget)
    )
    if escalate:
        strong, strong_params = _model(args.strong)
        builder = builder.with_escalation(model=strong, **strong_params)
    return builder.build()


def truth_of(result) -> Truth:
    """Delivered rows, and those whose value equals the dataset's label."""
    out = result.to_pandas()
    delivered = out[FIELD].notna()
    return Truth(
        int(delivered.sum()), int(((out[FIELD] == out["label"]) & delivered).sum())
    )


def execute(name: str, pipeline) -> Run:
    started = time.time()
    result = pipeline.execute()
    seconds = time.time() - started
    return Run(name, result, seconds, float(result.costs.total_cost), truth_of(result))


# ---------------------------------------------------------------------------
# The stand-in labeller
# ---------------------------------------------------------------------------


def _item_rows(folder: Path) -> dict[str, dict[str, int]]:
    """Labeller letter -> item id -> the run's row, from the private manifest."""
    manifest = json.loads(
        (folder / "keep_private" / "manifest.json").read_text(encoding="utf-8")
    )
    return {
        letter: {item["item"]: item["row"] for item in plan["items"]}
        for letter, plan in manifest["sheets"].items()
    }


def _edit_csv(path: Path, label_of: Callable[[str], str]) -> None:
    text = path.read_bytes().decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    item_at, label_at = rows[0].index(ITEM_COLUMN), rows[0].index(LABEL_COLUMN)
    for row in rows[1:]:
        row += [""] * (len(rows[0]) - len(row))
        row[label_at] = label_of(row[item_at])
    buffer = io.StringIO(newline="")
    csv.writer(buffer).writerows(rows)
    path.write_bytes(buffer.getvalue().encode("utf-8-sig"))


def _edit_xlsx(path: Path, label_of: Callable[[str], str]) -> None:
    import openpyxl

    workbook = openpyxl.load_workbook(path)
    sheet = workbook["Labels"]
    header = [cell.value for cell in sheet[1]]
    item_at, label_at = header.index(ITEM_COLUMN) + 1, header.index(LABEL_COLUMN) + 1
    for number in range(2, sheet.max_row + 1):
        item = sheet.cell(number, item_at).value
        if item is not None:
            sheet.cell(number, label_at).value = label_of(item)
    workbook.save(path)


def fill_sheets(export: ReviewExport, folder: Path, gold: GoldBook) -> None:
    """Label every sheet of ``export`` from ``gold``.

    A person reads the input and types the right answer. This finds the row
    each item stands for in the private manifest and looks up that row's label,
    and no other: ``gold.looked_up`` ends as exactly the rows on the sheets.
    """
    rows = _item_rows(folder)
    for letter, path in export.sheets.items():
        edit = _edit_xlsx if path.suffix == ".xlsx" else _edit_csv

        def label_of(item: str, letter: str = letter) -> str:
            return gold.label(rows[letter][item])

        edit(path, label_of)


def label_review(pipeline, export: ReviewExport, folder: Path, run: Run) -> Review:
    """Fill ``export`` from the run's dataset labels, read it back, certify."""
    gold = GoldBook(list(run.result.to_pandas()["label"]))
    fill_sheets(export, folder, gold)
    labels = pipeline.read_review(folder)
    certificate = pipeline.certify(labels.run, gold=labels)
    return Review(export, labels, certificate, frozenset(gold.looked_up))


def certify_both(
    pipeline_a,
    run_a: Run,
    pipeline_b,
    run_b: Run,
    workdir: Path,
    fmt: str,
    size: int | None = None,
) -> tuple[Review, Review]:
    """Certify A, then B with A's labels carried; returns both reviews.

    ``size`` is A's sample size (default: Ondine's); B's follows A's.
    """
    folder_a, folder_b = workdir / "review-a", workdir / "review-b"
    sample_a = None if size is None else pipeline_a.draw_sample(run_a.result, size=size)
    export_a = pipeline_a.export_review(
        run_a.result, folder_a, format=fmt, sample=sample_a
    )
    review_a = label_review(pipeline_a, export_a, folder_a, run_a)
    print(f"A: {len(review_a.filled)} rows labelled, certified")
    export_b = pipeline_b.export_review(
        run_b.result, folder_b, carry=folder_a, format=fmt
    )
    review_b = label_review(pipeline_b, export_b, folder_b, run_b)
    print(
        f"B: {export_b.carried} rows carried, {len(review_b.filled)} labelled new, "
        "certified"
    )
    return review_a, review_b


def checks(review_a: Review, review_b: Review) -> list[tuple[str, bool]]:
    """What must hold of the filling, as (statement, holds)."""
    sample_a = set(review_a.labels.sample.rows)
    sample_b = set(review_b.labels.sample.rows)
    carried = set(review_b.labels.sample.carried)
    return [
        ("A: only A's sampled rows were looked up", review_a.filled == sample_a),
        (
            "B: only rows not carried from A were looked up (B's sheets hold no "
            "carried row)",
            not review_b.filled & carried,
        ),
        (
            "B: carried rows and rows labelled new are exactly B's sample",
            review_b.filled | carried == sample_b,
        ),
        (
            "B: every carried row was labelled in A's review",
            carried <= sample_a,
        ),
        (
            "B: the export counted the carried rows the certificate reports",
            review_b.export.carried
            == len(carried)
            == review_b.certificate.carry.carried,
        ),
    ]


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


def _percent(value: float) -> str:
    return f"{value:.1%}"


def _range(review: Review) -> str:
    low, high = review.range
    return f"{_percent(low)} to {_percent(high)}"


def _concentration(review: Review) -> str:
    """The certificate's test of whether B's changes follow A's sample, in one line."""
    carry = review.certificate.carry
    if carry.changed == 0:
        return "no row changed value since A"
    if carry.p_value is None:
        return (
            f"{carry.changed} rows changed since A, {carry.inside} inside A's "
            "sample; not testable (A's sample is every row A delivered)"
        )
    return (
        f"{carry.changed} rows changed since A, {carry.inside} inside A's sample "
        f"({carry.expected:.1f} expected by chance, p={carry.p_value:.4f}; "
        "refused below 0.01)"
    )


def render_report(
    weak: str,
    strong: str,
    runs: tuple[Run, Run],
    reviews: tuple[Review, Review],
) -> str:
    """The results file: both runs, both reviews, the checks and the certificates."""
    run_a, run_b = runs
    review_a, review_b = reviews
    sample_a, sample_b = review_a.labels.sample, review_b.labels.sample
    carry = review_b.certificate.carry
    lines = [
        f"# Carried labels, live: {TASK} ({STYLE} prompt), {weak} -> {strong}",
        "",
        f"{len(run_a.result.to_pandas())} rows of the golden {TASK} dev split; "
        "`re_ask=0` and early stop off in both runs. Run A is the weak model. "
        "Run B is the weak model with an escalation to the strong one.",
        "A is certified from a blind review. B is exported with `carry=` A's review "
        "and certified from the labels A paid for plus labels for the rows that are "
        "new. Both reviews were filled from the dataset's labels, looking up only "
        "the rows on a sheet.",
        "True accuracy is the share of delivered rows whose value equals the "
        "dataset's label, over every delivered row.",
        "",
        "| run | delivered | right | true accuracy | cost | time |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        lines.append(
            f"| {run.name} | {run.truth.delivered} | {run.truth.right} | "
            f"{_percent(run.truth.accuracy)} | ${run.cost:.4f} | {run.seconds:.0f} s |"
        )
    lines += [
        "",
        f"Total cost of the runs: ${run_a.cost + run_b.cost:.4f}. The reviews cost "
        "nothing: no model was asked.",
        "",
        "| review | sample | labelled on its sheets | carried from A | range | "
        "covers true accuracy |",
        "|---|---|---:|---:|---|---|",
    ]
    for name, review, sample, run in (
        ("A", review_a, sample_a, run_a),
        ("B", review_b, sample_b, run_b),
    ):
        basis = f"{len(sample.rows)} of {sample.population_size} delivered rows" + (
            " (census)" if sample.census else ""
        )
        lines.append(
            f"| {name} | {basis} | {len(review.filled)} | {len(sample.carried)} | "
            f"{_range(review)} | {'yes' if review.covers(run.truth) else 'NO'} "
            f"(true {_percent(run.truth.accuracy)}) |"
        )
    lines += [
        "",
        f"B carried {carry.carried} rows and labelled {carry.new} new; this is "
        f"certificate {carry.ordinal} on A's labels.",
        f"Concentration test: {_concentration(review_b)}.",
        f"Prompt: {'changed' if carry.prompt_changed else 'unchanged'} since A "
        f"({carry.declaration}).",
        "",
        "## Checks",
        "",
    ]
    lines += [
        f"- {'ok' if holds else 'FAILED'}: {text}" for text, holds in checks(*reviews)
    ]
    for title, review in (("A", review_a), ("B (carries A's labels)", review_b)):
        lines += [
            "",
            f"## Certificate {title}",
            "",
            "```",
            review.certificate.render(values=5, wrong=10),
            "```",
        ]
    return "\n".join(lines) + "\n"


def report_path(weak: str, strong: str, size: int | None = None) -> Path:
    tail = "" if size is None else f"-size{size}"
    slug = re.sub(r"[^a-z0-9.-]+", "-", f"{TASK}-{weak}-{strong}{tail}".lower())
    return HERE / "results" / f"live-carry-{slug}.md"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weak", required=True)
    parser.add_argument("--strong", default="luna")
    parser.add_argument("--budget", type=float, default=0.5)
    parser.add_argument("--format", choices=["xlsx", "csv"], default="xlsx")
    parser.add_argument(
        "--workdir",
        type=Path,
        help="a new or empty folder to keep the review folders in; "
        "default: a temporary one, removed at the end",
    )
    parser.add_argument(
        "--size",
        type=int,
        help="A's sample size (default: Ondine's, a census here); B's follows A's",
    )
    args = parser.parse_args(argv)

    pipeline_a = build_pipeline(args, escalate=False)
    run_a = execute("A: weak", pipeline_a)
    print(f"A: {run_a.truth.delivered} delivered, ${run_a.cost:.4f}")
    pipeline_b = build_pipeline(args, escalate=True)
    run_b = execute("B: weak + escalation", pipeline_b)
    print(f"B: {run_b.truth.delivered} delivered, ${run_b.cost:.4f}")

    if args.workdir is not None:
        reviews = certify_both(
            pipeline_a, run_a, pipeline_b, run_b, args.workdir, args.format, args.size
        )
    else:
        with tempfile.TemporaryDirectory(prefix="live-carry-") as scratch:
            reviews = certify_both(
                pipeline_a,
                run_a,
                pipeline_b,
                run_b,
                Path(scratch),
                args.format,
                args.size,
            )
    text = render_report(args.weak, args.strong, (run_a, run_b), reviews)
    dest = report_path(args.weak, args.strong, args.size)
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {dest.relative_to(HERE.parent.parent)}")
    return 0 if all(holds for _, holds in checks(*reviews)) else 1


if __name__ == "__main__":
    sys.exit(main())

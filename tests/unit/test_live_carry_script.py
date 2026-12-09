"""The live carry script's own logic, run offline against a scripted model.

The live run spends money and is read once. These tests run its filling,
checks and report on scripted answers, so a mistake in them shows here and not
after the models were paid. They pin the claim the report makes: the stand-in
labeller looks up only the rows on a sheet, and B's sheets hold no row A's
labels already cover.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from uuid import UUID

import pytest

from ondine import PipelineBuilder
from tests.e2e.conformance_harness import conformance_frame
from tests.e2e.test_contract_delivery_e2e import ScriptedClient

PATH = Path(__file__).resolve().parents[2] / "benchmarks" / "ruler" / "live_carry.py"
spec = importlib.util.spec_from_file_location("live_carry", PATH)
live = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = live
spec.loader.exec_module(live)

LABELS = ["consistent", "inconsistent"]
ROWS = 400
FIRST = 250  # run A delivers rows 0..249; run B delivers all 400


def _gold(row: int) -> str:
    """The dataset's label: the scripted answer, except on every seventh row."""
    answer = LABELS[row % 2]
    return LABELS[(row + 1) % 2] if row % 7 == 0 else answer


def _pipeline(*, fail_from: int | None = None):
    failing = set(range(fail_from, ROWS)) if fail_from is not None else set()
    frame = conformance_frame(ROWS)
    frame["text"] = [f"text {row}" for row in range(ROWS)]
    frame["label"] = [_gold(row) for row in range(ROWS)]
    client = ScriptedClient({r: LABELS[r % 2] for r in range(ROWS)}, fail_rows=failing)
    return (
        PipelineBuilder.create()
        .from_dataframe(
            frame, input_columns=["marker", "text"], output_columns=[live.FIELD]
        )
        .with_prompt("Is {marker} {text} consistent?")
        .with_custom_llm_client(client)
        .with_batch_size(1)
        .with_concurrency(1)
        .with_max_retries(1)
        .with_output_field(live.FIELD, allowed=LABELS)
        .build()
    )


def _run(name: str, pipeline, number: int):
    run = live.execute(name, pipeline)
    # A run's id seeds its sample: fixed, so the test draws the same rows each time.
    run.result.execution_id = UUID(int=number)
    return run


@pytest.fixture(params=["csv", "xlsx"])
def reviews(request, tmp_path):
    pipeline_a, pipeline_b = _pipeline(fail_from=FIRST), _pipeline()
    run_a, run_b = _run("A", pipeline_a, 1), _run("B", pipeline_b, 2)
    both = live.certify_both(
        pipeline_a, run_a, pipeline_b, run_b, tmp_path, request.param
    )
    return run_a, run_b, *both


def test_the_stand_in_labeller_looks_up_only_the_rows_on_a_sheet(reviews):
    _, _, review_a, review_b = reviews

    assert review_a.filled == set(review_a.labels.sample.rows)
    assert review_a.filled  # the first review was labelled, not skipped
    # B's sample is bigger than what B's sheets show: the rest is A's.
    assert len(review_b.filled) < len(review_b.labels.sample.rows)


def test_b_sheets_hold_no_row_a_s_labels_already_cover(reviews):
    _, _, review_a, review_b = reviews
    carried = set(review_b.labels.sample.carried)

    assert carried
    assert carried <= set(review_a.labels.sample.rows)
    assert not review_b.filled & carried
    assert review_b.filled | carried == set(review_b.labels.sample.rows)
    assert all(holds for _, holds in live.checks(review_a, review_b))


def test_the_checks_fail_when_a_carried_row_is_looked_up_again(reviews):
    _, _, review_a, review_b = reviews
    row = next(iter(review_b.labels.sample.carried))
    leaky = live.Review(
        review_b.export,
        review_b.labels,
        review_b.certificate,
        review_b.filled | {row},
    )

    failed = [text for text, holds in live.checks(review_a, leaky) if not holds]

    assert any("not carried" in text for text in failed)


def test_the_report_has_both_runs_both_reviews_and_the_full_certificates(reviews):
    run_a, run_b, review_a, review_b = reviews

    text = live.render_report(
        "weak/model", "strong", (run_a, run_b), (review_a, review_b)
    )

    assert "| A | " in text
    assert "| B | " in text
    assert text.count("covers true accuracy") == 1
    assert "Concentration test: " in text
    assert "FAILED" not in text
    assert "Carried: " in text  # B's rendered certificate
    assert text.count("```") == 4
    assert text.count("Certificate: accuracy against blind human labels") == 2
    # True accuracy is over delivered rows: A delivered 250 of 400.
    assert (run_a.truth.delivered, run_b.truth.delivered) == (FIRST, ROWS)


def test_the_report_goes_to_a_file_named_by_both_models():
    path = live.report_path("openrouter/openai/gpt-oss-20b", "luna")

    assert path.name == "live-carry-faithfulness-openrouter-openai-gpt-oss-20b-luna.md"
    assert path.parent.name == "results"

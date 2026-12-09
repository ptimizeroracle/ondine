"""Re-certifying a re-run with the labels of an earlier review, end to end.

Run A delivered some rows and was labelled blind through "review-a". Run B
re-runs the same inputs and delivers more rows (the escalation case). B's
review reuses A's labels where B's sample overlaps A's, and only the rows that
are new are labelled. Every run uses the conformance provider with scripted
answers, so each delivered value is known and so is the truth the certificate
must cover. The "labeller" edits the sheet files with csv and openpyxl, not
with the code under test.

Design: the carry plan, build step 5.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from uuid import UUID

import pytest

from ondine import PipelineBuilder
from ondine.ruler import CertificationError
from tests.e2e.test_contract_delivery_e2e import ScriptedClient
from tests.e2e.test_review_sheet_e2e import (
    LABELS,
    _fill,
    _frame,
    _records,
    _row_of,
    _truthful,
)

ROWS = 300
FIRST = 200  # run A delivers rows 0..199; run B delivers all 300


def _pipeline(
    *, fail_from: int | None = None, prompt: str = "Classify {marker} {text}"
):
    """A pipeline whose row ``r`` delivers ``LABELS[r % 2]``; rows from ``fail_from`` fail."""
    failing = set(range(fail_from, ROWS)) if fail_from is not None else set()
    client = ScriptedClient({r: LABELS[r % 2] for r in range(ROWS)}, fail_rows=failing)
    return (
        PipelineBuilder.create()
        .from_dataframe(
            _frame(ROWS), input_columns=["marker", "text"], output_columns=["intent"]
        )
        .with_prompt(prompt)
        .with_custom_llm_client(client)
        .with_batch_size(1)
        .with_concurrency(1)
        .with_max_retries(1)
        .with_output_field("intent", allowed=LABELS)
        .build()
    )


def _execute(pipeline, number: int):
    """Run ``pipeline`` and give the run a fixed id.

    A run's id seeds its sample, so a random id would make the sample (and
    whether a 95% range covers the truth) change from one test run to the next.
    """
    result = pipeline.execute()
    result.execution_id = UUID(int=number)
    return result


def _review_a(tmp_path, *, size=60, fmt="csv"):
    """Run A (rows 200+ fail), exported to "review-a" and labelled truthfully."""
    pipeline = _pipeline(fail_from=FIRST)
    result = _execute(pipeline, 1)
    sample = pipeline.draw_sample(result, size=size)
    assert sample.population_size == FIRST  # the failed rows are not delivered
    export = pipeline.export_review(
        result, tmp_path / "review-a", sample=sample, format=fmt
    )
    _fill(export, _truthful)
    return pipeline, result, sample


def _sheet_rows(export) -> set[int]:
    return {
        _row_of(record["input: marker"])
        for path in export.sheets.values()
        for record in _records(path)
    }


@pytest.mark.parametrize("fmt", ["csv", "xlsx"])
def test_an_escalation_certifies_b_labelling_only_the_rows_a_never_saw(tmp_path, fmt):
    _, _, sample_a = _review_a(tmp_path, fmt=fmt)
    pipeline_b = _pipeline()
    result_b = _execute(pipeline_b, 2)

    export = pipeline_b.export_review(
        result_b,
        tmp_path / "review-b",
        carry=tmp_path / "review-a",
        size=100,
        format=fmt,
    )
    new = _sheet_rows(export)

    assert export.rows == 100
    assert 0 < export.carried < 100
    assert len(new) == 100 - export.carried
    assert not new & set(sample_a.rows)  # nobody labels a row A already labelled
    _fill(export, _truthful)

    labels = pipeline_b.read_review(tmp_path / "review-b")
    cert = pipeline_b.certify(labels.run, gold=labels)

    assert labels.sample.carried
    assert set(labels.sample.carried) <= set(sample_a.rows)
    assert set(labels.sample.rows) == new | set(labels.sample.carried)
    # The labellers of the new rows read the very text A's labellers read, in either format.
    snapshot = json.loads(
        (tmp_path / "review-b" / "keep_private" / "carried.json").read_text()
    )
    assert snapshot["task"]["text"] is not None
    assert cert.claim == "certificate"
    assert cert.carry.carried == export.carried
    assert cert.carry.new == len(new)
    assert cert.carry.ordinal == 2
    assert "keep labels from review" in cert.render()
    # B delivers every row; the truth differs from the delivered value on rows % 7 == 0.
    truth = sum(1 for row in range(ROWS) if row % 7 != 0) / ROWS
    estimate = cert["intent"].estimate
    assert estimate.population == ROWS
    assert estimate.compared == 100
    assert estimate.unresolved == 0
    assert estimate.low <= truth <= estimate.high


def test_a_b_with_the_same_population_needs_no_new_label_and_gives_a_certificate(
    tmp_path,
):
    # A delivered every row; B is the same pipeline run again and asks for A's size.
    pipeline = _pipeline()
    result_a = _execute(pipeline, 1)
    sample_a = pipeline.draw_sample(result_a, size=60)
    export_a = pipeline.export_review(
        result_a, tmp_path / "review-a", sample=sample_a, format="csv"
    )
    _fill(export_a, _truthful)
    cert_a = pipeline.certify(
        pipeline.read_review(tmp_path / "review-a").run,
        gold=pipeline.read_review(tmp_path / "review-a"),
    )
    result_b = _execute(pipeline, 2)

    export_b = pipeline.export_review(
        result_b, tmp_path / "review-b", carry=tmp_path / "review-a", size=60
    )
    labels = pipeline.read_review(tmp_path / "review-b")
    cert_b = pipeline.certify(labels.run, gold=labels)

    assert export_b.sheets == {}
    assert export_b.carried == 60
    assert labels.sample.rows == sample_a.rows
    assert cert_b["intent"].estimate == cert_a["intent"].estimate
    assert cert_b.to_dict()["fields"] == cert_a.to_dict()["fields"]
    assert (cert_b.carry.carried, cert_b.carry.new) == (60, 0)


def test_re_exporting_the_same_run_does_not_count_as_another_look(tmp_path):
    _review_a(tmp_path)
    pipeline_b = _pipeline()
    result_b = _execute(pipeline_b, 2)

    pipeline_b.export_review(
        result_b, tmp_path / "one", carry=tmp_path / "review-a", size=100, format="csv"
    )
    pipeline_b.export_review(
        result_b, tmp_path / "two", carry=tmp_path / "review-a", size=100, format="csv"
    )
    third = _execute(_pipeline(), 3)
    pipeline_b.export_review(
        third, tmp_path / "three", carry=tmp_path / "review-a", size=100, format="csv"
    )

    ordinals = {
        name: pipeline_b.read_review(tmp_path / name).reference.carry.ordinal
        for name in ("one", "two", "three")
    }
    assert ordinals == {"one": 2, "two": 2, "three": 3}


def test_a_changed_prompt_needs_a_declaration_and_tuning_on_the_labels_is_refused(
    tmp_path,
):
    _review_a(tmp_path)
    changed = _pipeline(prompt="Label {marker} {text} as refund or billing")
    result = _execute(changed, 2)

    with pytest.raises(CertificationError, match="tuned_on_labels=False"):
        changed.export_review(result, tmp_path / "b1", carry=tmp_path / "review-a")
    with pytest.raises(CertificationError, match="in-sample"):
        changed.export_review(
            result, tmp_path / "b2", carry=tmp_path / "review-a", tuned_on_labels=True
        )
    assert not (tmp_path / "b1").exists()
    assert not (tmp_path / "b2").exists()

    export = changed.export_review(
        result,
        tmp_path / "b3",
        carry=tmp_path / "review-a",
        tuned_on_labels=False,
        size=100,
        format="csv",
    )
    _fill(export, _truthful)
    cert = changed.certify(
        changed.read_review(tmp_path / "b3").run,
        gold=changed.read_review(tmp_path / "b3"),
    )
    assert cert.carry.declaration == "declared"
    assert "Declared:" in cert.render()


def test_carry_arguments_that_do_not_go_together_are_refused(tmp_path):
    pipeline = _pipeline()
    result = _execute(pipeline, 2)
    sample = pipeline.draw_sample(result, size=50)

    with pytest.raises(CertificationError, match="own sample"):
        pipeline.export_review(
            result, tmp_path / "a", carry=tmp_path / "nowhere", sample=sample
        )
    with pytest.raises(CertificationError, match="only with carry"):
        pipeline.export_review(result, tmp_path / "b", size=50)
    with pytest.raises(CertificationError, match="only with carry"):
        pipeline.export_review(result, tmp_path / "c", tuned_on_labels=False)
    assert not any((tmp_path / name).exists() for name in "abc")


def test_a_carry_whose_ledger_cannot_be_written_leaves_no_review_behind(tmp_path):
    _review_a(tmp_path)
    pipeline_b = _pipeline()
    result_b = _execute(pipeline_b, 2)
    private = tmp_path / "review-a" / "keep_private"
    mode = stat.S_IMODE(os.stat(private).st_mode)
    os.chmod(private, stat.S_IRUSR | stat.S_IXUSR)  # readable, not writable
    try:
        if os.access(private, os.W_OK):  # running as a user the mode does not bind
            pytest.skip("this user can write through a read-only folder")
        with pytest.raises(OSError):
            pipeline_b.export_review(
                result_b,
                tmp_path / "review-b",
                carry=tmp_path / "review-a",
                format="csv",
            )
    finally:
        os.chmod(private, mode)

    assert not Path(tmp_path / "review-b").exists()
    assert not (private / "carries.json").exists()

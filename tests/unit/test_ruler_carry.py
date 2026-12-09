"""Labels carried from one review to a re-run: what is checked, kept and written.

Run A was labelled blind through a review folder. Run B re-runs the same
inputs; B's review reuses A's labels for the sampled rows they cover. These
tests build real review folders with ``sheet.export`` (CSV, so no extra is
needed), fill them as a person would, and carry from them, so what is
checked is the files and the checks, not a stand-in.

Design: the carry plan, build steps 2 and 3.
"""

from __future__ import annotations

import copy
import csv
import io
import json
from dataclasses import replace

import pandas as pd
import pytest

from ondine.harness.contract import OutputField, build_contract
from ondine.harness.status import RowStatus
from ondine.ruler import CertificationError, ReviewSheetError
from ondine.ruler.carry import (
    CHECKED,
    DECLARED,
    CarrySnapshot,
    _earlier_task,
    load_snapshot,
    prepare,
    require_untuned,
    upper_tail,
)
from ondine.ruler.delivered import DeliveredValues, _fingerprint
from ondine.ruler.ruler import certify
from ondine.ruler.sample import draw
from ondine.ruler.sheet import (
    FOR_LABELLERS,
    TASK_FILE,
    export,
    load_review,
    read_labels,
)

LABELS = ["refund", "billing"]
FIELDS = ["intent"]
CONTRACT = build_contract(fields=[OutputField("intent", allowed=LABELS)])
TEMPLATE = "Classify {marker} {text}"


def _view(run_id: str, delivered, rows: int) -> DeliveredValues:
    """A run that delivered ``LABELS[row % 2]`` on ``delivered`` and nothing elsewhere."""
    present = set(delivered)
    values = {
        "intent": tuple(LABELS[r % 2] if r in present else None for r in range(rows))
    }
    return DeliveredValues(
        run_id=run_id,
        row_count=rows,
        statuses=(RowStatus.ACCEPTED,) * rows,
        models=(None,) * rows,
        values=values,
        fingerprint=_fingerprint(values),
        checked=True,
        contract_fingerprint=CONTRACT.fingerprint,
    )


def _frame(rows: int, changed: dict[int, str] | None = None) -> pd.DataFrame:
    texts = [f"café {r}" for r in range(rows)]
    for row, text in (changed or {}).items():
        texts[row] = text
    return pd.DataFrame({"marker": [f"m-{r}" for r in range(rows)], "text": texts})


def _truth(row: int) -> str:
    """The true label: the delivered one, except every seventh row."""
    return LABELS[(row + 1) % 2] if row % 7 == 0 else LABELS[row % 2]


def _row_of(marker: str) -> int:
    return int(marker.split("-")[1])


def _fill(sheets, truth=_truth) -> int:
    """Label every row of CSV ``sheets`` by reading the marker; the rows filled."""
    filled = 0
    for path in sheets.values():
        rows = list(csv.reader(io.StringIO(path.read_bytes().decode("utf-8-sig"))))
        header = rows[0]
        marker, label = header.index("input: marker"), header.index("label: intent")
        for row in rows[1:]:
            row[label] = truth(_row_of(row[marker]))
            filled += 1
        buffer = io.StringIO(newline="")
        csv.writer(buffer).writerows(rows)
        path.write_bytes(buffer.getvalue().encode("utf-8-sig"))
    return filled


def _export(
    folder,
    view,
    frame,
    *,
    size,
    sample=None,
    prompt="p1",
    task=None,
    template=TEMPLATE,
    carried=None,
    fmt="csv",
    labellers=2,
):
    sample = sample or draw(view, FIELDS, frame, size=size)
    options = {"carried": carried} if carried is not None else {}
    made = export(
        folder,
        view,
        sample,
        CONTRACT,
        FIELDS,
        labellers=labellers,
        double=0.2,
        fmt=fmt,
        task=task,
        system_prompt=None,
        template=template,
        prompt_fingerprint=prompt,
        declared=False,
        **options,
    )
    return made, sample


def _review_a(tmp_path, *, rows=200, delivered=None, size=60, **options):
    """Review "review-a" of run A, labelled by someone who knows the truth."""
    view = _view("run-a", range(rows) if delivered is None else delivered, rows)
    made, sample = _export(
        tmp_path / "review-a", view, _frame(rows), size=size, **options
    )
    _fill(made.sheets)
    return view, sample, made


def _carry(tmp_path, *, rows=200, delivered=None, frame=None, **options):
    """Carry review A to a run B delivering ``delivered`` (all rows by default)."""
    view_b = _view("run-b", range(rows) if delivered is None else delivered, rows)
    settings = {"prompt_fingerprint": "p1", "size": 80, **options}
    return view_b, prepare(
        tmp_path / "review-a",
        view_b,
        FIELDS,
        CONTRACT,
        _frame(rows) if frame is None else frame,
        **settings,
    )


# ---------------------------------------------------------------------------
# t7: the snapshot cannot be edited
# ---------------------------------------------------------------------------


def test_an_edited_snapshot_is_refused_and_an_untouched_one_round_trips(tmp_path):
    _review_a(tmp_path)
    _, carrying = _carry(tmp_path)
    data = json.loads(json.dumps(carrying.snapshot.to_dict()))

    assert CarrySnapshot.from_dict(data) == carrying.snapshot
    assert data["answers"]["intent"], "some A label is carried"
    for damage in (
        lambda d: d["answers"]["intent"].update(
            {next(iter(d["answers"]["intent"])): "billing-edited"}
        ),
        lambda d: d.update(ordinal=1),
        lambda d: d.update(declaration="declared"),
        lambda d: d["doubled"].append(999),
        lambda d: d.update(note="hand edit"),
    ):
        edited = copy.deepcopy(data)
        damage(edited)

        with pytest.raises(CertificationError, match="digest"):
            CarrySnapshot.from_dict(edited)


def test_a_snapshot_with_a_missing_entry_is_malformed_not_a_crash(tmp_path):
    _review_a(tmp_path)
    _, carrying = _carry(tmp_path)
    data = json.loads(json.dumps(carrying.snapshot.to_dict()))
    del data["from_run"]

    with pytest.raises(CertificationError, match="malformed"):
        CarrySnapshot.from_dict(data)


# ---------------------------------------------------------------------------
# t8: the labelled rows must have the same inputs
# ---------------------------------------------------------------------------


def test_a_changed_input_on_a_row_a_labelled_is_refused_naming_the_row(tmp_path):
    _, sample_a, _ = _review_a(tmp_path)
    row = sample_a.rows[7]
    frame = _frame(200, {row: "café, but edited"})

    with pytest.raises(CertificationError, match=rf"inputs of .*row {row}\b"):
        _carry(tmp_path, frame=frame)


def test_a_changed_input_on_a_row_a_did_not_label_does_not_matter(tmp_path):
    _, sample_a, _ = _review_a(tmp_path)
    other = next(r for r in range(200) if r not in sample_a.rows)

    _, carrying = _carry(tmp_path, frame=_frame(200, {other: "never labelled"}))

    assert carrying.sample.carried


def test_other_rows_or_other_columns_than_a_labelled_are_refused(tmp_path):
    _review_a(tmp_path)

    with pytest.raises(CertificationError, match="input rows"):
        _carry(tmp_path, rows=220)
    with pytest.raises(CertificationError, match="input columns"):
        _carry(tmp_path, frame=_frame(200).rename(columns={"text": "body"}))


# ---------------------------------------------------------------------------
# t9: the run's settings must not have been chosen by reading the labels
# ---------------------------------------------------------------------------


def test_an_unchanged_prompt_is_assumed_and_a_declared_false_is_declared():
    assert require_untuned(prompt_changed=False, tuned_on_labels=None) == CHECKED
    assert require_untuned(prompt_changed=False, tuned_on_labels=False) == DECLARED
    assert require_untuned(prompt_changed=True, tuned_on_labels=False) == DECLARED


def test_a_changed_prompt_is_refused_unless_the_caller_declares_it_was_not_tuned(
    tmp_path,
):
    _review_a(tmp_path)

    with pytest.raises(CertificationError, match="tuned_on_labels=False"):
        _carry(tmp_path, prompt_fingerprint="p2")

    _, carrying = _carry(tmp_path, prompt_fingerprint="p2", tuned_on_labels=False)
    assert carrying.snapshot.declaration == DECLARED
    assert carrying.snapshot.prompt_changed is True


@pytest.mark.parametrize("prompt", ["p1", "p2"])
def test_tuned_on_labels_true_is_always_refused(tmp_path, prompt):
    _review_a(tmp_path)

    with pytest.raises(CertificationError, match="in-sample"):
        _carry(tmp_path, prompt_fingerprint=prompt, tuned_on_labels=True)


def test_the_snapshot_records_assumed_when_the_prompt_is_unchanged(tmp_path):
    _review_a(tmp_path)

    _, carrying = _carry(tmp_path)

    assert carrying.snapshot.declaration == CHECKED
    assert carrying.snapshot.prompt_changed is False


# ---------------------------------------------------------------------------
# t10: the ledger counts the runs that looked at A's labels
# ---------------------------------------------------------------------------


def test_the_ordinal_counts_distinct_runs_and_a_re_export_of_the_same_run_keeps_it(
    tmp_path,
):
    _review_a(tmp_path)

    _, first = _carry(tmp_path)
    assert first.snapshot.ordinal == 2  # A's own certificate is the first
    assert first.snapshot.earlier_runs == ()
    first.commit()
    _, again = _carry(tmp_path)
    again.commit()
    assert again.snapshot.ordinal == 2
    ledger = json.loads(
        (tmp_path / "review-a" / "keep_private" / "carries.json").read_text()
    )
    assert [entry["run_id"] for entry in ledger["runs"]] == ["run-b"]

    other = _view("run-c", range(190), 200)
    second = prepare(
        tmp_path / "review-a",
        other,
        FIELDS,
        CONTRACT,
        _frame(200),
        prompt_fingerprint="p1",
        size=80,
    )
    assert second.snapshot.ordinal == 3
    assert second.snapshot.earlier_runs == ("run-b",)
    second.commit()
    third = prepare(
        tmp_path / "review-a",
        _view("run-d", range(180), 200),
        FIELDS,
        CONTRACT,
        _frame(200),
        prompt_fingerprint="p1",
        size=80,
    )
    assert third.snapshot.ordinal == 4
    assert third.snapshot.earlier_runs == ("run-b", "run-c")


def test_preparing_a_carry_writes_nothing_until_it_is_committed(tmp_path):
    _review_a(tmp_path)
    before = sorted(p.name for p in (tmp_path / "review-a" / "keep_private").iterdir())

    _carry(tmp_path)

    after = sorted(p.name for p in (tmp_path / "review-a" / "keep_private").iterdir())
    assert after == before == ["manifest.json", "run.json"]


def test_a_damaged_ledger_is_refused_not_ignored(tmp_path):
    _review_a(tmp_path)
    (tmp_path / "review-a" / "keep_private" / "carries.json").write_text("{not json")

    with pytest.raises(CertificationError, match="carries.json"):
        _carry(tmp_path)


# ---------------------------------------------------------------------------
# Step 3: B's sheets hold only the new rows, and read back with A's labels
# ---------------------------------------------------------------------------


def _truth_b(row: int) -> str:
    """What people say of a row nobody labelled yet; differs from A's on many rows."""
    return "refund"


def _carried_export(tmp_path, *, rows=200, delivered=None, size=80, **options):
    """Review A, then B's carried export into "review-b"; B's sheets not yet filled."""
    view_a, sample_a, _ = _review_a(tmp_path, rows=rows)
    view_b, carrying = _carry(
        tmp_path, rows=rows, delivered=delivered, size=size, **options
    )
    made, _ = _export(
        tmp_path / "review-b",
        view_b,
        _frame(rows),
        size=size,
        sample=carrying.sample,
        carried=carrying.snapshot,
    )
    carrying.commit()
    return view_a, sample_a, view_b, carrying, made


def _read(folder):
    saved = load_review(folder)
    return read_labels(
        saved,
        CONTRACT,
        FIELDS,
        folder,
        carried=load_snapshot(folder, saved.manifest),
    )


def _marker_rows(made) -> list[int]:
    rows = []
    for path in made.sheets.values():
        records = csv.DictReader(io.StringIO(path.read_bytes().decode("utf-8-sig")))
        rows += [_row_of(record["input: marker"]) for record in records]
    return rows


# t11
def test_b_sheets_hold_only_the_rows_nobody_labelled_and_say_so(tmp_path):
    _, sample_a, _, carrying, made = _carried_export(tmp_path)
    sample_b = carrying.sample

    new = set(sample_b.rows) - set(sample_b.carried)
    on_sheets = _marker_rows(made)

    assert sample_b.carried, "the test needs carried rows"
    assert new, "the test needs new rows"
    assert set(on_sheets) == new
    assert not set(on_sheets) & set(sample_b.carried)
    assert set(sample_b.carried) <= set(sample_a.rows)
    assert made.rows == len(sample_b.rows)
    assert made.carried == len(sample_b.carried)
    text = made.render()
    assert f"{len(sample_b.carried)} of {len(sample_b.rows)}" in text
    assert carrying.snapshot.from_sheet in text
    manifest = json.loads(
        (tmp_path / "review-b" / "keep_private" / "manifest.json").read_text()
    )
    assert manifest["version"] == "review-v2"
    assert manifest["carry"]["from_sheet"] == carrying.snapshot.from_sheet
    assert (tmp_path / "review-b" / "keep_private" / "carried.json").is_file()
    assert set(manifest["sample"]["carried"]) == set(sample_b.carried)


def test_the_carried_review_reads_back_with_a_labels_on_carried_rows_and_new_ones(
    tmp_path,
):
    _, _, _, carrying, made = _carried_export(tmp_path)
    _fill(made.sheets, _truth_b)

    labels = _read(tmp_path / "review-b")

    sample = labels.sample
    assert sample.carried == carrying.sample.carried
    answers = labels.reference.answers["intent"]
    assert set(answers) == set(sample.rows)
    for row in sample.rows:
        expected = _truth(row) if row in sample.carried else _truth_b(row)
        assert answers[row] == expected, row
    assert labels.reference.carry.carried == len(sample.carried)
    assert labels.reference.carry.new == len(sample.rows) - len(sample.carried)
    assert labels.reference.carry.from_sheet == carrying.snapshot.from_sheet
    assert labels.reference.carry.ordinal == 2
    people = labels.reference.labellers
    assert people.count == 2
    assert set(carrying.snapshot.doubled) <= set(people.doubled)
    assert set(people.second["intent"]) >= set(carrying.snapshot.doubled)
    assert "keep labels from review" in labels.render()


# t12
def test_nothing_new_to_label_writes_no_sheets_and_still_reads_back(tmp_path):
    # B delivers exactly what A did, and asks for A's sample size: all rows carried.
    view_a, sample_a, _ = _review_a(tmp_path, size=60)
    view_b = _view("run-b", range(200), 200)
    carrying = prepare(
        tmp_path / "review-a",
        view_b,
        FIELDS,
        CONTRACT,
        _frame(200),
        prompt_fingerprint="p1",
        size=60,
    )
    made, _ = _export(
        tmp_path / "review-b",
        view_b,
        _frame(200),
        size=60,
        sample=carrying.sample,
        carried=carrying.snapshot,
    )

    assert carrying.sample.rows == sample_a.rows
    assert carrying.sample.carried == sample_a.rows
    assert made.sheets == {}
    assert made.task_file is None
    assert not (tmp_path / "review-b" / "for_labellers").exists()
    assert "nothing to label" in made.render().lower()
    labels = _read(tmp_path / "review-b")
    assert labels.progress == ()
    assert labels.reference.answers["intent"] == {
        row: _truth(row) for row in sample_a.rows
    }
    assert labels.reference.carry.new == 0


# t13
def test_a_plain_review_is_still_v1_and_reads_without_a_snapshot(tmp_path):
    view = _view("run-a", range(100), 100)
    made, sample = _export(tmp_path / "plain", view, _frame(100), size=30)
    _fill(made.sheets)

    private = tmp_path / "plain" / "keep_private"
    manifest = json.loads((private / "manifest.json").read_text())
    saved = load_review(tmp_path / "plain")
    labels = read_labels(saved, CONTRACT, FIELDS, tmp_path / "plain")

    assert sorted(p.name for p in private.iterdir()) == ["manifest.json", "run.json"]
    assert manifest["version"] == "review-v1"
    assert "carry" not in manifest
    assert "carried" not in manifest["sample"]
    assert saved.manifest.to_dict() == manifest
    assert load_snapshot(tmp_path / "plain", saved.manifest) is None
    assert labels.reference.carry is None
    assert labels.sample.rows == sample.rows
    assert labels.reference.answers["intent"] == {r: _truth(r) for r in sample.rows}


def test_a_snapshot_and_a_manifest_must_agree_on_whether_labels_were_carried(tmp_path):
    _, _, _, carrying, made = _carried_export(tmp_path)
    _fill(made.sheets, _truth_b)
    plain, _ = _export(
        tmp_path / "plain",
        _view("run-p", range(100), 100),
        _frame(100),
        size=30,
    )
    _fill(plain.sheets)

    carried = tmp_path / "review-b"
    saved = load_review(carried)
    with pytest.raises(ReviewSheetError, match="carried.json"):
        read_labels(saved, CONTRACT, FIELDS, carried)
    with pytest.raises(ReviewSheetError, match="carries no labels"):
        read_labels(
            load_review(tmp_path / "plain"),
            CONTRACT,
            FIELDS,
            tmp_path / "plain",
            carried=carrying.snapshot,
        )


def test_an_edited_carried_json_is_refused_at_read(tmp_path):
    _, _, _, carrying, made = _carried_export(tmp_path)
    _fill(made.sheets, _truth_b)
    path = tmp_path / "review-b" / "keep_private" / "carried.json"
    data = json.loads(path.read_text())
    row = next(iter(data["answers"]["intent"]))
    data["answers"]["intent"][row] = (
        "billing" if data["answers"]["intent"][row] == "refund" else "refund"
    )
    path.write_text(json.dumps(data))

    with pytest.raises(ReviewSheetError, match="digest"):
        _read(tmp_path / "review-b")


def test_a_manifest_that_deals_a_carried_row_to_a_labeller_is_refused(tmp_path):
    _, _, _, carrying, made = _carried_export(tmp_path)
    _fill(made.sheets, _truth_b)
    path = tmp_path / "review-b" / "keep_private" / "manifest.json"
    manifest = json.loads(path.read_text())
    first = manifest["sheets"]["A"]["items"][0]
    first["row"] = carrying.sample.carried[0]
    path.write_text(json.dumps(manifest))

    with pytest.raises(ReviewSheetError, match="not the dealing"):
        _read(tmp_path / "review-b")


# t14
def test_a_review_that_was_itself_carried_cannot_be_carried_from(tmp_path):
    _, _, _, carrying, made = _carried_export(tmp_path)
    _fill(made.sheets, _truth_b)

    with pytest.raises(CertificationError, match="itself carried"):
        prepare(
            tmp_path / "review-b",
            _view("run-c", range(200), 200),
            FIELDS,
            CONTRACT,
            _frame(200),
            prompt_fingerprint="p1",
        )


def test_a_carried_sample_cannot_be_exported_as_if_it_were_plain(tmp_path):
    _review_a(tmp_path)
    view_b, carrying = _carry(tmp_path)

    with pytest.raises(CertificationError, match="carries labels"):
        _export(
            tmp_path / "review-b",
            view_b,
            _frame(200),
            size=80,
            sample=carrying.sample,
        )
    assert not (tmp_path / "review-b").exists()


# Condition 4: one label standard
def test_new_rows_get_a_task_text_not_the_changed_prompts(tmp_path):
    _review_a(tmp_path)
    view_b, carrying = _carry(tmp_path, prompt_fingerprint="p2", tuned_on_labels=False)
    other = "Classify {marker} {text} as refund or billing, carefully"

    made, _ = _export(
        tmp_path / "review-b",
        view_b,
        _frame(200),
        size=80,
        sample=carrying.sample,
        carried=carrying.snapshot,
        template=other,
    )

    task = (tmp_path / "review-a" / "for_labellers" / "task.txt").read_text()
    assert (made.task_file.read_text()) == task
    assert "carefully" not in made.task_file.read_text()


def test_a_task_that_is_not_the_one_a_was_labelled_by_is_refused(tmp_path):
    _review_a(tmp_path)
    view_b, carrying = _carry(tmp_path)

    with pytest.raises(CertificationError, match="task text"):
        _export(
            tmp_path / "review-b",
            view_b,
            _frame(200),
            size=80,
            sample=carrying.sample,
            carried=carrying.snapshot,
            task="a different labelling guide",
        )
    assert not (tmp_path / "review-b").exists()


def test_without_a_readable_task_text_the_prompt_must_reproduce_it(tmp_path):
    _review_a(tmp_path)
    (tmp_path / "review-a" / "for_labellers" / "task.txt").unlink()

    # The prompt is unchanged, so it reproduces A's fingerprint: fine.
    view_b, carrying = _carry(tmp_path)
    assert carrying.snapshot.task_text is None
    _export(
        tmp_path / "review-b",
        view_b,
        _frame(200),
        size=80,
        sample=carrying.sample,
        carried=carrying.snapshot,
    )

    # A changed prompt does not, and nothing can say what A's labellers read.
    view_c, changed = _carry(tmp_path, prompt_fingerprint="p2", tuned_on_labels=False)
    with pytest.raises(CertificationError, match="cannot be read"):
        _export(
            tmp_path / "review-c",
            view_c,
            _frame(200),
            size=80,
            sample=changed.sample,
            carried=changed.snapshot,
            template="another prompt",
        )


# ---------------------------------------------------------------------------
# Step 4: the certificate says what was carried, and carrying changes no number
# ---------------------------------------------------------------------------


def _certify(labels):
    return certify(
        labels.run, CONTRACT, FIELDS, [], labels.reference, sample=labels.sample
    )


def _same_population(tmp_path):
    """Review A, and B with A's exact population asking for A's sample size."""
    _, sample_a, _ = _review_a(tmp_path, size=60)
    view_b = _view("run-b", range(200), 200)
    carrying = prepare(
        tmp_path / "review-a",
        view_b,
        FIELDS,
        CONTRACT,
        _frame(200),
        prompt_fingerprint="p1",
        size=60,
    )
    _export(
        tmp_path / "review-b",
        view_b,
        _frame(200),
        size=60,
        sample=carrying.sample,
        carried=carrying.snapshot,
    )
    carrying.commit()
    return sample_a, carrying


# t17
def test_b_with_a_exact_population_is_a_s_certificate_with_every_label_carried(
    tmp_path,
):
    sample_a, carrying = _same_population(tmp_path)

    cert_a = _certify(_read(tmp_path / "review-a"))
    cert_b = _certify(_read(tmp_path / "review-b"))

    assert carrying.sample.rows == sample_a.rows
    assert carrying.sample.carried == sample_a.rows
    estimate = cert_a["intent"].estimate
    assert estimate.compared == 60
    assert cert_b["intent"].estimate == estimate
    assert cert_b.to_dict()["fields"] == cert_a.to_dict()["fields"]
    assert (cert_b.carry.carried, cert_b.carry.new) == (60, 0)
    assert cert_a.carry is None


# t15
def test_the_certificate_records_and_renders_what_was_carried(tmp_path):
    _, _, _, carrying, made = _carried_export(tmp_path)
    _fill(made.sheets, _truth_b)
    cert = _certify(_read(tmp_path / "review-b"))
    carried, new = (
        len(carrying.sample.carried),
        len(carrying.sample.rows) - len(carrying.sample.carried),
    )

    text = cert.render()
    data = cert.to_dict()

    assert data["carry"] == {
        "from_sheet": carrying.snapshot.from_sheet,
        "from_run": "run-a",
        "carried": carried,
        "new": new,
        "ordinal": 2,
        "earlier_runs": (),
        "declaration": "checked",
        "prompt_changed": False,
        "changed": 0,
        "inside": 0,
        "expected": None,
        "p_value": None,
        "earlier_labellers": 2,
        "new_labellers": 2,
    }
    assert f"Changes since review {carrying.snapshot.from_sheet}: none" in text
    assert (
        f"Carried: {carried} of 80 sampled rows keep labels from review "
        f"{carrying.snapshot.from_sheet} (run run-a…), {new} labelled new; "
        "certificate 2 carrying these labels" in text
    )
    assert (
        f"Checked: prompt unchanged since review {carrying.snapshot.from_sheet}" in text
    )
    assert "Range not adjusted for 2 certificates carrying these labels" in text
    assert "if you keep the best of several runs, its range is optimistic" in text
    # The claim stays the plain one: B's sample is an ordinary sample of B.
    assert (
        cert.claim_text
        == "accuracy against blind human labels, on a sample Ondine drew"
    )
    assert (
        f"sample of 80 of {cert.fields[0].estimate.population} delivered rows" in text
    )


def test_a_declared_carry_renders_what_the_caller_declared(tmp_path):
    _carried_export(tmp_path, prompt_fingerprint="p2", tuned_on_labels=False)
    labels = _read(tmp_path / "review-b")
    text = _certify(labels).render()

    assert (
        "Declared: you stated the run settings were not chosen by reading those "
        "labels (prompt changed since review" in text
    )


# t16
def test_a_certificate_without_a_carry_has_no_carry_entry_and_no_carry_line(tmp_path):
    _review_a(tmp_path)

    cert = _certify(_read(tmp_path / "review-a"))

    assert cert.carry is None
    assert "carry" not in cert.to_dict()
    assert "Carried" not in cert.render()
    assert "keep labels" not in _read(tmp_path / "review-a").render()


# ---------------------------------------------------------------------------
# Review findings: tuning on A's rows, wording, partial labels, defaults
# ---------------------------------------------------------------------------


def _values_view(run_id: str, values: list, rows: int = 200) -> DeliveredValues:
    """A run with exactly these ``intent`` values (None: not delivered)."""
    packed = {"intent": tuple(values)}
    return DeliveredValues(
        run_id,
        rows,
        (RowStatus.ACCEPTED,) * rows,
        (None,) * rows,
        packed,
        _fingerprint(packed),
        True,
        CONTRACT.fingerprint,
    )


def _prepare(tmp_path, view_b, **options):
    return prepare(
        tmp_path / "review-a",
        view_b,
        FIELDS,
        CONTRACT,
        _frame(len(view_b.statuses)),
        **{"prompt_fingerprint": "p1", "size": 60, **options},
    )


def test_the_hypergeometric_upper_tail_matches_a_hand_count():
    # 10 rows, 4 changed, 5 in the sample: P(X >= k) = sum C(4,x)C(6,5-x) / C(10,5).
    assert upper_tail(10, 4, 5, 3) == pytest.approx((4 * 15 + 1 * 6) / 252)
    assert upper_tail(10, 4, 5, 4) == pytest.approx(6 / 252)
    assert upper_tail(10, 4, 5, 0) == pytest.approx(1.0)
    assert upper_tail(10, 4, 5, 5) == 0.0  # more inside than can be


def test_fixing_the_rows_a_review_marked_wrong_is_refused_whatever_is_declared(
    tmp_path,
):
    # The reviewer's repro: B is A with the wrong rows of A's sample set to the truth.
    view_a, sample_a, _ = _review_a(tmp_path, size=60)
    values = list(view_a.values["intent"])
    fixed = [r for r in sample_a.rows if _truth(r) != values[r]]
    assert len(fixed) >= 5
    for row in fixed:
        values[row] = _truth(row)
    view_b = _values_view("run-b", values)

    for declared in (None, False):
        with pytest.raises(CertificationError, match=r"in-sample.*fresh review"):
            _prepare(tmp_path, view_b, tuned_on_labels=declared)


def test_changes_on_rows_unrelated_to_a_sample_pass_and_are_recorded(tmp_path):
    view_a, sample_a, _ = _review_a(tmp_path, size=60)
    values = list(view_a.values["intent"])
    changed = [r for r in range(200) if r % 5 == 1]  # a pattern A's draw cannot know
    for row in changed:
        values[row] = LABELS[(row + 1) % 2]
    view_b = _values_view("run-b", values)

    carrying = _prepare(tmp_path, view_b)

    snap = carrying.snapshot
    inside = len(set(changed) & set(sample_a.rows))
    assert (snap.changed, snap.inside) == (len(changed), inside)
    assert snap.expected == pytest.approx(60 * len(changed) / 200)
    assert snap.p_value == pytest.approx(upper_tail(200, len(changed), 60, inside))
    assert snap.p_value >= 0.01


def test_when_a_labelled_every_delivered_row_the_changes_cannot_be_tested(tmp_path):
    # A delivered 50 rows and sampled all of them: every change is "inside".
    _review_a(tmp_path, rows=200, delivered=range(50), size=200)
    values = [LABELS[(r + 1) % 2] if r < 20 else LABELS[r % 2] for r in range(50)]
    view_b = _values_view("run-b", [*values, *[None] * 150])

    carrying = _prepare(tmp_path, view_b, size=200)

    assert carrying.snapshot.changed == 20
    assert carrying.snapshot.p_value is None
    assert carrying.snapshot.expected is None


def test_the_certificate_renders_the_changes_and_the_range_caveat(tmp_path):
    view_a, sample_a, _ = _review_a(tmp_path, size=60)
    values = list(view_a.values["intent"])
    for row in [r for r in range(200) if r % 5 == 1]:
        values[row] = LABELS[(row + 1) % 2]
    view_b = _values_view("run-b", values)
    carrying = _prepare(tmp_path, view_b, size=60)
    made, _ = _export(
        tmp_path / "review-b",
        view_b,
        _frame(200),
        size=60,
        sample=carrying.sample,
        carried=carrying.snapshot,
    )
    _fill(made.sheets, _truth_b)

    text = _certify(_read(tmp_path / "review-b")).render()

    snap = carrying.snapshot
    assert (
        f"Changes since review {snap.from_sheet}: 40 rows, {snap.inside} inside its "
        f"sample ({snap.expected:.1f} expected by chance, p={snap.p_value:.2f})"
    ) in text
    assert "changes not concentrated on its sampled rows" in text


# 4. A partly labelled review cannot be carried
def test_a_review_with_unlabelled_sampled_rows_is_refused_naming_the_sheet(tmp_path):
    view = _view("run-a", range(200), 200)
    made, _ = _export(tmp_path / "review-a", view, _frame(200), size=60)
    _fill({"A": made.sheets["A"]})  # sheet B is left empty

    with pytest.raises(CertificationError, match=r"finish review .*sheet-B\.csv"):
        _carry(tmp_path)


def test_a_cannot_tell_mark_is_a_label_and_does_not_block_a_carry(tmp_path):
    view = _view("run-a", range(200), 200)
    made, _ = _export(tmp_path / "review-a", view, _frame(200), size=60)
    _fill(made.sheets, lambda row: "?" if row % 10 == 0 else _truth(row))

    _, carrying = _carry(tmp_path)

    assert carrying.snapshot.causes["intent"]


# 6. The default size follows A's
def test_the_default_size_is_a_s_sample_size(tmp_path):
    _review_a(tmp_path, size=60)

    carrying = _prepare(tmp_path, _view("run-b", range(200), 200), size=None)

    assert len(carrying.sample.rows) == 60


def test_the_default_size_after_a_census_is_at_least_the_usual_default(tmp_path):
    _review_a(tmp_path, rows=300, delivered=range(75), size=200)  # A: census of 75

    carrying = prepare(
        tmp_path / "review-a",
        _view("run-b", range(300), 300),
        FIELDS,
        CONTRACT,
        _frame(300),
        prompt_fingerprint="p1",
    )

    assert len(carrying.sample.rows) == 200


# 7. Task text with Windows newlines reads back
@pytest.mark.parametrize("fmt", ["csv", "xlsx"])
def test_a_task_with_windows_newlines_reads_back_in_both_formats(tmp_path, fmt):
    view = _view("run-a", range(50), 50)
    _export(
        tmp_path / "r",
        view,
        _frame(50),
        size=10,
        template="Line one\r\nline two {marker}\rend",
        fmt=fmt,
    )

    text = _earlier_task(tmp_path / "r", load_review(tmp_path / "r").manifest)

    assert text is not None
    assert "line two" in text


def test_task_txt_holds_only_bare_newlines_so_windows_reads_it_back(tmp_path):
    # Windows text mode writes each \n as \r\n: a \r\n kept in the task
    # became \r\r\n there, read back as two line ends, and A's task text no
    # longer matched its fingerprint (seen on the windows-latest CI job).
    view = _view("run-a", range(50), 50)
    _export(
        tmp_path / "r",
        view,
        _frame(50),
        size=10,
        template="Line one\r\nline two {marker}\rend",
        fmt="csv",
    )

    raw = (tmp_path / "r" / FOR_LABELLERS / TASK_FILE).read_bytes()

    assert b"\r" not in raw


# 8. Mutants that survived
def test_one_new_labeller_after_two_still_counts_two_for_the_agreement(tmp_path):
    _review_a(tmp_path)
    view_b, carrying = _carry(tmp_path)
    made, _ = _export(
        tmp_path / "review-b",
        view_b,
        _frame(200),
        size=80,
        sample=carrying.sample,
        carried=carrying.snapshot,
        labellers=1,
    )
    _fill(made.sheets, _truth_b)

    labels = _read(tmp_path / "review-b")
    cert = _certify(labels)

    assert labels.labellers == 1
    assert labels.reference.labellers.count == 2
    assert cert.carry.earlier_labellers == 2
    assert cert.carry.new_labellers == 1
    line = next(ln for ln in cert.render().splitlines() if "Labellers:" in ln)
    assert "2 on the" in line
    assert "1 on the" in line
    assert "one sheet each" not in line
    assert cert["intent"].labellers.doubled > 0


def test_a_snapshot_that_does_not_hold_the_carried_rows_is_refused_at_read(tmp_path):
    _review_a(tmp_path)
    view_b, carrying = _carry(tmp_path)
    # A producer bug: a consistent snapshot (its digest is the manifest's) of the wrong rows.
    short = replace(
        carrying.snapshot,
        answers={"intent": {}},
        causes={"intent": {}},
        second={"intent": {}},
        doubled=(),
    )
    made, _ = _export(
        tmp_path / "review-b",
        view_b,
        _frame(200),
        size=80,
        sample=carrying.sample,
        carried=short,
    )
    _fill(made.sheets, _truth_b)

    with pytest.raises(ReviewSheetError, match="exactly the carried rows"):
        _read(tmp_path / "review-b")


# 9. The ledger leaves nothing behind when it cannot be written
def test_a_failed_ledger_write_removes_its_scratch_file(tmp_path):
    _review_a(tmp_path)
    _, carrying = _carry(tmp_path)
    # A directory where the ledger file belongs makes the final replace fail.
    (tmp_path / "review-a" / "keep_private" / "carries.json").mkdir()

    with pytest.raises(OSError):
        carrying.commit()

    left = sorted(p.name for p in (tmp_path / "review-a" / "keep_private").iterdir())
    assert left == ["carries.json", "manifest.json", "run.json"]


# 10. The labellers line says what is true
def test_the_labellers_line_names_who_labelled_the_carried_and_the_new_rows(tmp_path):
    _, _, _, carrying, made = _carried_export(tmp_path)
    _fill(made.sheets, _truth_b)

    text = _certify(_read(tmp_path / "review-b")).render()

    line = next(ln for ln in text.splitlines() if "Labellers:" in ln)
    sample = carrying.sample
    assert f"2 on the {len(sample.carried)} carried rows" in line
    assert f"review {carrying.snapshot.from_sheet}" in line
    assert f"2 on the {len(sample.rows) - len(sample.carried)} new rows" in line
    assert "one sheet each" not in line

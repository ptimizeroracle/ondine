"""
Main Pipeline class - the Facade for the entire system.

This is the primary entry point that users interact with.
"""

import math
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

import pandas as pd
import polars as pl

from ondine.adapters import (
    LocalFileCheckpointStorage,
    create_llm_client,
)
from ondine.adapters.streaming_loader import StreamingDataLoader
from ondine.adapters.streaming_writer import StreamingResultWriter
from ondine.api.repair import RepairStep, repair_plan, run_repairs
from ondine.core.components import PipelineComponents
from ondine.core.exceptions import PipelineExecutionError
from ondine.core.models import (
    SKIPPED_OUTPUT_MARKER,
    CostEstimate,
    ExecutionResult,
    LLMResponse,
    PromptBatch,
    ResponseBatch,
    RowMetadata,
    ValidationResult,
)
from ondine.core.specifications import (
    LLMSpec,
    PipelineSpecifications,
)
from ondine.harness.contract import (
    ContractError,
    OutputContract,
    OutputField,
    build_contract,
)
from ondine.harness.delivery import (
    HARNESS_COLUMNS,
    Delivery,
    RunReport,
    column_order,
    deliver,
    harness_column_conflicts,
    merge_reports,
)
from ondine.harness.early_stop import EarlyStopError
from ondine.harness.ledger import LedgerPolicy, LedgerSnapshot, RowLedger, StopReason
from ondine.harness.status import RowStatus

# The strings the three loss paths leave in a cell before #262's blanking pass
# rewrites them to None. Matched only within rows already recorded in `errors`,
# so a model legitimately answering "null" or "" is never mistaken for a loss.
_LOST_CELL_MARKERS = {SKIPPED_OUTPUT_MARKER, "null"}
from ondine.orchestration import (
    CostTrackingObserver,
    ExecutionContext,
    ExecutionObserver,
    ExecutionStrategy,
    LoggingObserver,
    ProgressBarObserver,
    RunHandle,
    RunRegistry,
    RunSpec,
    RunStatus,
    StateManager,
    StreamingExecutor,
    SyncExecutor,
    create_progress_tracker,
)
from ondine.orchestration.progress_tracker import NoOpProgressTracker
from ondine.ruler.carry import load_snapshot
from ondine.ruler.carry import prepare as prepare_carry
from ondine.ruler.certificate import AUDIT, Certificate
from ondine.ruler.delivered import CertificationError, DeliveredValues
from ondine.ruler.reference import (
    AuditEstimate,
    ReferenceAnswers,
    ask_model,
    check_previous,
    reusable,
    row_estimate,
)
from ondine.ruler.ruler import certifiable, resolve_gold
from ondine.ruler.ruler import certify as certify_values
from ondine.ruler.sample import Sample
from ondine.ruler.sample import draw as draw_ruler_sample
from ondine.ruler.sheet import (
    ReviewExport,
    ReviewLabels,
    load_review,
    read_labels,
)
from ondine.ruler.sheet import export as export_review_files
from ondine.ruler.source import Reference

if TYPE_CHECKING:
    from ondine.orchestration.backends.provider_batch import ProviderBatchBackend
from ondine.harness.ledger import RowOutcome
from ondine.stages import (
    BatchAggregatorStage,
    BatchDisaggregatorStage,
    DataLoaderStage,
    LLMInvocationStage,
    PromptFormatterStage,
    ResponseParserStage,
    ResultWriterStage,
)
from ondine.stages.llm_invocation_stage import report_response
from ondine.stages.parser_factory import validate_response_format
from ondine.utils import RateLimiter, RetryHandler, get_logger
from ondine.utils.budget_controller import BudgetExceededError
from ondine.utils.optional_dependencies import raise_parquet_extra_error

logger = get_logger(__name__)


#: The stage name the ledger gives context verification (grounding,
#: contradiction, confidence), which runs inside the pipeline, not as a stage.
_VERIFICATION_STAGE = "ContextVerification"

#: Why provider-batch mode refuses a declared output contract (see
#: Pipeline.submit).
PROVIDER_BATCH_CONTRACT_MESSAGE = (
    "Output contracts are not supported in provider-batch mode yet (#338): "
    "submit() hands the provider's raw answers back with no parsing, so there "
    "is nothing to check them against. Run the pipeline with execute(), or "
    "remove the with_output_field / with_output_relation / "
    "with_contract_policy / as_contract=True declarations."
)


def _report_unlisted_stage_failure(
    ledger: RowLedger, rows: list[int], *, stage: str, message: str
) -> None:
    """A stage failure of ``rows`` that today's error list never named.

    The ledger must not call those rows delivered. Today's error list and loss
    counters must not change in this migration step, though, and they count
    only losses reported to the ledger directly (``RowLedger.reported_losses``).
    So the failure arrives the way a sub-pipeline's do: in a ledger of its
    own, merged.
    """
    failure = RowLedger(len(rows), ledger.policy)
    failure.record_stage_failure(range(len(rows)), stage=stage, message=message)
    ledger.widen(max(rows) + 1)
    ledger.merge(failure, rows)


#: Where a checkpoint records the run's contract (see _stamp_contract).
_CONTRACT_RECORD = "output_contract"


def _stamp_contract(context: ExecutionContext, contract: OutputContract) -> None:
    """Record a checked contract in ``context``, so its checkpoint carries it.

    The fingerprint proves a resumed run judges under the same rules; the
    parts, one short text per declaration, let a refusal name what changed.
    Nothing is recorded without a contract, so such a run's checkpoint is
    what it always was.
    """
    if contract.checked:
        context.intermediate_data[_CONTRACT_RECORD] = {
            "fingerprint": contract.fingerprint,
            "parts": _contract_parts(contract),
        }


def _contract_parts(contract: OutputContract) -> dict[str, str]:
    """Each declaration of ``contract`` under a name a client recognises."""
    schema = contract.schema
    parts = {
        "output columns": repr(list(contract.output_columns)),
        "response format": repr((contract.parse_mode, contract.regex_patterns)),
        "run policy": repr(contract.policy),
        "schema": ""
        if schema is None
        else f"{schema.__module__}.{schema.__qualname__}",
    }
    for declaration in contract.fields:
        parts[f"field '{declaration.name}'"] = repr(declaration)
    for relation in contract.relations:
        parts[f"relation '{relation.describe()}'"] = "declared"
    return parts


def _contract_changes(before: dict[str, Any], after: dict[str, str]) -> list[str]:
    """What differs between two contracts' parts, as short phrases."""
    changes = []
    for name in dict.fromkeys([*before, *after]):
        if name not in after:
            changes.append(f"{name} removed")
        elif name not in before:
            changes.append(f"{name} added")
        elif before[name] != after[name]:
            changes.append(f"{name} changed")
    # Same declarations, different fingerprint: what the parts do not spell
    # out changed (a schema's own fields or validators).
    return changes or ["the schema's fields or validators changed"]


def _failed_rows(ledger: RowLedger, rows: int) -> list[int]:
    """The rows auto-retry re-runs under a checked contract: status failed.

    A row nothing reported on is pending until the snapshot calls it failed,
    so it counts as failed here too.
    """
    lost = (RowStatus.FAILED, RowStatus.PENDING)
    return [row for row in range(rows) if ledger.outcome(row).status in lost]


#: Statuses whose answer passed the contract, so context verification sees it.
_PASSED = (RowStatus.ACCEPTED, RowStatus.REPAIRED)


def _verified_rows(result_rows: list[dict], ledger: RowLedger) -> range | set[int]:
    """Positions in ``result_rows`` that context verification may read.

    Every row without a contract. Under a checked contract only the rows
    whose answer passed it: the parse stage has reported every verdict to
    ``ledger`` by now, keyed by the row's ``_row_index``.
    """
    if not ledger.policy.checked:
        return range(len(result_rows))
    verified = set()
    for position, row in enumerate(result_rows):
        row_index = row.get("_row_index", position)
        if (
            isinstance(row_index, int)
            and 0 <= row_index < ledger.row_count
            and ledger.outcome(row_index).status in _PASSED
        ):
            verified.add(position)
    return verified


def _empty_output_rows(rows: list[dict], output_columns: list[str]) -> list[int]:
    """The rows whose every output cell is empty.

    Pure Python, no pandas. A cell is empty when it is None or a blank
    string; any other value is a result.
    """
    empty = []
    for index, row in enumerate(rows):
        if all(
            value is None or (isinstance(value, str) and not value.strip())
            for value in (row.get(column) for column in output_columns)
        ):
            empty.append(index)
    return empty


def _unchecked_retry_rows(
    rows: list[dict], output_columns: list[str], ledger: RowLedger | None
) -> list[int]:
    """The rows auto-retry re-runs without a contract: lost or empty.

    A row is lost when its ledger status is failed (a provider error the
    skip policy dropped, a stage failure, an unparseable answer). Its cell
    still holds a loss marker such as ``[SKIPPED]`` here, because the pass
    runs before ``_blank_lost_cells``, so the cell alone does not show the
    loss. A row whose every output cell is empty is re-run too, as before.
    """
    retry = set(_empty_output_rows(rows, output_columns))
    if ledger is not None:
        retry.update(
            row
            for row in range(min(len(rows), ledger.row_count))
            if ledger.outcome(row).status is RowStatus.FAILED
        )
    return sorted(retry)


def _split_prompt_batches(
    batches: list[PromptBatch], first_rows: int
) -> tuple[list[PromptBatch], list[PromptBatch]]:
    """The prompts of input rows ``0 .. first_rows-1``, and the rest.

    Cut row by row, before batch prompts are built, so no prompt mixes a row
    of each group. Order is kept within each group.
    """
    head: list[PromptBatch] = []
    tail: list[PromptBatch] = []
    for batch in batches:
        parts: tuple[list[int], list[int]] = ([], [])
        for position, meta in enumerate(batch.metadata):
            parts[meta.row_index >= first_rows].append(position)
        for group, positions in zip((head, tail), parts, strict=True):
            if positions:
                group.append(
                    PromptBatch(
                        prompts=[batch.prompts[i] for i in positions],
                        metadata=[batch.metadata[i] for i in positions],
                        batch_id=batch.batch_id,
                    )
                )
    return head, tail


def _holds_answer(row: dict, output_columns: list[str]) -> bool:
    """True when some output cell of ``row`` holds a value, not a loss marker."""
    for column in output_columns:
        value = row.get(column)
        if value is None:
            continue
        if isinstance(value, str) and (
            not value.strip() or value in _LOST_CELL_MARKERS
        ):
            continue
        return True
    return False


class _StreamReports:
    """What a streamed run keeps for its whole-run report: one report per chunk.

    Each chunk's report is small (counts, ranked reasons, cost), so the run
    report is built by merging them (``merge_reports``), never from the
    rows' values, which a stream does not keep. The rows the merged chunks
    do not cover (not reached yet, or never after a stop) are failed, as in
    the run's ledger snapshot.
    """

    def __init__(self, contract: OutputContract, policy: LedgerPolicy) -> None:
        self.contract = contract
        self.policy = policy
        self.chunks: list[RunReport] = []
        self.rows = 0  # input rows the merged chunks cover
        self.stop: StopReason | None = None

    def add(self, report: RunReport | None, rows: int) -> None:
        """Record the next chunk's report, in input order."""
        if report is not None:
            self.chunks.append(report)
        self.rows += rows

    def report(self, total_rows: int) -> RunReport:
        """The whole run's report, over ``total_rows`` input rows."""
        parts = list(self.chunks)
        rest = max(total_rows - self.rows, 0)
        if rest or self.stop is not None:
            # The rows no chunk delivered: all failed, so no value is needed.
            tail = RowLedger(rest, self.policy)
            if self.stop is not None:
                tail.record_run_stopped(self.stop)
            parts.append(
                deliver(
                    tail.snapshot(), {}, [{}] * rest, self.contract, input_columns=[]
                ).report
            )
        return merge_reports(parts, self.contract)


def _values_contradict(val_a: str, val_b: str, tolerance: int | float | None) -> bool:
    """Determine whether two value strings are contradictory.

    When *tolerance* is ``None``, any difference is a contradiction
    (exact match semantics, backward-compatible).  When *tolerance*
    is a number, both values are parsed as floats and the difference
    must exceed *tolerance* to count.  Non-numeric values always
    fall back to exact inequality.
    """
    if val_a == val_b:
        return False
    if tolerance is None:
        return True
    try:
        return abs(float(val_a) - float(val_b)) > tolerance
    except (ValueError, TypeError):
        return val_a != val_b


@dataclass(frozen=True)
class _AuditPlan:
    """What an audit asks, of whom, and against what, once checked.

    Attributes:
        contract: The run's checked contract; judges the reference too.
        fields: The fields compared.
        not_certified: (field, reason) for the output fields left out.
        delivered: The run's delivered values.
        outcomes: The run's ledger outcome per row, for pricing.
        sample: The rows asked.
        client: The reference client.
        llm: Its spec when built from a model name; None for a given client.
        model: The reference model's name.
        previous: Answers from an earlier audit to reuse, checked.
    """

    contract: OutputContract
    fields: list[str]
    not_certified: list[tuple[str, str]]
    delivered: DeliveredValues
    outcomes: dict[int, RowOutcome]
    sample: Sample
    client: Any
    llm: LLMSpec | None
    model: str
    previous: ReferenceAnswers | None


class Pipeline:
    """
    Main pipeline class - Facade for dataset processing.

    Provides high-level interface for building and executing LLM-powered data
    transformations. Handles orchestration, state management, cost tracking,
    checkpointing, and error handling.

    This is typically created via PipelineBuilder or QuickPipeline, not directly.

    Example:
        ```python
        from ondine import PipelineBuilder

        # Create via builder (recommended)
        pipeline = (
            PipelineBuilder.create()
            .from_csv("data.csv", input_columns=["text"], output_columns=["result"])
            .with_prompt("Summarize: {text}")
            .with_llm(provider="openai", model="gpt-4o-mini")
            .build()
        )

        # Execute
        result = pipeline.execute()
        print(f"Processed {result.metrics.total_rows} rows")
        print(f"Cost: ${result.costs.total_cost}")
        ```

    Note:
        Use PipelineBuilder for construction, not direct instantiation.
    """

    def __init__(
        self,
        specifications: PipelineSpecifications,
        dataframe: pd.DataFrame | None = None,
        executor: ExecutionStrategy | None = None,
        components: PipelineComponents | None = None,
    ):
        """
        Initialize pipeline with specifications.

        Args:
            specifications: Complete pipeline configuration
            dataframe: Optional pre-loaded DataFrame
            executor: Optional execution strategy (default: SyncExecutor)
            components: Optional live collaborators (LLM client, knowledge
                store, context store, parser, structured-output model). Passed
                explicitly — like *dataframe* and *executor* — rather than
                smuggled through specifications.metadata, so specs stay
                serializable and sub-pipelines share instances rather than
                deep copies.
        """
        self.id = uuid4()
        self.specifications = specifications
        self.dataframe = dataframe
        self.executor = executor or SyncExecutor()
        self._components = components or PipelineComponents()
        self.observers: list[ExecutionObserver] = []
        self.logger = get_logger(f"{__name__}.{self.id}")
        # Set on the throwaway pipelines _auto_retry_failed_rows builds. A
        # retry pass that recovers nothing is a normal outcome the retry loop
        # must survive, so the no-output guard applies to the user's run only.
        self._is_internal_retry = False
        # A sub-pipeline (a streaming chunk, or the auto-retry pass) runs
        # inside another pipeline's run. It owns no durable state of its own —
        # see _attach_response_cache.
        self._is_subpipeline = False
        # Session of the most recent run — the key a resume needs. See the
        # session_id property.
        self._session_id: UUID | None = None
        # Row ledger of the most recent run, live while the run is under way;
        # frozen into _ledger_snapshot on the first read after it ended. See
        # the row_ledger property.
        self._row_ledger: RowLedger | None = None
        self._ledger_finished = True
        self._ledger_snapshot: LedgerSnapshot | None = None
        # Result of the most recent execute() that returned one; its report
        # is the run report (see run_report).
        self._last_result: ExecutionResult | None = None
        # The chunk reports of the most recent streamed run (see run_report).
        self._stream_reports: _StreamReports | None = None

    @property
    def session_id(self) -> UUID | None:
        """Session id of the most recent run, or None before the first one.

        This is the value ``execute(resume_from=...)`` takes. It used to exist
        only inside the log line printed when a run died, which made the
        documented recovery path depend on a human reading stderr — no use to
        a scheduled job that has to resume itself.

        Set as soon as the run has a context, so it is readable after a
        failure, not just after a success.
        """
        return self._session_id

    @property
    def row_ledger(self) -> LedgerSnapshot | None:
        """The row ledger of the most recent run, frozen; None before the first.

        One final status per input row (``ondine.harness.ledger``). For a
        streamed run it covers the whole run, each chunk merged in at its
        input rows; a chunk's own result carries the chunk's snapshot. A run
        that raised (a budget stop, a crash) has one too, showing which rows
        it reached: the rest are failed, "run stopped before this row".

        Read while a stream is still running, it is a snapshot of that moment,
        taken afresh on each read. Once the run has ended it is taken on the
        first read and the same object is returned after that.
        """
        if self._ledger_snapshot is not None or self._row_ledger is None:
            return self._ledger_snapshot
        snapshot = self._row_ledger.snapshot()
        if self._ledger_finished:
            self._ledger_snapshot = snapshot
            self._row_ledger = None
        return snapshot

    @property
    def run_report(self) -> RunReport | None:
        """The run report of the most recent run; None before the first.

        Totals per status (always summing to the input's row count),
        coverage, the top rejection reasons, cost and warnings. For a run
        that returned a result it is ``result.report``. For a streamed run it
        covers the whole run, each chunk's rows merged in; each chunk's own
        result carries the chunk's report. A run that raised (a budget stop,
        a crash) has one too: the rows it never reached are failed.

        A streamed run's report needs no row value, so a stream keeps none
        and its memory stays bounded. Under a checked contract it is the
        chunks' reports merged, in input order
        (``ondine.harness.delivery.merge_reports``), built on each read.
        Without one it comes from the run's ledger. Rows no chunk has
        delivered yet count as failed, as in :attr:`row_ledger`.
        """
        if self._last_result is not None:
            return self._last_result.report
        if self._stream_reports is not None:
            return self._stream_reports.report(self._held_row_count())
        snapshot = self.row_ledger
        if snapshot is None:
            return None
        # A run that raised delivered no frame. Its counts, reasons and cost
        # are the ledger's; each row is given as having no values, so no row
        # reads as delivered empty.
        no_values: Mapping[str, Any] = MappingProxyType({})
        rows = len(snapshot.rows)
        return deliver(
            snapshot,
            dict.fromkeys(range(rows), no_values),
            [no_values] * rows,
            self._resolve_contract(),
            input_columns=[],
        ).report

    def _held_row_count(self) -> int:
        """How many input rows the ledger :attr:`row_ledger` reads covers."""
        if self._row_ledger is not None:
            return self._row_ledger.row_count
        snapshot = self._ledger_snapshot
        return 0 if snapshot is None else len(snapshot.rows)

    def add_observer(self, observer: ExecutionObserver) -> "Pipeline":
        """
        Add execution observer.

        Args:
            observer: Observer to add

        Returns:
            Self for chaining
        """
        self.observers.append(observer)
        return self

    def validate(self) -> ValidationResult:
        """
        Validate pipeline configuration.

        Returns:
            ValidationResult with any errors/warnings
        """
        result = ValidationResult(is_valid=True)

        # Validate dataset spec
        if not self.specifications.dataset.input_columns:
            result.add_error("No input columns specified")

        if not self.specifications.dataset.output_columns:
            result.add_error("No output columns specified")

        # Validate that input columns exist in dataframe (if dataframe is provided)
        if self.dataframe is not None and self.specifications.dataset.input_columns:
            df_cols = set(self.dataframe.columns)
            input_cols = set(self.specifications.dataset.input_columns)
            missing_cols = input_cols - df_cols
            if missing_cols:
                result.add_error(
                    f"Input columns not found in dataframe: {missing_cols}"
                )

        # Validate prompt spec
        if not self.specifications.prompt.template:
            result.add_error("No prompt template specified")
        else:
            # Check that template variables match input columns
            import re

            template_vars = set(
                re.findall(r"\{(\w+)\}", self.specifications.prompt.template)
            )
            input_cols = set(self.specifications.dataset.input_columns)
            missing_vars = template_vars - input_cols
            if missing_vars:
                result.add_error(
                    f"Template variables not in input columns: {missing_vars}"
                )

        # Validate LLM spec
        if not self.specifications.llm.model:
            result.add_error("No LLM model specified")

        return result

    def draw_sample(
        self,
        result: ExecutionResult | DeliveredValues,
        *,
        size: int | None = None,
        precision: float | None = None,
        fields: Sequence[OutputField] | None = None,
    ) -> Sample:
        """Draw the rows to label for certifying ``result``.

        Ondine draws them, from the rows that delivered a value to certify,
        with a seed derived from the run: drawing again on the same result
        returns the same rows. Label ``sample.inputs`` any way you like, then
        pass the labels and the sample to :meth:`certify`.

        Args:
            result: A finished result of :meth:`execute`. A saved
                ``DeliveredValues`` is refused: it holds no input columns.
            size: Rows to draw; 200 by default.
            precision: Instead of ``size``: the half-width the range should not
                exceed at worst, e.g. 0.03 for ±3 points.
            fields: Declarations to read the outputs by, for a run with no
                contract.

        Raises:
            CertificationError: Nothing to certify, or the arguments conflict.
        """
        if isinstance(result, DeliveredValues):
            raise CertificationError(
                "a saved view holds no input columns; draw the sample from the "
                "result of execute()"
            )
        _, names, _ = self._ruler_fields(result, fields)
        delivered = DeliveredValues.read(result, names)
        inputs = result.to_pandas()[list(self.specifications.dataset.input_columns)]
        return draw_ruler_sample(
            delivered, names, inputs, size=size, precision=precision
        )

    def save_view(
        self,
        result: ExecutionResult,
        *,
        fields: Sequence[OutputField] | None = None,
    ) -> DeliveredValues:
        """The Ruler's view of ``result``, to save and certify later.

        The one way to make a view: it holds this pipeline's certifiable
        fields, so a sample drawn on ``result`` binds to the same values as
        the view. ``view.to_dict()`` is plain data for ``json.dumps``;
        ``DeliveredValues.from_dict`` restores it in any process, and
        :meth:`certify` takes it in place of the result.

        Args:
            result: A finished result of :meth:`execute`.
            fields: Declarations to read the outputs by, for a run with no
                contract.

        Raises:
            CertificationError: Nothing to certify, or the result is not one
                a view can be made of (a stream's chunk, no row ledger).
        """
        _, names, _ = self._ruler_fields(result, fields)
        return DeliveredValues.read(result, names)

    def certify(
        self,
        result: ExecutionResult | DeliveredValues,
        gold: Any,
        *,
        sample: Sample | None = None,
        fields: Sequence[OutputField] | None = None,
        tolerance: Mapping[str, float] | None = None,
    ) -> Certificate:
        """Measure how many delivered values are right, against your labels.

        The claim depends on which rows have labels: a sample from
        :meth:`draw_sample` gives accuracy with an exact 95% range; labels for
        every delivered row give the exact accuracy; labels for rows you
        picked give a check (agreement on those rows only). Each label is
        read by the field's contract rules, as the model's answer was. The
        result and its run report are never changed.

        Args:
            result: A finished result of :meth:`execute`, or the view
                :meth:`save_view` made of one, read back in any process
                (``DeliveredValues.from_dict``). A saved view is certified by
                this pipeline's own output contract, which must be the one the
                run was judged by; the sample must be drawn from the result.
            gold: The labels: a column of the data by name, values aligned
                with the input rows, or a mapping row -> label; with several
                fields, a mapping field -> any of those. A cell may hold a list
                of acceptable answers; an empty cell leaves the row unresolved.
                A saved view has no frame, so a column name is refused. Or the
                :class:`ReviewLabels` that :meth:`read_review` returned: people's
                blind labels, which carry the sample they were made for.
            sample: The sample the labels were made for.
            fields: Declarations to read the outputs by, for a run with no
                contract.
            tolerance: Field -> allowed absolute difference, for numbers.

        Raises:
            CertificationError: The labels break the field's rules (every one
                is listed), the sample is from another run, a saved view is of
                another contract, or nothing can be certified.
        """
        contract, names, skipped = self._ruler_fields(result, fields)
        people = isinstance(gold, ReviewLabels)
        if people:
            if sample is not None:
                raise CertificationError(
                    "the labels carry their own sample, the one the sheets were "
                    "made for; pass no sample"
                )
            if gold.fields != tuple(names):
                raise CertificationError(
                    f"the labels are for {', '.join(gold.fields)}, not for "
                    f"{', '.join(names)}, which this pipeline certifies"
                )
            certified = names
        elif isinstance(gold, Mapping) and gold and all(key in names for key in gold):
            certified = [name for name in names if name in gold]
            skipped = [
                *skipped,
                *((n, "no labels given") for n in names if n not in gold),
            ]
        else:
            certified = names
        if isinstance(result, DeliveredValues):
            result.require_fields(names)
            delivered, frame = result, None
        else:
            delivered = DeliveredValues.read(result, names)
            frame = result.to_pandas()
        if people:
            reference, sample = gold.reference, gold.sample
        else:
            labels = resolve_gold(gold, certified, delivered.row_count, frame)
            reference = Reference(kind="labels", answers=labels)
        return certify_values(
            delivered,
            contract,
            certified,
            skipped,
            reference,
            sample=sample,
            tolerance=tolerance,
            read_delivered=not delivered.checked,
        )

    def export_review(
        self,
        result: ExecutionResult,
        folder: str | Path,
        *,
        sample: Sample | None = None,
        labellers: int = 2,
        double: float = 0.2,
        format: str = "xlsx",
        task: str | None = None,
        fields: Sequence[OutputField] | None = None,
        carry: str | Path | None = None,
        size: int | None = None,
        precision: float | None = None,
        tuned_on_labels: bool | None = None,
    ) -> ReviewExport:
        """Write the sheets people label to certify ``result``, blind.

        Each labeller gets one file with the sample's input columns, the task
        and each field's allowed values, in a shuffled order and under opaque
        item ids. They never see the delivered value. ``folder`` also gets
        ``keep_private/``: the manifest that binds the sheets to this run, and
        ``run.json`` with the run's answers. Never send ``keep_private/``;
        ``review.render()`` says who gets which file.

        Days later, in any process built from the same pipeline code:
        :meth:`read_review`, then ``certify(labels.run, gold=labels)``.

        Args:
            result: A finished result of :meth:`execute`.
            folder: A new or empty folder. A folder with anything in it is
                refused, so sheets that came back are never overwritten.
            sample: The rows to label; :meth:`draw_sample`'s default otherwise,
                the rows an audit uses.
            labellers: 1 or 2. With 2, each gets their own sheet.
            double: The share of rows both labellers get, at least 0.2; with
                1, every row is labelled twice. Agreement is measured on them.
            format: "xlsx" (needs the ``excel`` extra) or "csv".
            task: Your labelling guide, instead of the prompt template and
                system prompt.
            fields: Declarations to read the outputs by, for a run with no
                contract. Pass the same ones to :meth:`read_review`.
            carry: A review folder of an earlier run on the same inputs. Its
                labels are reused for the rows of this run's sample they
                cover; the sheets hold only the new rows (none, and no sheet,
                if every row is covered). Refused if a labelled row's inputs,
                the row count, the contract or the fields differ, or if that
                review was itself carried. Counts this run among those that
                looked at that review's labels; the certificate says which
                look it is.
            size: With ``carry`` only (not with ``sample``): rows to draw. By
                default as many as the carried review's sample, so the range
                is as narrow as that review's; if that review was a census of
                fewer than 200 rows, at least 200.
            precision: With ``carry`` only: instead of ``size``, as for
                :meth:`draw_sample`.
            tuned_on_labels: With ``carry`` only: whether this run's settings
                were chosen by reading the carried labels. Ondine cannot see
                that; it sees whether the prompt changed. Pass ``False`` when
                the prompt changed and you did not tune on the labels;
                ``True`` is refused, because labels the run was tuned on
                cannot certify it. A run whose changes since the carried
                review concentrate on that review's sampled rows is refused
                whatever you pass: fixing the rows a review marked wrong counts
                as tuning.

        Raises:
            CertificationError: The arguments cannot make a sheet, the folder
                is not empty, the sample is another run's, nothing can be
                certified, or the earlier review cannot be carried.
            ImportError: ``format="xlsx"`` without openpyxl.
        """
        if isinstance(result, DeliveredValues):
            raise CertificationError(
                "a saved view holds no input columns; export the result of execute()"
            )
        carrying = None
        if carry is None:
            if size is not None or precision is not None or tuned_on_labels is not None:
                raise CertificationError(
                    "size, precision and tuned_on_labels go only with carry; "
                    "for a review of its own, draw the sample with draw_sample"
                )
        elif sample is not None:
            raise CertificationError(
                "a review that carries labels draws its own sample, so that it "
                "stays a random sample of this run; give size or precision, not "
                "a sample"
            )
        contract, names, _ = self._ruler_fields(result, fields)
        delivered = DeliveredValues.read(result, names)
        if carry is not None:
            carrying = prepare_carry(
                carry,
                delivered,
                names,
                contract,
                result.to_pandas()[list(self.specifications.dataset.input_columns)],
                prompt_fingerprint=self._prompt_fingerprint(),
                size=size,
                precision=precision,
                tuned_on_labels=tuned_on_labels,
            )
            sample = carrying.sample
        elif sample is None:
            sample = self.draw_sample(result, fields=fields)
        prompt = self.specifications.prompt
        review = export_review_files(
            folder,
            delivered,
            sample,
            contract,
            names,
            labellers=labellers,
            double=double,
            fmt=format,
            task=task,
            system_prompt=prompt.system_message,
            template=prompt.template,
            prompt_fingerprint=self._prompt_fingerprint(),
            declared=bool(fields),
            carried=carrying.snapshot if carrying else None,
        )
        if carrying is not None:
            # Counted only once the review exists; if counting fails, so does the review.
            try:
                carrying.commit()
            except BaseException:
                review.discard()
                raise
        return review

    def read_review(
        self,
        folder: str | Path,
        *,
        result: ExecutionResult | None = None,
        sheets: Mapping[str, str | Path] | None = None,
        fields: Sequence[OutputField] | None = None,
    ) -> ReviewLabels:
        """Read the sheets people labelled and check every cell.

        Everything wrong is listed at once, in one :class:`ReviewSheetError`:
        each problem names the file, the sheet row, the item and the column,
        and a label that nearly matches an allowed value gets a suggestion. A
        typo is never silently unresolved; only ``?`` and an empty cell are.
        ``labels.render()`` shows each sheet's progress. Certify with
        ``certify(labels.run, gold=labels)``: the labels carry the run's saved
        view, so no result is needed, in this process or another.

        Args:
            folder: The folder :meth:`export_review` wrote.
            result: If given, checked to be the exported run.
            sheets: Labeller letter -> a returned file kept somewhere else,
                such as ``{"A": "mail/ada.xlsx"}``.
            fields: The declarations :meth:`export_review` got, for a run with
                no contract.

        Raises:
            ReviewSheetError: The review is refused (another run, values,
                contract or sample) or the sheets have problems.
            CertificationError: The pipeline's contract is not the run's.
        """
        saved = load_review(folder)
        contract, names, _ = self._ruler_fields(saved.view, fields)
        saved.view.require_fields(names)
        current = DeliveredValues.read(result, names) if result is not None else None
        return read_labels(
            saved,
            contract,
            names,
            folder,
            sheets=sheets,
            current=current,
            carried=load_snapshot(folder, saved.manifest),
        )

    def audit(
        self,
        result: ExecutionResult,
        model: str | None = None,
        *,
        max_cost: float,
        client: Any | None = None,
        sample: Sample | None = None,
        previous: Certificate | None = None,
        tolerance: Mapping[str, float] | None = None,
        **llm_options: Any,
    ) -> Certificate:
        """Measure how often a reference model agrees with the delivered values.

        The sampled rows are asked again, by the reference, through this
        run's own prompt (the same view the run's model had), and its answers
        are judged by the run's contract, with one re-ask. The claim is
        agreement with that model: an audit, never accuracy, since models
        share mistakes. The reference shares nothing with the run (no context
        store, cache, checkpoints or writer), and the result and its run
        report are never changed.

        Args:
            result: A finished result of :meth:`execute`, with a contract.
            model: The reference model, as :meth:`with_llm` takes it, with
                the same keyword options. Ondine never picks it.
            max_cost: The most this audit may spend, in dollars: a hard cap,
                separate from the run's budget. Rows it cannot pay for are
                unresolved; answers paid for are kept.
            client: A client to ask instead of ``model``. Give one of them.
            sample: The rows to ask; :meth:`draw_sample`'s default otherwise.
            previous: An earlier audit of this result by the same model and
                prompt: its answers are reused, and only its unresolved rows
                are asked again.
            tolerance: Field -> allowed absolute difference, for numbers.

        Raises:
            ValueError: Neither or both of ``model`` and ``client``.
            CertificationError: No contract, a cap that pays for nothing,
                the run's own model as reference, or a ``previous`` audit of
                another run, model or prompt.
        """
        if max_cost is None or not max_cost > 0:
            raise CertificationError(
                "max_cost must be more than 0: the audit's hard cap, in dollars"
            )
        plan = self._audit_plan(result, model, client, sample, previous, llm_options)
        reference = ask_model(
            plan.sample,
            plan.fields,
            plan.outcomes,
            client=plan.client,
            model=plan.model,
            prompt_fingerprint=self._prompt_fingerprint(),
            max_cost=Decimal(str(max_cost)),
            ask=lambda frame: self._reference_pass(frame, plan),
            previous=plan.previous,
        )
        certificate = certify_values(
            plan.delivered,
            plan.contract,
            plan.fields,
            plan.not_certified,
            reference.as_reference(),
            sample=plan.sample,
            tolerance=tolerance,
        )
        # The answers ride on the certificate, to be passed back as ``previous``.
        return replace(certificate, reference=reference)

    def estimate_audit(
        self,
        result: ExecutionResult,
        model: str | None = None,
        *,
        client: Any | None = None,
        sample: Sample | None = None,
        previous: Certificate | None = None,
        **llm_options: Any,
    ) -> AuditEstimate:
        """Price an :meth:`audit` and say what it would send, spending nothing.

        Takes the arguments :meth:`audit` takes, but ``max_cost``. The price
        is the most the audit would spend uncapped (two calls per row, with
        a margin); ``render()`` names the provider, the rows, the columns and
        whatever else the rendered prompt carries.
        """
        plan = self._audit_plan(result, model, client, sample, previous, llm_options)
        reused = reusable(plan.previous, plan.sample.rows)
        asked = [row for row in plan.sample.rows if row not in reused]
        spec = plan.llm or getattr(plan.client, "spec", None)
        provider = getattr(spec, "provider", None)
        return AuditEstimate(
            model=plan.model,
            provider=str(getattr(provider, "value", provider or "custom")),
            rows=len(asked),
            reused=len(reused),
            columns=tuple(self.specifications.dataset.input_columns),
            carries=self._prompt_carries(),
            cost=sum(
                (row_estimate(plan.outcomes[row], plan.client) for row in asked),
                Decimal("0"),
            ),
        )

    def _audit_plan(
        self,
        result: ExecutionResult,
        model: str | None,
        client: Any | None,
        sample: Sample | None,
        previous: Certificate | None,
        llm_options: Mapping[str, Any],
    ) -> _AuditPlan:
        """What an audit and its estimate share, every refusal checked."""
        if (model is None) == (client is None):
            raise ValueError("audit() takes a model or a client, not both")
        if result.contract is None or not result.contract.checked:
            raise CertificationError(
                "an audit judges the reference's answers by the run's output "
                "contract; declare one (with_output_field and the like)"
            )
        contract, names, skipped = self._ruler_fields(result, None)
        delivered = DeliveredValues.read(result, names)
        snapshot = result.row_ledger
        assert snapshot is not None  # DeliveredValues.read refuses a result without
        if sample is None:
            sample = self.draw_sample(result)
        llm: LLMSpec | None = None
        if client is None:
            from ondine.api.pipeline_builder import _llm_spec

            assert model is not None
            options = dict(llm_options)
            llm = _llm_spec(
                model,
                options.pop("provider", None),
                api_key=options.pop("api_key", None),
                temperature=options.pop("temperature", 0.0),
                max_tokens=options.pop("max_tokens", None),
                input_cost_per_1k_tokens=options.pop("input_cost_per_1k_tokens", None),
                output_cost_per_1k_tokens=options.pop(
                    "output_cost_per_1k_tokens", None
                ),
                **options,
            )
            client = create_llm_client(llm)
            name = llm.model
        else:
            name = str(getattr(client, "model", "custom"))
        run_models = {self.specifications.llm.model}
        run_models |= {m for row in sample.rows if (m := delivered.models[row])}
        if _bare(name) in {_bare(m) for m in run_models}:
            raise CertificationError(
                f"{name} delivered this run's values; a model cannot audit itself"
            )
        prior = None
        if previous is not None:
            prior = previous.reference
            if previous.claim != AUDIT or prior is None:
                raise CertificationError("previous must be an audit of this result")
            check_previous(
                prior,
                run_id=delivered.run_id,
                fingerprint=delivered.fingerprint,
                model=name,
                prompt_fingerprint=self._prompt_fingerprint(),
            )
        return _AuditPlan(
            contract=contract,
            fields=names,
            not_certified=skipped,
            delivered=delivered,
            outcomes={outcome.row: outcome for outcome in snapshot.rows},
            sample=sample,
            client=client,
            llm=llm,
            model=name,
            previous=prior,
        )

    def _prompt_fingerprint(self) -> str:
        """The run's prompt (template, system prompt, examples), hashed."""
        import hashlib

        return hashlib.sha256(
            self.specifications.prompt.model_dump_json().encode()
        ).hexdigest()

    def _prompt_carries(self) -> tuple[str, ...]:
        """What the rendered prompt sends besides the row's input columns."""
        prompt = self.specifications.prompt
        carries = []
        if prompt.system_message:
            carries.append("a system prompt")
        if prompt.few_shot_examples:
            carries.append("few-shot examples")
        metadata = self.specifications.metadata or {}
        if self._components.knowledge_store is not None and metadata.get(
            "knowledge_config"
        ):
            carries.append("retrieved passages")
        return tuple(carries)

    def _run_contract(
        self, run: ExecutionResult | DeliveredValues
    ) -> OutputContract | None:
        """The checked contract the run was judged by, or None if it had none.

        A saved view carries only the contract's fingerprint; the rules come
        from this pipeline's own contract, and a view of another one is
        refused: its values were judged by rules this pipeline cannot show.
        """
        if isinstance(run, DeliveredValues):
            if not run.checked:
                return None
            own = self._components.output_contract
            if own is None or own.fingerprint != run.contract_fingerprint:
                raise CertificationError(
                    "the saved view was judged by another output contract "
                    f"({str(run.contract_fingerprint)[:8]}…) than this pipeline's "
                    "(build the pipeline with the same declarations and contract policy)"
                )
            return own
        contract = run.contract
        return contract if contract is not None and contract.checked else None

    def _ruler_fields(
        self,
        result: ExecutionResult | DeliveredValues,
        declarations: Sequence[OutputField] | None,
    ) -> tuple[OutputContract, list[str], list[tuple[str, str]]]:
        """The contract values are read by, its certifiable fields, the rest."""
        run_contract = self._run_contract(result)
        if run_contract is not None:
            if declarations:
                raise CertificationError(
                    "the run has an output contract; its rules are used, so pass no fields"
                )
            contract = run_contract
        elif declarations:
            contract = build_contract(fields=list(declarations))
        else:
            raise CertificationError(
                "the run has no output contract; pass fields=[OutputField(...)] "
                "to say how its values are read and compared"
            )
        names, skipped = certifiable(contract)
        if not names:
            reasons = "; ".join(f"{n}: {why}" for n, why in skipped)
            raise CertificationError(f"no field can be certified ({reasons})")
        return contract, names, skipped

    def estimate_cost(self) -> CostEstimate:
        """
        Estimate total processing cost.

        Returns:
            Cost estimate
        """
        # Create stages
        loader = DataLoaderStage(self.dataframe)

        # Load first few rows for estimation
        df = loader.process(self.specifications.dataset, ExecutionContext())
        sample_size = min(10, len(df))
        sample_df = df.head(sample_size)

        # Create formatter and get prompts
        formatter = PromptFormatterStage(
            self.specifications.processing.batch_size,
            use_jinja2=self.specifications.processing.use_jinja2,
        )
        batches = formatter.process(
            (sample_df, self.specifications.prompt),  # type: ignore[arg-type]
            ExecutionContext(),  # type: ignore[arg-type]
        )

        # Create LLM client and estimate
        # Estimation must use the same client the run will use — a custom
        # client can tokenize or price differently.
        llm_client = self._components.llm_client or create_llm_client(
            self.specifications.llm
        )
        llm_stage = LLMInvocationStage(llm_client)

        sample_estimate = llm_stage.estimate_cost(batches)

        # Scale to full dataset
        scale_factor = Decimal(len(df)) / Decimal(sample_size)

        return CostEstimate(
            total_cost=sample_estimate.total_cost * scale_factor,
            total_tokens=int(sample_estimate.total_tokens * float(scale_factor)),
            input_tokens=int(sample_estimate.input_tokens * float(scale_factor)),
            output_tokens=int(sample_estimate.output_tokens * float(scale_factor)),
            rows=len(df),
            confidence="sample-based",
        )

    def execute(
        self,
        resume_from: UUID | None = None,
        *,
        run_id: UUID | None = None,
        registry: "RunRegistry | None" = None,
    ) -> ExecutionResult:
        """
        Execute pipeline end-to-end.

        Runs all stages: data loading, prompt formatting, LLM invocation, response parsing,
        and result writing. Handles checkpointing, cost tracking, and error recovery.

        Args:
            resume_from: Optional session ID to resume from checkpoint (for fault tolerance)
            run_id: Optional run registry ID. When provided alongside ``registry``,
                the run is traced through PENDING -> RUNNING -> SUCCEEDED|FAILED in
                the registry so external observers (CLI, MCP) can follow progress.
                Default ``None`` leaves behaviour unchanged — no registry artifact.
            registry: Optional :class:`~ondine.orchestration.RunRegistry`. Required
                when ``run_id`` is set; ignored otherwise.

        Returns:
            ExecutionResult containing:
                - data: DataFrame with results
                - metrics: Processing statistics (total_rows, success_count, etc.)
                - costs: Cost breakdown (total_cost, input_tokens, output_tokens)
                - duration: Execution time in seconds
                - errors: List of any errors encountered

        Example:
            ```python
            # Execute pipeline
            result = pipeline.execute()

            # Access results
            print(f"Processed: {result.metrics.total_rows} rows")
            print(f"Successful: {result.metrics.success_count} rows")
            print(f"Cost: ${result.costs.total_cost}")
            print(f"Time: {result.duration:.2f}s")

            # Access output data
            result.data.to_csv("output.csv", index=False)

            # Resume from checkpoint (if pipeline was interrupted)
            result = pipeline.execute(resume_from=previous_session_id)
            ```

        Note:
            Progress is automatically saved via checkpoints. If execution fails,
            use resume_from to continue from the last checkpoint.
        """
        # Enable uvloop for high performance (UNIX only)
        try:
            import uvloop

            uvloop.install()
            self.logger.debug("uvloop enabled for high-performance event loop")
        except ImportError:
            pass  # uvloop not installed or not supported (Windows)
        except Exception as e:
            self.logger.debug(f"Could not enable uvloop: {e}")

        # Validate first
        validation = self.validate()
        if not validation.is_valid:
            raise ValueError(f"Pipeline validation failed: {validation.errors}")

        # Create or restore execution context
        checkpoint_dir = Path(self.specifications.processing.checkpoint_dir)
        state_manager = StateManager(
            storage=LocalFileCheckpointStorage(checkpoint_dir),
            checkpoint_interval=self.specifications.processing.checkpoint_interval,
        )

        # The run's contract, chosen once: the judge, the ledger and delivery
        # all read this one (see _resolve_contract).
        contract = self._resolve_contract()

        if resume_from:
            # Resume from checkpoint
            context = state_manager.load_checkpoint(resume_from)
            if not context:
                raise ValueError(f"No checkpoint found for session {resume_from}")
            # Before any model call: resume re-judges the cached answers, so
            # they must be judged under the rules of the first attempt (D2).
            self._check_resume_contract(context, contract, resume_from)
            self.logger.info(
                f"Resuming from checkpoint at row {context.last_processed_row}"
            )
        else:
            # Create new context
            context = ExecutionContext(pipeline_id=self.id)
            _stamp_contract(context, contract)

        self._session_id = context.session_id
        self._hold_ledger(None, finished=True)  # the input is not loaded yet
        self._stream_reports = None  # not a stream: the result has the report
        self._attach_response_cache(context, checkpoint_dir)
        context.intermediate_data["resumed_from_checkpoint"] = bool(resume_from)
        context.components = self._components

        # Add default observers if none specified
        if not self.observers:
            self.observers = [
                ProgressBarObserver(),
                LoggingObserver(),
                CostTrackingObserver(),
            ]

        # Attach observers to context for progress notifications
        context.observers = self.observers

        # Initialize new observability system if observers configured
        observer_configs = self.specifications.metadata.get("observers", [])
        if observer_configs:
            from ondine.observability.dispatcher import ObserverDispatcher
            from ondine.observability.registry import ObserverRegistry

            # Instantiate observers from configuration
            new_observers = []
            for observer_name, observer_config in observer_configs:
                try:
                    observer_class = ObserverRegistry.get(observer_name)
                    observer_instance = observer_class(config=observer_config)
                    new_observers.append(observer_instance)
                    self.logger.info(f"Initialized observer: {observer_name}")
                except Exception as e:
                    self.logger.warning(
                        f"Failed to initialize observer '{observer_name}': {e}"
                    )

            # Create dispatcher and attach to context
            if new_observers:
                context.observer_dispatcher = ObserverDispatcher(new_observers)

                # Emit pipeline start event
                from ondine.observability.events import PipelineStartEvent

                start_event = PipelineStartEvent(
                    pipeline_id=self.id,
                    run_id=context.session_id,
                    timestamp=datetime.now(),
                    trace_id=context.trace_id,
                    span_id=context.span_id,
                    config={},
                    metadata=self.specifications.metadata,
                    total_rows=0,  # Will be updated after data loading
                )
                context.observer_dispatcher.dispatch("pipeline_start", start_event)

        # Notify legacy observers of start
        for observer in self.observers:
            observer.on_pipeline_start(self, context)

        # Trace the run in the registry if the caller opted in. We move
        # PENDING -> RUNNING now so a crash after this line still leaves
        # a durable RUNNING record for the CLI/MCP to report. The
        # terminal transition (SUCCEEDED/FAILED) is recorded below.
        if run_id is not None and registry is not None:
            try:
                registry.transition(run_id, RunStatus.RUNNING)
            except Exception as reg_err:  # noqa: BLE001
                self.logger.warning(
                    f"RunRegistry transition to RUNNING failed for {run_id}: {reg_err}"
                )

        try:
            # Execute stages (preprocessing happens inside if enabled)
            result_df, ledger = self._execute_stages(context, state_manager)

            # Mark completion
            context.end_time = datetime.now()

            # Create execution result
            # Extract token tracking from intermediate_data (populated by LLMInvocationStage)
            token_tracking = context.intermediate_data.get("token_tracking", {})
            input_tokens = token_tracking.get("input_tokens", 0)
            output_tokens = token_tracking.get("output_tokens", 0)

            result = ExecutionResult(
                data=result_df,
                metrics=context.get_stats(),
                costs=CostEstimate(
                    total_cost=context.accumulated_cost,
                    total_tokens=context.accumulated_tokens,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    rows=context.total_rows,
                    confidence="actual",
                ),
                # Rows the error policy dropped. Reported even though the run
                # succeeded: with the SKIP default a partial loss is otherwise
                # invisible to code — right row count, no exception, and the
                # only trace a sentinel string in the output frame.
                #
                # errors and the loss counters in metrics are read from the
                # run's ledger by today's rules (RowLedger.reported_losses),
                # which a merged sub-pipeline (the auto-retry pass) never
                # changes. Under a checked contract, delivery replaces them
                # with the snapshot's (ExecutionResult.adopt_delivery).
                errors=context.row_errors,
                execution_id=context.session_id,
                start_time=context.start_time,
                end_time=context.end_time,
                success=True,
                # Frozen on first read (ExecutionResult.row_ledger), which
                # comes after the auto-retry pass below has merged in.
                row_ledger=ledger,
                contract=contract,
                # A chunk's or a retry pass's ledger merges into its parent's
                # after this; any other result keeps only its snapshot.
                awaiting_merge=self._is_subpipeline,
            )

            # Optional: Auto-retry failed rows
            if self.specifications.processing.auto_retry_failed:
                # Pass container directly (no Pandas conversion)
                result = self._auto_retry_failed_rows(
                    result, context.full_input(), ledger=ledger
                )
            # Re-ask after auto-retry, so a row auto-retry recovered with an
            # answer that fails a check is asked again too. A pass is never
            # re-asked on its own: the run it belongs to runs every round.
            plan = (
                ()
                if self._is_internal_retry
                else repair_plan(contract, self._escalation_step())
            )
            inputs = context.full_input()
            if plan and inputs is not None:
                run_repairs(
                    plan,
                    result=result,
                    inputs=inputs.to_list(),
                    ledger=ledger,
                    contract=contract,
                    output_columns=self.specifications.dataset.output_columns,
                    max_budget=self.specifications.processing.max_budget,
                    run_pass=self._run_pass,
                )
            self._hold_ledger(ledger, finished=True)

            if contract.checked:
                # The client's frame is read from the ledger's snapshot: values
                # kept or blanked by status, plus the five harness columns. An
                # auto-retry pass is not delivered on its own: the run it
                # belongs to delivers its rows, with the pass merged in.
                if not self._is_internal_retry:
                    delivery, data = self._deliver(result, contract, context)
                    result.adopt_delivery(delivery, data)
                    # The pipeline's view of the run is the result's
                    # snapshot, not a second one.
                    self._ledger_snapshot = result.row_ledger
                    self._row_ledger = None
            else:
                # Replace the internal loss markers ([SKIPPED], "null", "")
                # with a single None, so a lost row reads as missing to
                # df.isna() instead of as three inconsistent strings. Runs
                # after auto-retry so a recovered row keeps its real value.
                # See _blank_lost_cells for why this is keyed off errors
                # rather than by matching cell strings.
                self._blank_lost_cells(
                    result, self.specifications.dataset.output_columns
                )

            # A run that produced no usable output is a failure, not a
            # success — raise loudly instead of returning a frame full of
            # [SKIPPED] markers / nulls with a green checkmark. Placed after
            # auto-retry so recovered rows count, and before cleanup so the
            # checkpoints of a failed run survive for debugging.
            self._guard_produced_output(
                result, self.specifications.dataset.output_columns
            )

            # The run survived, but with holes. Say so once, with the reason:
            # per-row errors are logged at debug level to keep a large run
            # readable, which otherwise leaves a partial loss with no visible
            # cause at all.
            if result.errors:
                self.logger.warning(
                    f"{len(result.lost_row_indices)} of {result.metrics.total_rows} "
                    f"row(s) produced no output. {result.error_summary()}. "
                    f"Indices: result.lost_row_indices; details: result.errors."
                )
            if contract.checked and result.rejected_row_indices:
                self.logger.warning(
                    f"{len(result.rejected_row_indices)} of "
                    f"{result.metrics.total_rows} row(s) failed the output "
                    f"contract and were rejected. Indices: "
                    f"result.rejected_row_indices; details: result.quarantine "
                    f"and the reason column."
                )

            if self.specifications.processing.cleanup_on_success:
                state_manager.cleanup_checkpoints(context.session_id)
                if context.response_cache is not None:
                    context.response_cache.clear(context.session_id)

            # Notify legacy observers of completion.
            # When the progress tracker will emit its own summary report,
            # skip LoggingObserver/CostTrackingObserver to avoid redundancy.
            tracker_ref = getattr(context, "_progress_tracker_ref", None)
            tracker_has_summary = tracker_ref is not None and not isinstance(
                tracker_ref, NoOpProgressTracker
            )
            for observer in self.observers:
                if tracker_has_summary and isinstance(
                    observer, (LoggingObserver, CostTrackingObserver)
                ):
                    continue
                observer.on_pipeline_complete(context, result)

            # Emit pipeline end event for new observability system
            if context.observer_dispatcher:
                from ondine.observability.events import PipelineEndEvent

                end_event = PipelineEndEvent(
                    pipeline_id=self.id,
                    run_id=context.session_id,
                    success=True,
                    timestamp=datetime.now(),
                    trace_id=context.trace_id,
                    span_id=context.span_id,
                    total_duration_ms=(
                        (context.end_time - context.start_time).total_seconds() * 1000
                        if context.end_time
                        else 0
                    ),
                    rows_processed=result.metrics.processed_rows,
                    rows_succeeded=result.metrics.processed_rows
                    - result.metrics.failed_rows,
                    rows_failed=result.metrics.failed_rows,
                    rows_skipped=result.metrics.skipped_rows,
                    total_cost=result.costs.total_cost,
                    total_tokens=result.costs.total_tokens,
                    input_tokens=result.costs.input_tokens,
                    output_tokens=result.costs.output_tokens,
                )
                context.observer_dispatcher.dispatch("pipeline_end", end_event)

                # Flush and close observers
                context.observer_dispatcher.flush_all()
                context.observer_dispatcher.close_all()

            # Show final summary via the progress tracker (if it supports it)
            tracker_ref = getattr(context, "_progress_tracker_ref", None)
            if tracker_ref is not None:
                tracker_ref.show_summary(result)

            # The run report of the most recent run (Pipeline.run_report).
            self._last_result = result

            # Record terminal success in the registry. We snapshot the
            # row count and cost so the MCP ``ondine_status`` tool can
            # report final figures without re-reading the result object.
            if run_id is not None and registry is not None:
                try:
                    registry.transition(
                        run_id,
                        RunStatus.SUCCEEDED,
                        metrics={
                            "total_rows": int(context.total_rows),
                            "processed_rows": int(result.metrics.processed_rows),
                            "failed_rows": int(result.metrics.failed_rows),
                            "cost": str(result.costs.total_cost),
                        },
                    )
                except Exception as reg_err:  # noqa: BLE001
                    self.logger.warning(
                        f"RunRegistry transition to SUCCEEDED failed "
                        f"for {run_id}: {reg_err}"
                    )

            return result

        except KeyboardInterrupt:
            self._record_run_stopped(context, StopReason.CRASH)
            self.logger.warning("\n🛑 Pipeline interrupted by user.")
            # Save checkpoint on interrupt
            state_manager.save_checkpoint(context)
            self.logger.warning(
                f"Checkpoint saved. Resume with: pipeline.execute(resume_from=UUID('{context.session_id}'))"
            )
            raise

        except Exception as e:
            self._record_run_stopped(
                context,
                StopReason.EARLY_STOP
                if isinstance(e, EarlyStopError)
                else StopReason.BUDGET_CAP
                if isinstance(e, BudgetExceededError)
                else StopReason.CRASH,
            )
            # Save checkpoint on error
            state_manager.save_checkpoint(context)
            self.logger.error(
                f"Pipeline failed. Checkpoint saved. "
                f"Resume with: pipeline.execute(resume_from=UUID('{context.session_id}'))"
            )

            # Record terminal failure in the registry before re-raising.
            # An operator polling ``ondine status`` must see FAILED, not a
            # stale RUNNING — otherwise dead runs haunt the dashboard.
            if run_id is not None and registry is not None:
                try:
                    registry.transition(
                        run_id,
                        RunStatus.FAILED,
                        metrics={
                            "total_rows": int(context.total_rows),
                            "error": f"{type(e).__name__}: {e}",
                        },
                    )
                except Exception as reg_err:  # noqa: BLE001
                    self.logger.warning(
                        f"RunRegistry transition to FAILED failed "
                        f"for {run_id}: {reg_err}"
                    )

            # Notify legacy observers of error
            for observer in self.observers:
                observer.on_pipeline_error(context, e)

            # Emit error event for new observability system
            if context.observer_dispatcher:
                from ondine.observability.events import ErrorEvent

                error_event = ErrorEvent(
                    pipeline_id=self.id,
                    run_id=context.session_id,
                    timestamp=datetime.now(),
                    trace_id=context.trace_id,
                    span_id=context.span_id,
                    error=e,
                    error_type=type(e).__name__,
                    error_message=str(e),
                    stack_trace="",  # Could add full traceback if needed
                )
                context.observer_dispatcher.dispatch("error", error_event)

                # Flush and close observers even on error
                context.observer_dispatcher.flush_all()
                context.observer_dispatcher.close_all()

            raise
        finally:
            # Release the response-cache connection. On error paths
            # the SQLite file stays on disk so the next process can
            # resume from it; we just let go of the handle.
            if context is not None and context.response_cache is not None:
                try:
                    context.response_cache.close()
                except Exception:  # nosec B110
                    pass

    def _execute_stages(
        self, context: ExecutionContext, state_manager: StateManager
    ) -> tuple[Any, RowLedger]:
        """Execute all pipeline stages with checkpointing.

        Returns the results and the run's row ledger, every stage's events in.
        """
        specs = self.specifications

        # Create progress tracker (stored on context for show_summary later)
        progress_tracker = create_progress_tracker(specs.processing.progress_mode)
        progress_tracker.set_run_progress(context.run_progress)
        context._progress_tracker_ref = progress_tracker

        # Execute with progress tracking
        with progress_tracker:
            context.progress_tracker = progress_tracker
            return self._execute_stages_with_tracking(context, state_manager)

    def _execute_stages_with_tracking(
        self, context: ExecutionContext, state_manager: StateManager
    ) -> tuple[Any, RowLedger]:
        """Execute stages with progress tracking enabled.

        Returns the results and the run's row ledger (see _execute_stages).
        """
        specs = self.specifications
        resume_mode = bool(context.intermediate_data.get("resumed_from_checkpoint"))

        # Create budget controller if max_budget specified
        budget_controller = None
        if specs.processing.max_budget:
            from ondine.utils import BudgetController

            budget_controller = BudgetController(
                max_budget=specs.processing.max_budget,
                warn_at_75=True,
                warn_at_90=True,
                fail_on_exceed=True,
            )

        # Stage 1: Load data
        loader = DataLoaderStage(self.dataframe)
        df = self._execute_stage(loader, specs.dataset, context)
        context.intermediate_data["loaded_data"] = df
        working_df = df

        # The input's size is known: every row now exists in the run's
        # ledger, pending, before any stage reports on it.
        contract = self._resolve_contract()
        if contract.checked:
            # The builder checks the declared columns; only the loaded data
            # shows the ones the prompt never reads (a ticket's own `status`).
            # Delivery would overwrite them, so refuse before any model call.
            clashes = harness_column_conflicts(
                [*df.columns, *specs.dataset.output_columns]
            )
            if clashes:
                raise ContractError(
                    [
                        f"{column}: the source data has a column with this name, "
                        f"which the harness adds to the output; rename it"
                        for column in clashes
                    ]
                )
        ledger = context.open_ledger(contract)

        # Optional: Preprocess loaded data
        if specs.processing.enable_preprocessing:
            from ondine.utils.input_preprocessing import preprocess_container

            self.logger.info("Preprocessing loaded data...")
            working_df, stats = preprocess_container(
                working_df,
                input_columns=specs.dataset.input_columns,
                max_length=specs.processing.preprocessing_max_length,
            )
            self.logger.info(
                f"Preprocessing complete: "
                f"{stats.reduction_pct:.1f}% char reduction, "
                f"{stats.truncated_count} truncated"
            )
            # Store preprocessed data for retry
            context.intermediate_data["preprocessed_data"] = working_df

        # Rows a previous attempt finished, read once, before this attempt
        # adds its own answers to the same cache: resume skips them here and
        # merges their cached answers into the ledger after the model stage.
        previous_rows: set[int] = set()
        if resume_mode:
            previous_rows = self._resume_completed_indices(context)
            working_df = self._filter_container_for_resume(working_df, previous_rows)
            self.logger.info(
                f"Resume mode: {len(working_df)} rows still need processing"
            )

        # Stage 1.5: Knowledge Base retrieval (if configured)
        kb_store = self._components.knowledge_store
        kb_config = specs.metadata.get("knowledge_config") if specs.metadata else None
        if kb_store is not None and kb_config is not None:
            from ondine.stages.knowledge_retrieval_stage import (
                KnowledgeRetrievalStage,
            )

            query_cols = kb_config.get("query_columns") or specs.dataset.input_columns
            top_k = kb_config.get("top_k", 3)

            # Wire builder-level query_transform into the store if not
            # already configured directly on the KnowledgeStore instance.
            qt_spec = kb_config.get("query_transform")
            if qt_spec and getattr(kb_store, "_query_transform", None) is None:
                from ondine.knowledge.query import resolve_query_transform

                kb_store._query_transform = resolve_query_transform(qt_spec)

            reranker = None
            if kb_config.get("rerank"):
                from ondine.knowledge.reranker import resolve_reranker

                reranker = resolve_reranker(
                    kb_config.get(
                        "reranker_model", "cross-encoder/ms-marco-MiniLM-L-12-v2"
                    )
                )

            kb_stage = KnowledgeRetrievalStage(
                store=kb_store,
                query_columns=query_cols,
                top_k=top_k,
                reranker=reranker,
                evaluate=kb_config.get("evaluate", False),
                eval_model=kb_config.get("eval_model", "openai/gpt-4o-mini"),
            )
            working_df = self._execute_stage(kb_stage, working_df, context)

        # Stage 1.7: Evidence priming (if configured) — injects prior evidence
        # from the context store into each row before prompt formatting.
        evidence_priming_cfg = (
            specs.metadata.get("evidence_priming") if specs.metadata else None
        )
        evidence_store = self._components.context_store
        if evidence_priming_cfg is not None and evidence_store is not None:
            from ondine.stages.evidence_retrieval_stage import EvidenceRetrievalStage

            query_cols = (
                evidence_priming_cfg.get("query_columns") or specs.dataset.input_columns
            )
            ev_stage = EvidenceRetrievalStage(
                store=evidence_store,
                query_columns=query_cols,
                top_k=evidence_priming_cfg.get("top_k", 3),
                min_score=evidence_priming_cfg.get("min_score", 0.1),
            )
            working_df = self._execute_stage(ev_stage, working_df, context)

        # Stage 2: Format prompts
        formatter = PromptFormatterStage(
            specs.processing.batch_size, use_jinja2=specs.processing.use_jinja2
        )
        batches = self._execute_stage(formatter, (working_df, specs.prompt), context)
        context.intermediate_data["prompt_batches"] = batches

        # Stage 3: Invoke LLM
        # Pass instructor_mode from metadata to LLMSpec if set
        llm_spec = specs.llm
        if specs.metadata and "instructor_mode" in specs.metadata:
            # Create a copy of the spec with the instructor_mode set
            llm_spec = llm_spec.model_copy(
                update={"instructor_mode": specs.metadata["instructor_mode"]}
            )

        # A client injected via PipelineBuilder.with_custom_llm_client() wins.
        # Before #230 the builder stored it and every execution path built a
        # real client anyway, calling the provider the caller was replacing.
        llm_client = self._components.llm_client or create_llm_client(llm_spec)

        # Wire observer dispatcher to LLM client (for direct SDK integration)
        if context.observer_dispatcher and hasattr(
            llm_client, "set_observer_dispatcher"
        ):
            llm_client.set_observer_dispatcher(context.observer_dispatcher)

        rate_limiter = _build_rate_limiter(specs.processing)
        retry_handler = RetryHandler(
            max_attempts=specs.processing.max_retries,
            initial_delay=specs.processing.retry_delay,
        )

        output_cls = (
            self._components.structured_output_model if specs.metadata else None
        )
        # Structured batches are matched to rows by position, which silently
        # misassigns answers when a model reorders its items. Give the schema a
        # row id the model echoes, so the same id-sorting the JSON path uses
        # realigns a reordered batch and fails a truncated one (#255).
        if output_cls is not None and specs.prompt.batch_size > 1:
            from ondine.strategies.structured_batch import with_row_ids

            indexed = with_row_ids(output_cls)
            if indexed is not None:
                output_cls = indexed
            else:
                self.logger.warning(
                    "Structured output with batch_size > 1 on a schema without an "
                    "'items: list[Model]' field cannot be row-id protected: a "
                    "reordered response would misassign answers. Give the schema "
                    "an 'items' list, or add an 'id' field to its items. See #255."
                )

        llm_stage = LLMInvocationStage(
            llm_client,
            concurrency=specs.processing.concurrency,
            rate_limiter=rate_limiter,
            retry_handler=retry_handler,
            error_policy=specs.processing.error_policy,
            max_retries=specs.processing.max_retries,
            output_cls=output_cls,
            budget_controller=budget_controller,
            adaptive_concurrency=specs.processing.adaptive_concurrency,
        )
        # Stages 2.5-4 build once and run once per group of rows: the whole
        # input, or, under early stop, the window's rows and then the rest.
        aggregator = None
        disaggregator = None
        if specs.prompt.batch_size > 1:
            from ondine.strategies.json_batch_strategy import JsonBatchStrategy

            # Only JSON exists; any other strategy falls back to it.
            aggregator = BatchAggregatorStage(
                batch_size=specs.prompt.batch_size,
                strategy=JsonBatchStrategy(),
                model=specs.llm.model,
                validate_context_window=False,  # Disabled for performance (slow on large datasets)
            )
            disaggregator = BatchDisaggregatorStage(
                strategy=JsonBatchStrategy(),
                retry_failed_individually=True,
            )
            self.logger.info(
                f"Batch aggregation enabled: {specs.prompt.batch_size} rows per API call"
            )

        # Stage 4 reads each answer under the run's contract, or maps the
        # output of the client's own parser.
        custom_parser = self._components.custom_parser
        if not custom_parser:
            # The judge reads the text under the run's contract; a response
            # format it cannot honour fails here, as it always has.
            validate_response_format(
                specs.prompt.response_format,
                specs.dataset.output_columns,
                specs.prompt.regex_patterns,
                json_fields=specs.prompt.json_fields,
            )
        parser_stage = ResponseParserStage(
            parser=custom_parser or None,
            output_columns=specs.dataset.output_columns,
            contract=contract,
        )

        def answer(prompt_batches: list[PromptBatch], answered: set[int]) -> Any:
            """Ask the model about these prompts; return every answer judged.

            ``answered`` holds the response-cache rows an earlier group
            already judged; they are skipped, and this group's are added.
            """
            # Stage 2.5: Aggregate into batch prompts (if batch_size > 1)
            if aggregator is not None:
                prompt_batches = self._execute_stage(
                    aggregator, prompt_batches, context
                )
            # Stage 3: Execute LLM invocation. The response cache is the
            # source of truth for what was answered, this attempt or before.
            context.intermediate_data["response_batches"] = (
                self._execute_stage(llm_stage, prompt_batches, context)
                if prompt_batches
                else []
            )
            response_batches = [
                batch
                for batch in self._restore_completed_response_batches(context)
                if batch.metadata[0].row_index not in answered
            ]
            answered.update(batch.metadata[0].row_index for batch in response_batches)
            if previous_rows:
                self._merge_previous_attempt(
                    ledger, response_batches, previous_rows, stage=llm_stage.name
                )

            # Save checkpoint after expensive LLM stage
            if state_manager.should_checkpoint(context.last_processed_row):
                state_manager.save_checkpoint(context)

            # Stage 3.5: Disaggregate batch responses (if batch_size > 1)
            if disaggregator is not None:
                response_batches = self._execute_stage(
                    disaggregator, response_batches, context
                )
            # Stage 4: Parse responses
            return self._execute_stage(
                parser_stage,
                (response_batches, specs.dataset.output_columns),
                context,
            )

        answered: set[int] = set()
        window = self._early_stop_window(contract, resume_mode, len(working_df))
        if window is None:
            results_df = answer(batches, answered)
        else:
            # Early stop: judge the window's rows before asking about any
            # other, then stop the run if too many were rejected.
            head, tail = _split_prompt_batches(batches, window)
            head_results = answer(head, answered)
            self._check_early_stop(ledger, resume_from=context.session_id)
            results_df = head_results
            results_df.extend(list(answer(tail, answered)))

        # Stage 4.5: Context Store — grounding, storage, contradiction detection
        context_store = self._components.context_store
        grounding_cfg = specs.metadata.get("grounding") if specs.metadata else None
        contradiction_cfg = (
            specs.metadata.get("contradiction_detection") if specs.metadata else None
        )
        confidence_cfg = (
            specs.metadata.get("confidence_scoring") if specs.metadata else None
        )

        if context_store and (grounding_cfg or contradiction_cfg or confidence_cfg):
            results_df = self._apply_context_verification(
                results_df,
                working_df,
                context_store,
                grounding_cfg,
                contradiction_cfg,
                confidence_cfg,
                specs,
                context,
            )

        # Stage 5: Write results (if output spec provided). Under a checked
        # contract the file carries the delivered frame, which exists only
        # once auto-retry has merged in: execute() writes it then (_deliver).
        if specs.output and not contract.checked:
            writer = ResultWriterStage()
            written = self._execute_stage(
                writer, (df, results_df, specs.output), context
            )
            return written, ledger

        # Merge results with original data container
        # Build lookup from results by row_index
        from ondine.adapters.containers import ResultContainerImpl

        results_lookup: dict[int, dict] = {}
        result_columns = [c for c in results_df.columns if c != "_row_index"]
        for row in results_df:
            row_idx = row.get("_row_index", row.get("row_index"))
            if row_idx is not None:
                results_lookup[row_idx] = row

        # Merge into new container
        merged_rows: list[dict] = []
        for idx, orig_row in enumerate(df):
            merged_row = dict(orig_row)
            if idx in results_lookup:
                result_row = results_lookup[idx]
                for col in result_columns:
                    merged_row[col] = result_row.get(col)
            merged_rows.append(merged_row)

        # Determine merged columns
        merged_columns = list(df.columns)
        for col in result_columns:
            if col not in merged_columns:
                merged_columns.append(col)

        return ResultContainerImpl(data=merged_rows, columns=merged_columns), ledger

    @staticmethod
    def _input_row_lookup(
        result_rows: list[dict], working_df: Any, context: ExecutionContext
    ) -> Callable[[int], dict]:
        """Return ``input_row_for(i)``: the input row that result row *i* answers.

        Result rows carry ``_row_index``, the row's position in the full input.
        Matching on list position instead is wrong on resume: the results hold
        every row restored from the cache, while ``working_df`` holds only the
        rows re-sent, so position *i* in one is a different row in the other.
        Falls back to position when a result has no usable ``_row_index``.
        """
        input_rows: list[dict] = list(context.full_input(default=working_df))
        working_rows: list[dict] = list(working_df)

        def input_row_for(position: int) -> dict:
            row_index = result_rows[position].get("_row_index")
            if isinstance(row_index, int) and 0 <= row_index < len(input_rows):
                return input_rows[row_index]
            if position < len(working_rows):
                return working_rows[position]
            return {}

        return input_row_for

    def _apply_context_verification(
        self,
        results_df: Any,
        working_df: Any,
        context_store: Any,
        grounding_cfg: dict | None,
        contradiction_cfg: dict | None,
        confidence_cfg: dict | None,
        specs: PipelineSpecifications,
        context: ExecutionContext,
    ) -> Any:
        """Apply context store verification (grounding, contradiction, confidence).

        Under a checked contract only the rows whose answer passed the
        contract (status accepted or repaired) are verified: a rejected or
        unverified candidate is never grounded, scored, compared, or stored
        as evidence a later run can be primed with. Without a contract every
        row is verified, as always.
        """
        from ondine.context.protocol import EvidenceRecord

        output_cols = specs.dataset.output_columns
        input_cols = specs.dataset.input_columns

        grounding_threshold = (
            grounding_cfg.get("threshold", 0.3) if grounding_cfg else 0.3
        )
        grounding_action = (
            grounding_cfg.get("action", "flag") if grounding_cfg else "flag"
        )
        include_confidence = (
            confidence_cfg.get("include_in_output", True) if confidence_cfg else False
        )

        result_rows = list(results_df)
        input_row_for = self._input_row_lookup(result_rows, working_df, context)
        verified = _verified_rows(result_rows, context.ledger)
        stored_claim_ids: dict[int, str] = {}
        blanked: list[int] = []  # input rows grounding "skip" emptied

        for idx, row in enumerate(result_rows):
            if idx not in verified:
                # Never verified: read as a row with no answer.
                if include_confidence:
                    row["_grounding_score"] = None
                    row["_confidence_score"] = None
                continue
            output_text_parts = []
            for col in output_cols:
                val = row.get(col)
                if val is not None:
                    output_text_parts.append(str(val))
            output_text = " ".join(output_text_parts)

            if not output_text.strip():
                if include_confidence:
                    row["_grounding_score"] = None
                    row["_confidence_score"] = None
                continue

            source_text_parts = []
            input_row = input_row_for(idx)
            for col in input_cols:
                val = input_row.get(col)
                if val is not None:
                    source_text_parts.append(str(val))

            grounding_score = None
            embed_fn = grounding_cfg.get("embed_fn") if grounding_cfg else None
            if grounding_cfg and source_text_parts:
                grounding_results = context_store.ground(
                    output_text,
                    source_text_parts,
                    threshold=grounding_threshold,
                    embed_fn=embed_fn,
                )
                if grounding_results:
                    grounding_score = grounding_results[0].confidence
                    # Only an answer that passed grounding becomes evidence a
                    # later run can be primed with (#308). It is stored as
                    # "input → answer", so a search on a similar input finds
                    # it and the reader sees what was asked.
                    row_index = row.get("_row_index", idx)
                    stored_claim_ids[idx] = context_store.store(
                        EvidenceRecord(
                            text=f"{' '.join(source_text_parts)} → {output_text}",
                            source_ref=f"grounded:row_{row_index}",
                            claim_type="factual",
                            source_type="llm_response",
                            asserted_by="grounding_engine",
                            confidence=grounding_score,
                            metadata={"grounding_threshold": grounding_threshold},
                        )
                    )
                else:
                    grounding_score = 0.0
                    if grounding_action == "skip":
                        for col in output_cols:
                            row[col] = None
                        grounding_score = None
                        row_index = row.get("_row_index")
                        blanked.append(row_index if isinstance(row_index, int) else idx)

            if include_confidence:
                row["_grounding_score"] = grounding_score
            if grounding_cfg and grounding_action == "flag":
                row["_grounding_score"] = grounding_score

        if blanked:
            _report_unlisted_stage_failure(
                context.ledger,
                blanked,
                stage=_VERIFICATION_STAGE,
                message=(
                    f"the answer is not grounded in the row's input (score "
                    f"below {grounding_threshold}); grounding action 'skip' "
                    f"emptied it"
                ),
            )

        if contradiction_cfg:
            key_cols = contradiction_cfg.get("key_columns") or input_cols
            value_cols = contradiction_cfg.get("value_columns") or output_cols
            tolerance = contradiction_cfg.get("tolerance")

            key_to_claims: dict[str, list[tuple[int, str, str]]] = {}
            for idx, row in enumerate(result_rows):
                if idx not in verified:
                    continue
                # Key columns are usually input columns, which the parsed
                # result row does not carry; read them from the input row, or
                # every row shares an empty key and any two answers conflict
                # (#311). A key that is an output column comes from the result.
                input_row = input_row_for(idx)
                key_parts = [
                    str(row[c] if c in row else input_row.get(c, "")) for c in key_cols
                ]
                key = "|".join(key_parts)
                val_parts = [str(row.get(c, "")) for c in value_cols]
                val = "|".join(val_parts)
                claim_id = stored_claim_ids.get(idx, "")
                key_to_claims.setdefault(key, []).append((idx, claim_id, val))

            for key, entries in key_to_claims.items():
                if len(entries) < 2:
                    continue
                # The flag is decided here, from the answers alone. Only rows
                # that passed grounding have a stored claim, so the edge in
                # the store is recorded when both sides have one.
                seen_values: dict[str, str] = {}
                for idx, claim_id, val in entries:
                    if not val or val in seen_values:
                        continue
                    for prev_val, prev_cid in seen_values.items():
                        if not _values_contradict(prev_val, val, tolerance):
                            continue
                        result_rows[idx]["_contradiction"] = True
                        if prev_cid and claim_id:
                            try:
                                context_store.add_contradiction(prev_cid, claim_id)
                            except Exception as exc:  # noqa: BLE001
                                logger.debug("Contradiction store failed: %s", exc)
                    seen_values[val] = claim_id

        if include_confidence:
            scoring_mode = (
                confidence_cfg.get("scoring_mode", "default")
                if confidence_cfg
                else "default"
            )
            for idx, row in enumerate(result_rows):
                gs = row.get("_grounding_score")
                if gs is not None:
                    if scoring_mode == "sigmoid":
                        # Sigmoid centered at 0.3, steepness 10
                        row["_confidence_score"] = 1.0 / (
                            1.0 + math.exp(-10 * (gs - 0.3))
                        )
                    elif scoring_mode == "grounding_only":
                        row["_confidence_score"] = min(1.0, gs)
                    else:
                        # Default: current formula (backward compatible)
                        search_results = context_store.search(
                            " ".join(str(row.get(c, "")) for c in output_cols),
                            limit=1,
                        )
                        support = (
                            search_results[0].support_count if search_results else 0
                        )
                        row["_confidence_score"] = min(
                            1.0, gs * 0.7 + min(support, 5) / 5 * 0.3
                        )
                else:
                    row["_confidence_score"] = None

        from ondine.adapters.containers import ResultContainerImpl

        columns = list(results_df.columns)
        extra_cols = []
        if (
            grounding_cfg
            and grounding_action == "flag"
            and "_grounding_score" not in columns
        ):
            extra_cols.append("_grounding_score")
        if include_confidence and "_confidence_score" not in columns:
            extra_cols.append("_confidence_score")
        if contradiction_cfg and "_contradiction" not in columns:
            extra_cols.append("_contradiction")

        return ResultContainerImpl(data=result_rows, columns=columns + extra_cols)

    def _filter_container_for_resume(
        self, container: Any, already_done: set[int]
    ) -> Any:
        """Return only rows that still need processing, preserving original indices.

        The response cache, when present, is the authority on what is done: it
        records every finished row including ones that completed *above* a gap,
        so a row already answered is never re-called even though the contiguous
        checkpoint watermark stops below it (#241). Without a cache there is no
        per-row record to consult, so we fall back to the watermark and re-do
        the (bounded) window above it. ``already_done`` is that set, from
        :meth:`_resume_completed_indices`.
        """
        from ondine.adapters.containers import DictListContainer

        filtered_rows = []
        for idx, row in enumerate(container):
            if idx in already_done:
                continue
            resumed_row = dict(row)
            resumed_row["_index"] = idx
            filtered_rows.append(resumed_row)

        columns = list(container.columns)
        if "_index" not in columns:
            columns.append("_index")
        return DictListContainer(data=filtered_rows, columns=columns)

    def _resume_completed_indices(self, context: ExecutionContext) -> set[int]:
        """Row indices resume must not re-process.

        Prefer the response cache's exact set of finished rows; fall back to the
        contiguous ``0..watermark`` prefix when no cache is attached.
        """
        if context.response_cache is not None:
            return context.response_cache.completed_row_indices(context.session_id)
        return set(range(context.last_processed_row + 1))

    def _restore_completed_response_batches(
        self, context: ExecutionContext
    ) -> list[ResponseBatch]:
        """Rebuild response batches from the durable response cache
        (or, for pipelines without a cache, from the legacy inline
        checkpoint list).

        ``structured_result`` is always ``None`` on the restored
        responses: resume crosses a process boundary and the parsed
        Pydantic object cannot survive serialization. Downstream
        disaggregator code re-parses from ``text`` when needed.
        """
        restored_batches: list[ResponseBatch] = []

        if context.response_cache is not None:
            for idx, (row_index, cached, meta) in enumerate(
                context.response_cache.iter_completed(context.session_id)
            ):
                response = LLMResponse(
                    text=cached.text,
                    tokens_in=cached.tokens_in,
                    tokens_out=cached.tokens_out,
                    model=cached.model,
                    cost=cached.cost,
                    latency_ms=cached.latency_ms,
                    metadata=cached.metadata,
                )
                metadata = RowMetadata(
                    row_index=row_index,
                    row_id=meta.row_id,
                    custom=meta.custom,
                )
                restored_batches.append(
                    ResponseBatch(
                        responses=[response],
                        metadata=[metadata],
                        tokens_used=response.tokens_in + response.tokens_out,
                        cost=response.cost,
                        batch_id=idx,
                        latencies_ms=[response.latency_ms],
                    )
                )
            return restored_batches

        for idx, record in enumerate(
            context.intermediate_data.get("completed_responses", [])
        ):
            row_metadata = record.get("row_metadata", {})
            response = LLMResponse(
                text=record.get("text", ""),
                tokens_in=record.get("tokens_in", 0),
                tokens_out=record.get("tokens_out", 0),
                model=record.get("model", self.specifications.llm.model),
                cost=Decimal(str(record.get("cost", "0"))),
                latency_ms=record.get("latency_ms", 0.0),
                metadata=record.get("metadata", {}) or {},
                structured_result=record.get("_structured_result"),
            )
            metadata = RowMetadata(
                row_index=row_metadata.get("row_index", idx),
                row_id=row_metadata.get("row_id"),
                custom=row_metadata.get("custom", {}) or {},
            )
            restored_batches.append(
                ResponseBatch(
                    responses=[response],
                    metadata=[metadata],
                    tokens_used=response.tokens_in + response.tokens_out,
                    cost=response.cost,
                    batch_id=idx,
                    latencies_ms=[response.latency_ms],
                )
            )

        return restored_batches

    async def execute_async(self, resume_from: UUID | None = None) -> ExecutionResult:
        """
        Execute pipeline asynchronously.

        Uses AsyncExecutor for non-blocking execution. Ideal for integration
        with FastAPI, aiohttp, and other async frameworks.

        Args:
            resume_from: Optional session ID to resume from checkpoint

        Returns:
            ExecutionResult with data and metrics

        Raises:
            ValueError: If executor doesn't support async
        """
        if not self.executor.supports_async():
            raise ValueError(
                "Current executor doesn't support async. "
                "Use AsyncExecutor: Pipeline(specs, executor=AsyncExecutor())"
            )

        # For now, wrap synchronous execution in async
        # TODO: Implement fully async execution pipeline
        import asyncio

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.execute, resume_from)

    def execute_stream(
        self, chunk_size: int | None = None
    ) -> Iterator[ExecutionResult]:
        """
        Execute pipeline in streaming mode.

        Processes data in chunks for memory-efficient handling of large datasets.
        Ideal for datasets that don't fit in memory.

        Args:
            chunk_size: Number of rows per chunk (uses executor's chunk_size if None)

        Yields:
            ExecutionResult objects for each processed chunk

        Raises:
            ValueError: If executor doesn't support streaming
        """
        if not self.executor.supports_streaming():
            raise ValueError(
                "Current executor doesn't support streaming. "
                "Use StreamingExecutor: Pipeline(specs, executor=StreamingExecutor())"
            )

        # Use executor's chunk_size if not provided
        if chunk_size is None and isinstance(self.executor, StreamingExecutor):
            chunk_size = self.executor.chunk_size
        elif chunk_size is None:
            chunk_size = 1000  # Default fallback

        streaming_config: dict[str, Any] = {}
        if isinstance(self.specifications.metadata, dict):
            streaming_config = self.specifications.metadata.get("streaming", {}) or {}
        max_pending_chunks = streaming_config.get("max_pending_chunks", 3)

        import asyncio
        import queue
        import threading

        result_queue: queue.Queue[tuple[str, ExecutionResult | Exception | None]] = (
            queue.Queue(maxsize=max_pending_chunks)
        )
        stop_requested = threading.Event()

        def publish(kind: str, payload: ExecutionResult | Exception | None) -> None:
            while True:
                if stop_requested.is_set():
                    return
                try:
                    result_queue.put((kind, payload), timeout=0.1)
                    return
                except queue.Full:
                    continue

        def runner() -> None:
            async def stream_results() -> None:
                try:
                    async for chunk_result in self.execute_stream_async(
                        chunk_size=chunk_size,
                        max_pending_chunks=max_pending_chunks,
                    ):
                        if stop_requested.is_set():
                            break
                        publish("item", chunk_result)
                    publish("done", None)
                except Exception as exc:
                    publish("error", exc)

            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                loop.run_until_complete(stream_results())
                loop.run_until_complete(loop.shutdown_asyncgens())
            finally:
                asyncio.set_event_loop(None)
                loop.close()

        thread = threading.Thread(target=runner, daemon=True)
        thread.start()

        try:
            while True:
                kind, payload = result_queue.get()
                if kind == "item":
                    yield payload  # type: ignore[misc]
                elif kind == "error":
                    raise payload  # type: ignore[misc]
                else:
                    break
        finally:
            stop_requested.set()
            thread.join(timeout=1)

    async def execute_stream_async(
        self,
        chunk_size: int = 10000,
        max_pending_chunks: int = 3,
        output_path: str | Path | None = None,
    ) -> AsyncIterator[ExecutionResult]:
        """
        Execute pipeline in true streaming mode with bounded memory.

        This is the recommended method for processing large datasets (100K+ rows).
        Memory usage is O(chunk_size), not O(total_rows).

        Uses:
        - Polars LazyFrame for memory-efficient data loading
        - Bounded async queue for backpressure
        - Incremental result writing

        Args:
            chunk_size: Number of rows per chunk (default: 10000)
            max_pending_chunks: Max chunks in processing queue (default: 3)
            output_path: Optional path to write results incrementally

        Yields:
            ExecutionResult for each processed chunk

        Example:
            async for chunk_result in pipeline.execute_stream_async(chunk_size=5000):
                print(f"Processed {chunk_result.metrics.processed_rows} rows")

        Memory Guarantee:
            Peak memory ≈ chunk_size * max_pending_chunks * avg_row_size
            Independent of total dataset size.
        """
        import asyncio

        start_time = datetime.now()
        execution_id = uuid4()

        # Setup streaming components
        specs = self.specifications
        source_path = specs.dataset.source_path
        budget_controller = None
        if specs.processing.max_budget:
            from ondine.utils.budget_controller import BudgetController

            budget_controller = BudgetController(
                max_budget=specs.processing.max_budget,
                fail_on_exceed=True,
            )

        if source_path is None and self.dataframe is None:
            raise ValueError(
                "Streaming mode requires a file path or dataframe. "
                "Set source_path in DatasetSpec or provide a dataframe."
            )

        # Initialize writer if output path provided
        writer: StreamingResultWriter | None = None
        if output_path:
            writer = StreamingResultWriter(output_path)

        # Note: StreamingProcessor is available for advanced use cases
        # but current implementation processes chunks directly

        # Track aggregate metrics
        total_rows = 0
        total_cost = Decimal("0")
        total_tokens = 0
        chunk_index = 0

        producer_task = None
        producer_error = None

        # The whole run's ledger. A file's length is unknown until it has been
        # read, so that ledger grows chunk by chunk; a frame's is known now.
        known_rows = 0
        if not source_path and self.dataframe is not None:
            known_rows = len(self.dataframe)
        ledger = self._start_stream_ledger(known_rows)
        # A stream checks early stop between chunks, never inside one.
        early_stop_window = self._resolve_contract().policy.early_stop_window
        first_row = 0  # input position of the next chunk's first row

        try:
            # Create data source
            if source_path:
                loader = StreamingDataLoader(
                    path=source_path,
                    chunk_size=chunk_size,
                    columns=specs.dataset.input_columns,
                )
                data_source = loader.stream_chunks()
            else:
                # Stream from in-memory dataframe
                data_source = self._stream_dataframe_chunks(self.dataframe, chunk_size)

            queue: asyncio.Queue[pl.DataFrame | None] = asyncio.Queue(
                maxsize=max_pending_chunks
            )

            async def producer() -> None:
                nonlocal producer_error
                try:
                    async for chunk_pl in data_source:
                        await queue.put(chunk_pl)
                except Exception as exc:
                    producer_error = exc
                finally:
                    await queue.put(None)

            producer_task = asyncio.create_task(producer())

            # Process each chunk through the pipeline
            while True:
                chunk_pl = await queue.get()
                if chunk_pl is None:
                    break
                # Early stop, once the chunks so far hold the window: decided
                # before this chunk costs anything.
                if first_row >= early_stop_window:
                    self._check_early_stop(ledger, stream=True)

                # Convert Polars to Pandas for compatibility with existing stages
                try:
                    chunk_df = chunk_pl.to_pandas()
                except ImportError as exc:
                    raise_parquet_extra_error(
                        "Converting streamed pipeline chunks to pandas", exc
                    )

                # Process this chunk through the pipeline
                chunk_result = await self._process_chunk_async(
                    chunk_df, execution_id, chunk_index
                )
                self._merge_chunk_ledger(ledger, chunk_result, first_row, len(chunk_df))
                first_row += len(chunk_df)

                # Update aggregates
                total_rows += chunk_result.metrics.processed_rows
                total_cost += chunk_result.costs.total_cost
                total_tokens += chunk_result.costs.total_tokens

                # Write incrementally if writer configured
                if writer and chunk_result.data is not None:
                    result_pl = chunk_result.to_polars()
                    await writer.append_async(result_pl)

                chunk_index += 1
                yield chunk_result

                # Enforce streaming budgets across chunk boundaries using cumulative cost.
                if budget_controller is not None:
                    budget_controller.check_budget(total_cost)

                # Yield control to event loop
                await asyncio.sleep(0)

            if producer_error is not None:
                raise producer_error

        except EarlyStopError:
            raise  # the stop is recorded already
        except BudgetExceededError:
            self._stop_stream(ledger, StopReason.BUDGET_CAP)
            raise
        except BaseException:
            # A crash, a cancelled task, or a consumer that stopped reading
            # (GeneratorExit at the yield): the rows not reached never will be.
            self._stop_stream(ledger, StopReason.CRASH)
            raise
        finally:
            self._hold_ledger(ledger, finished=True)
            if producer_task and not producer_task.done():
                producer_task.cancel()
                try:
                    await producer_task
                except asyncio.CancelledError:
                    pass

            # Finalize writer
            if writer:
                write_stats = writer.finalize()
                self.logger.info(f"Streaming output: {write_stats}")

        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        # A run can finish inside one clock tick — small frames, or Windows,
        # where datetime.now() has ~15ms resolution — leaving duration at
        # exactly 0.0. Dividing there raised ZeroDivisionError from the final
        # log line, killing a run whose work had already completed
        # successfully. Every other throughput site in the codebase guards
        # this; this one did not.
        rate = total_rows / duration if duration > 0 else float(total_rows)
        self.logger.info(
            f"Streaming complete: {total_rows} rows in {duration:.1f}s "
            f"({rate:.1f} rows/sec), "
            f"cost: ${total_cost:.4f}"
        )

    async def _stream_dataframe_chunks(
        self, df: pd.DataFrame, chunk_size: int
    ) -> AsyncIterator[pl.DataFrame]:
        """Stream chunks from an in-memory DataFrame."""
        import asyncio

        for start in range(0, len(df), chunk_size):
            end = min(start + chunk_size, len(df))
            chunk_pd = df.iloc[start:end]
            yield pl.from_pandas(chunk_pd)
            await asyncio.sleep(0)  # Yield to event loop

    async def _process_chunk_async(
        self,
        chunk_df: pd.DataFrame,
        execution_id: UUID,
        chunk_index: int,
    ) -> ExecutionResult:
        """Process a single chunk through the pipeline stages."""
        from ondine.orchestration import AsyncExecutor

        chunk_start = datetime.now()

        # Create a mini-pipeline for this chunk
        chunk_specs = self.specifications.model_copy(deep=True)
        chunk_specs.dataset.source_path = None  # Use dataframe
        chunk_specs.output = None  # Don't write (we handle it)

        chunk_pipeline = Pipeline(
            specifications=chunk_specs,
            dataframe=chunk_df,
            executor=AsyncExecutor(),
            # Share the caller's instances. Passing them explicitly is what
            # keeps chunks off deep copies: model_copy(deep=True) above would
            # clone anything carried inside the specifications instead.
            components=self._components,
        )
        chunk_pipeline._is_subpipeline = True

        # Execute the chunk
        result = await chunk_pipeline.execute_async()

        chunk_end = datetime.now()
        duration = (chunk_end - chunk_start).total_seconds()

        self.logger.debug(
            f"Chunk {chunk_index}: {len(chunk_df)} rows in {duration:.2f}s"
        )

        return result

    def execute_stream_pipelined(
        self,
        chunk_size: int = 10000,
    ) -> Iterator[ExecutionResult]:
        """Execute pipeline with 1-chunk lookahead overlap.

        While the LLM processes chunk N, CPU stages (format, aggregate)
        prepare chunk N+1. This overlaps I/O wait with CPU work, yielding
        measurable speedup when LLM latency dominates (the common case).

        Same output as execute_stream() — behavioral contract is identical.
        The only difference is wall-clock performance.

        Args:
            chunk_size: Rows per chunk. Each chunk is an independent
                mini-pipeline that flows through all stages.

        Yields:
            ExecutionResult for each completed chunk.
        """
        import asyncio

        async def _run_pipelined() -> list[ExecutionResult]:
            return [r async for r in self._execute_stream_pipelined_async(chunk_size)]

        return iter(asyncio.run(_run_pipelined()))

    async def _execute_stream_pipelined_async(
        self,
        chunk_size: int,
    ) -> AsyncIterator[ExecutionResult]:
        """Async pipelined streaming — 1-chunk lookahead.

        Overlaps chunk processing: while chunk N executes (mostly LLM I/O),
        chunk N+1's _process_chunk_async is launched concurrently. Since CPU
        stages are fast and LLM is I/O-bound, the CPU prep for N+1 runs
        during N's network wait.

        Uses the existing _process_chunk_async — no stage reconstruction.
        """
        import asyncio

        df = self.dataframe
        ledger = self._start_stream_ledger(0 if df is None else len(df))
        # A stream checks early stop between chunks, never inside one.
        early_stop_window = self._resolve_contract().policy.early_stop_window
        if df is None or df.empty:
            self._hold_ledger(ledger, finished=True)
            return

        first_rows = list(range(0, len(df), chunk_size))
        chunks = [df.iloc[i : i + chunk_size] for i in first_rows]
        execution_id = uuid4()

        self.logger.info(
            f"Pipelined streaming: {len(df)} rows in {len(chunks)} chunks "
            f"of {chunk_size}"
        )

        pending_task: asyncio.Task | None = None

        try:
            for chunk_index, chunk_df in enumerate(chunks):
                # Launch this chunk's full pipeline as async task
                task = asyncio.create_task(
                    self._process_chunk_async(chunk_df, execution_id, chunk_index)
                )

                # If previous chunk is in flight, await it and yield
                if pending_task is not None:
                    result = await pending_task
                    self._merge_chunk_ledger(
                        ledger,
                        result,
                        first_rows[chunk_index - 1],
                        len(chunks[chunk_index - 1]),
                    )
                    yield result
                    # Early stop, once the chunks merged hold the window. This
                    # chunk is already in flight: it is cancelled.
                    if first_rows[chunk_index] >= early_stop_window:
                        try:
                            self._check_early_stop(ledger, stream=True)
                        except EarlyStopError:
                            task.cancel()
                            await asyncio.gather(task, return_exceptions=True)
                            raise

                pending_task = task

            # Drain the last chunk
            if pending_task is not None:
                result = await pending_task
                self._merge_chunk_ledger(
                    ledger, result, first_rows[-1], len(chunks[-1])
                )
                yield result
        except EarlyStopError:
            raise  # the stop is recorded already
        except BudgetExceededError:
            self._stop_stream(ledger, StopReason.BUDGET_CAP)
            raise
        except BaseException:
            # A crash, a cancelled task, or a consumer that stopped reading
            # (GeneratorExit at the yield): the rows not reached never will be.
            self._stop_stream(ledger, StopReason.CRASH)
            raise
        finally:
            self._hold_ledger(ledger, finished=True)

    def _execute_stage(
        self, stage: Any, input_data: Any, context: ExecutionContext
    ) -> Any:
        """Execute a single stage with observer notifications."""
        tracker_ref = getattr(context, "_progress_tracker_ref", None)
        tracker_active = tracker_ref is not None and not isinstance(
            tracker_ref, NoOpProgressTracker
        )

        for observer in self.observers:
            if tracker_active and isinstance(observer, LoggingObserver):
                continue
            observer.on_stage_start(stage, context)

        try:
            result = stage.execute(input_data, context)

            for observer in self.observers:
                if tracker_active and isinstance(observer, LoggingObserver):
                    continue
                observer.on_stage_complete(stage, context, result)

            return result

        except Exception as e:
            # Notify observers of error
            for observer in self.observers:
                observer.on_stage_error(stage, context, e)
            raise

    # ── the row ledger ────────────────────────────────────────────────────
    #
    # The data-quality harness. The ledger is the only record of row fate,
    # and the parse stage asks the judge for every answer and reports its
    # verdict there. A run's contract is the one the builder compiled, or the
    # unchecked one. Under the unchecked contract today's outputs (errors,
    # counters, blanked cells) are read from the ledger with today's rules
    # (RowLedger.reported_losses). Under a checked contract the client's
    # frame, errors and counters are read from its snapshot (_deliver).

    def _resolve_contract(self) -> OutputContract:
        """The run's output contract: the one place a run's contract is chosen.

        The ledger's policy, the parse stage's judge, a resumed attempt's
        restored answers and every streamed chunk all read it from here, so
        they cannot judge one run under two contracts.

        The builder's compiled contract when the client declared one
        (``PipelineComponents.output_contract``). Otherwise the unchecked
        contract, built from the pipeline's output columns and response
        format: nothing is checked under it, and the judge reads every answer
        exactly as the parser factory's parser does. A response format the
        contract cannot read (a regex format missing a column's pattern) is
        the parser factory's problem to report, not a reason to refuse a run
        that works today, so it falls back to a plain-text contract over the
        same columns; the ledger's policy is the same either way.
        """
        declared = self._components.output_contract
        if declared is not None:
            return declared
        dataset = self.specifications.dataset
        prompt = self.specifications.prompt
        columns = list(dataset.output_columns) or ["output"]
        try:
            return build_contract(
                columns,
                response_format=prompt.response_format,
                regex_patterns=prompt.regex_patterns,
            )
        except ContractError as error:
            self.logger.debug(f"Unchecked contract falls back to plain text: {error}")
            return build_contract(columns)

    #: Margin on a retried row's estimated cost: a retry's answer can be
    #: longer than the failed one it replaces.
    _RETRY_COST_MARGIN = Decimal("1.25")

    def _affordable_retries(
        self,
        failed_indices: list[int],
        remaining: Decimal,
        *,
        spent: Decimal,
        rows_asked: int,
        ledger: RowLedger | None,
    ) -> list[int]:
        """The leading rows of ``failed_indices`` whose retries fit ``remaining``.

        A row's retry is estimated at the larger of two figures, times a
        margin. The run's cost per paid row: ``spent`` over the rows asked so
        far, less the failed rows the ledger shows no paid answer for (a
        provider error costs nothing, and would dilute the mean). And the
        row's own cost per paid attempt, for a row longer than most.
        Input order, like re-ask's ``_affordable``: the first row that does
        not fit ends the pass, so a pass never skips ahead to cheaper rows.
        """
        own: dict[int, Decimal] = {}
        free = 0
        if ledger is not None:
            for index in failed_indices:
                outcome = ledger.outcome(index)
                if outcome.attempts:
                    own[index] = outcome.cost / len(outcome.attempts)
                else:
                    free += 1
        per_row = spent / max(rows_asked - free, 1)

        chosen: list[int] = []
        planned = Decimal("0")
        for index in failed_indices:
            estimate = max(per_row, own.get(index, per_row)) * self._RETRY_COST_MARGIN
            if planned + estimate > remaining:
                break
            planned += estimate
            chosen.append(index)
        return chosen

    def _early_stop_window(
        self, contract: OutputContract, resumed: bool, rows: int
    ) -> int | None:
        """How many first rows to judge before the others; None: no early stop.

        Only a fresh, top-level run under a checked contract stops early, and
        only with rows left past the window (stopping saves nothing
        otherwise). A sub-pipeline's rows are its parent's to count; a
        resumed run is one its client chose to finish.
        """
        policy = contract.policy
        if (
            not contract.checked
            or policy.early_stop_fraction is None
            or policy.on_failure == "deliver_flagged"
            or resumed
            or self._is_subpipeline
            or rows <= policy.early_stop_window
        ):
            return None
        return policy.early_stop_window

    def _check_early_stop(
        self,
        ledger: RowLedger,
        *,
        resume_from: UUID | None = None,
        stream: bool = False,
    ) -> None:
        """Raise :class:`EarlyStopError` if the ledger's first rows call for it.

        Records the stop first, so the report the error quotes, and the
        ledger the client reads afterwards, show the rows never asked as
        failed for "early stop". ``resume_from`` is the session a client can
        resume to finish the run anyway; streams have none.
        """
        tally = ledger.early_stop_tally()
        if tally is None or not ledger.early_stop_reached():
            return
        if stream:
            self._stop_stream(ledger, StopReason.EARLY_STOP)
        else:
            ledger.record_run_stopped(StopReason.EARLY_STOP)
            self._hold_ledger(ledger, finished=True)
        report = self.run_report
        rejected, window = tally
        fraction = self._resolve_contract().policy.early_stop_fraction
        assert fraction is not None  # a tally exists only when early stop is on
        resume_hint = (
            None
            if resume_from is None
            else f"pipeline.execute(resume_from=UUID('{resume_from}'))"
        )
        raise EarlyStopError(
            rejected,
            window,
            fraction,
            () if report is None else report.top_rejection_reasons,
            resume_hint=resume_hint,
        )

    def _hold_ledger(self, ledger: RowLedger | None, *, finished: bool) -> None:
        """Make ``ledger`` the one :attr:`row_ledger` reads.

        ``finished``: nothing reports to it any more, so its first snapshot
        is final and replaces it. False while a stream is still merging
        chunks into it.
        """
        self._row_ledger = ledger
        self._ledger_finished = finished
        self._ledger_snapshot = None
        self._last_result = None

    def _record_run_stopped(
        self, context: ExecutionContext, reason: StopReason
    ) -> None:
        """A run raised: rows its ledger never heard of become failed, for ``reason``.

        The context's ledger, which the stages reported to. If the run raised
        before its input was loaded, that ledger covers the rows the context
        knew of, none for a fresh run.
        """
        ledger = context.ledger
        ledger.record_run_stopped(reason)
        self._hold_ledger(ledger, finished=True)

    def _merge_previous_attempt(
        self,
        ledger: RowLedger,
        restored: list[ResponseBatch],
        previous_rows: set[int],
        *,
        stage: str,
    ) -> None:
        """Merge into ``ledger`` what a previous attempt left in the cache.

        Resume does not re-ask rows the cache holds, so this attempt reports
        nothing for them; without this they would read, to the ledger, as
        rows the run never reached. The previous attempt's responses are
        reported again, the way the model stage reported them
        (``report_response``), into a context of their own whose ledger is
        then merged, as any sub-pipeline's is. Merged rather than reported to
        this run's context, so today's error list and counters, which never
        named a restored row, stay as they were (``RowLedger.reported_losses``).
        """
        previous = ExecutionContext(total_rows=ledger.row_count)
        previous.open_ledger(self._resolve_contract())
        for batch in restored:
            for response, metadata in zip(
                batch.responses, batch.metadata, strict=False
            ):
                # The restore path rebuilds every cached row as an LLMResponse.
                if (
                    isinstance(response, LLMResponse)
                    and metadata.row_index in previous_rows
                ):
                    report_response(previous, response, metadata, stage=stage)
        ledger.merge(previous.ledger, range(previous.ledger.row_count))

    def _start_stream_ledger(self, row_count: int) -> RowLedger:
        """The whole streamed run's ledger; each chunk's merges into it.

        ``row_count`` is 0 when the stream reads a file whose length is
        unknown: the ledger then widens chunk by chunk, so rows past the last
        chunk read are not in it at all.
        """
        contract = self._resolve_contract()
        policy = LedgerPolicy.from_contract(contract)
        ledger = RowLedger(row_count, policy)
        self._hold_ledger(ledger, finished=False)
        self._stream_reports = (
            _StreamReports(contract, policy) if contract.checked else None
        )
        return ledger

    def _merge_chunk_ledger(
        self,
        ledger: RowLedger,
        chunk_result: ExecutionResult,
        first_row: int,
        rows: int,
    ) -> None:
        """Merge a chunk's ledger into the run's, at the chunk's input rows.

        Under a checked contract the chunk's report is read first and kept
        for the run report: reading it freezes the chunk's snapshot, which the
        chunk's own result keeps, with its chunk-local numbering, as today.
        The merge then releases the chunk's live ledger, so a stream holds one
        live ledger, the run's, however many chunks it has run.

        With no contract a report costs a copy of the chunk's rows and hardly
        anyone reads one, so none is built here. The chunk keeps its compact
        ledger for a report read later, and the run report comes from the
        run's ledger.
        """
        ledger.widen(first_row + rows)
        checked = self._stream_reports is not None
        report = chunk_result.report if checked else None
        chunk_result.merge_ledger_into(
            ledger, range(first_row, first_row + rows), retry=False, keep=not checked
        )
        if self._stream_reports is not None:
            self._stream_reports.add(report, rows)

    def _stop_stream(self, ledger: RowLedger, reason: StopReason) -> None:
        """A stream raised: its unreached rows are failed, for ``reason``."""
        ledger.record_run_stopped(reason)
        if self._stream_reports is not None:
            self._stream_reports.stop = reason

    def _deliver(
        self,
        result: ExecutionResult,
        contract: OutputContract,
        context: ExecutionContext,
    ) -> tuple[Delivery, Any]:
        """The delivery of ``result``'s ledger snapshot, and the frame it makes.

        Under a checked contract only; the caller adopts both
        (``ExecutionResult.adopt_delivery``). The values are the ones the
        parse stage wrote, read from the result's own rows (decision D-C):
        row ``i`` of the result is input row ``i``, auto-retry recoveries
        merged in. Delivery keeps or blanks each one by the row's status and
        adds the five harness columns.

        The frame keeps today's column order (inputs, outputs, then any
        column context verification added), with the harness columns last.
        An input or output column named like a harness column is refused by
        delivery, never overwritten. With an output spec the file is written
        here, from the delivered frame, so it carries the same columns and
        statuses as the result; the frame returned is then the one written.
        """
        from ondine.adapters.containers import ResultContainerImpl

        snapshot = result.row_ledger
        if snapshot is None:  # pragma: no cover - every pipeline run has one
            raise RuntimeError("a pipeline run's result has no row ledger")
        outputs = list(contract.output_columns)
        rows = result.to_list()
        frame_columns = getattr(result.data, "columns", None)
        order = (
            [str(column) for column in frame_columns]
            if frame_columns is not None
            else column_order(rows)
        )
        inputs = [column for column in order if column not in outputs]
        delivery = deliver(
            snapshot,
            {
                i: {column: row.get(column) for column in outputs}
                for i, row in enumerate(rows)
            },
            [{column: row.get(column) for column in inputs} for row in rows],
            contract,
            input_columns=inputs,
        )
        columns = [*order, *(c for c in outputs if c not in order), *HARNESS_COLUMNS]
        records = delivery.records()
        data: Any = ResultContainerImpl(
            data=[
                {column: record.get(column) for column in columns} for record in records
            ],
            columns=columns,
        )
        if self.specifications.output is not None:
            data = self._write_delivered(data, columns, context)
        return delivery, data

    def _write_delivered(
        self, delivered: Any, columns: list[str], context: ExecutionContext
    ) -> Any:
        """Write the delivered frame to the output spec; return what was written.

        The result writer merges its results into the loaded input by row
        position, with the client's merge strategy, exactly as it writes an
        unchecked run's results: here every column that is not an input
        column, the harness columns included.
        """
        from ondine.adapters.containers import ResultContainerImpl

        original = context.intermediate_data["loaded_data"]
        written_columns = [c for c in columns if c not in list(original.columns)]
        for column in self.specifications.dataset.output_columns:
            if column not in written_columns:
                written_columns.append(column)
        results = ResultContainerImpl(
            data=[
                {"_row_index": index, **{c: row.get(c) for c in written_columns}}
                for index, row in enumerate(delivered)
            ],
            columns=["_row_index", *written_columns],
        )
        return self._execute_stage(
            ResultWriterStage(),
            (original, results, self.specifications.output),
            context,
        )

    def _check_resume_contract(
        self, context: ExecutionContext, contract: OutputContract, session: UUID
    ) -> None:
        """Refuse to resume under rules other than the first attempt's (D2).

        Resume re-judges the answers the first attempt left in the cache. The
        judge is deterministic, so the same contract gives the same statuses;
        a different one would silently give others. The checkpoint records
        the contract (:func:`_stamp_contract`) for that check. Without a
        contract, on either side, nothing is recorded and nothing changes.

        Raises:
            ValueError: The contract changed (the message names what), the
                contract was dropped, or the checkpoint records none while
                this run declares one, so the rules cannot be proven equal.
        """
        stored = context.intermediate_data.get(_CONTRACT_RECORD)
        if not contract.checked:
            if stored is not None:
                raise ValueError(
                    f"Cannot resume session {session}: its checkpoint was made "
                    f"under an output contract and this run declares none. "
                    f"Resume with the same contract declarations, or start a "
                    f"new run."
                )
            return
        if not isinstance(stored, dict) or "fingerprint" not in stored:
            raise ValueError(
                f"Cannot resume session {session} under an output contract: "
                f"its checkpoint records no contract (it was made without one, "
                f"or by an earlier Ondine), so Ondine cannot prove its answers "
                f"were judged under the same rules. Start a new run."
            )
        if stored["fingerprint"] == contract.fingerprint:
            return
        changes = _contract_changes(
            stored.get("parts") or {}, _contract_parts(contract)
        )
        raise ValueError(
            f"Cannot resume session {session}: the output contract changed "
            f"since it started ({'; '.join(changes)}). Resume re-judges the "
            f"answers already received, so they must be judged under the same "
            f"rules. Restore the previous declarations, or start a new run."
        )

    def _attach_response_cache(self, context: ExecutionContext, checkpoint_dir) -> None:
        """Give *context* the durable response cache, unless nothing can read it.

        The cache is the source of truth for resume — the JSON checkpoint only
        carries counters — and lives beside the checkpoint directory so backing
        one up takes the response history with it.

        Sub-pipelines get no cache. Each is constructed fresh, so its
        ExecutionContext has a new uuid4 session_id, and the cache is keyed
        (session_id, row_index): every row it writes is unreadable by the next
        run, which generates new ids again. Measured on a 6-row stream over 3
        chunks, run twice: 6 LLM calls each time, and responses.db grew to 12
        rows across 6 dead sessions (#150).

        Those writes were not merely wasted. Up to max_pending_chunks chunks
        write the one SQLite file concurrently, which is the contention #147
        papered over with busy_timeout.

        Streaming therefore has no resume, and this makes that honest rather
        than half-implemented: execute_stream_async() and
        execute_stream_pipelined() take no resume_from, so there is no way to
        ask for one.
        """
        if self._is_subpipeline:
            return

        from ondine.adapters.response_cache import SqliteResponseCache

        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        context.response_cache = SqliteResponseCache(checkpoint_dir / "responses.db")

    def _blank_lost_cells(
        self, result: ExecutionResult, output_columns: list[str]
    ) -> None:
        """Materialise every lost row's output as ``None`` (issue #262).

        Three code paths used to leave three different strings in a lost row's
        cell — ``[SKIPPED]`` from the skip policy, ``"null"`` from a failed
        batch response, ``""`` from an empty one — so ``df.isna()`` reported a
        frame full of holes as complete, and no single check found the losses.

        This converges them on ``None``, in one place, keyed off ``errors``
        rather than by matching cell strings. Two reasons for that:

        * **No collision.** A model may legitimately answer ``"null"`` or
          ``""``; only rows Ondine actually recorded as lost are touched, so a
          real answer that happens to look like a marker is never blanked.
        * **Recovery-aware.** After auto-retry a formerly-failed row may hold a
          real value again; a cell is only blanked if it still carries a loss
          marker, so recovered rows keep their answer.

        The authority on *which* rows were lost stays ``errors`` /
        ``is_complete``; the ``None`` in the cell is the visible shadow of that,
        not a second source of truth. Under pandas 3 a text column uses the
        ``str`` dtype, which reads the ``None`` back as ``NaN``; check for a
        lost cell with ``isna()``, never with ``is None``.
        """
        if not result.errors:
            return
        rows = getattr(result.data, "_data", None)
        if rows is None:
            return  # non-standard container — nothing to rewrite in place

        row_count = len(rows)
        for index in {error.row_index for error in result.errors}:
            if not 0 <= index < row_count:
                continue
            row = rows[index]
            for column in output_columns:
                value = row.get(column)
                if value is None or (
                    isinstance(value, str)
                    and (value.strip() == "" or value in _LOST_CELL_MARKERS)
                ):
                    row[column] = None

    def _guard_produced_output(
        self, result: ExecutionResult, output_columns: list[str]
    ) -> None:
        """Raise when a completed run produced nothing usable *and* something
        demonstrably went wrong.

        Two silent-failure modes reach here as an apparent success: every row
        skipped (all cells are the ``[SKIPPED]`` marker) and every cell
        parsed to null/empty (e.g. a provider that returned empty bodies).

        Zero valid output is necessary but NOT sufficient to call a run
        failed. A grounding or validation filter may legitimately blank every
        cell — the pipeline did its job, the data just did not survive the
        filter. Raising there would turn a working feature into an error, so
        the guard also requires positive evidence of failure:

        * rows were skipped or failed outright, or
        * the run consumed zero tokens, meaning the provider never returned
          anything at all.

        The trade is deliberate: a provider that returns well-formed but
        useless output for every row will not trip this. That case is
        indistinguishable from a deliberate filter from here, and it is still
        visible in the skipped/failed counts and the quality report.

        A run over an empty dataset is not a failure and is left alone, as is
        the internal auto-retry pass (see ``_is_internal_retry``).

        Under a checked contract a blank frame is not silent: every row says
        why in its status. A rejected row is the contract doing its job, like
        a filter, so the guard raises only when every row failed, which means
        no row got a usable answer at all.
        """
        if not output_columns or self._is_internal_retry:
            return
        if result.checked:
            snapshot = result.row_ledger
            if (
                snapshot is None
                or not snapshot.rows
                or snapshot.counts.get(RowStatus.FAILED, 0) < len(snapshot.rows)
            ):
                return

        quality = result.validate_output_quality(output_columns)
        if quality.total_rows == 0 or quality.valid_outputs > 0:
            return

        had_row_errors = (
            result.metrics.skipped_rows > 0 or result.metrics.failed_rows > 0
        )
        produced_nothing = result.costs.total_tokens == 0
        if not (had_row_errors or produced_nothing):
            return

        reason = (
            f"{result.metrics.skipped_rows} skipped / "
            f"{result.metrics.failed_rows} failed row(s)"
            if had_row_errors
            else "the provider returned no tokens at all"
        )
        # Lead with what the provider actually said. "Check the model name,
        # credentials, and provider" is all we can offer when it said nothing,
        # and useless advice when it said exactly which of the three is wrong.
        provider_said = result.error_summary()
        cause = (
            f"Provider/stage errors: {provider_said.rstrip('.')}."
            if provider_said
            else "Check the model name, credentials, and provider."
        )
        raise PipelineExecutionError(
            f"Run completed but produced 0 valid outputs across "
            f"{quality.total_rows} row(s): {reason}. {cause} "
            f"({quality.null_outputs} null, "
            f"{quality.empty_outputs} empty/skipped cells across columns "
            f"{output_columns}).",
            errors=result.errors,
        )

    @staticmethod
    def _drop_recovered_losses(
        result: ExecutionResult,
        retried: set[int],
        output_columns: list[str],
        ledger: RowLedger | None,
    ) -> None:
        """Take the rows auto-retry recovered out of an unchecked run's losses.

        ``errors`` and the loss counters were read before the pass ran, so a
        row the skip policy dropped and the pass then answered would still be
        reported lost, and ``_blank_lost_cells`` would treat it as lost. A
        row counts as recovered when the ledger no longer calls it failed and
        one of its output cells holds a real value. The counters are lowered
        by the counter each row was reported in (``reported_loss_counts``),
        so they stay exact past the bounded error list. Under a checked
        contract delivery replaces all of this with the snapshot's view.
        """
        rows = result.to_list()
        recovered = {
            row
            for row in retried
            if row < len(rows)
            and _holds_answer(rows[row], output_columns)
            and (ledger is None or ledger.outcome(row).status is not RowStatus.FAILED)
        }
        if not recovered:
            return
        kept = [error for error in result.errors if error.row_index not in recovered]
        if ledger is not None:
            skipped, failed = ledger.reported_loss_counts(recovered)
        else:
            dropped = [e for e in result.errors if e.row_index in recovered]
            skipped = sum(e.error_type == "skipped" for e in dropped)
            failed = len(dropped) - skipped
        result.errors = kept
        result.metrics.skipped_rows = max(0, result.metrics.skipped_rows - skipped)
        result.metrics.failed_rows = max(0, result.metrics.failed_rows - failed)

    def _auto_retry_failed_rows(
        self,
        result: ExecutionResult,
        original_container: Any,
        *,
        ledger: RowLedger | None = None,
    ) -> ExecutionResult:
        """
        Row-level quality retry (re-executes entire pipeline for failed rows).

        Scope: Output quality validation (null/empty detection across ALL columns)
        Use when: LLM returns null or empty outputs
        Different from: RetryHandler (this retries whole row/pipeline, not just LLM call)

        Algorithm:
        1. Check output quality across ALL output columns
        2. Identify rows with null OR empty values in ANY column
        3. Re-execute pipeline for only failed rows (up to max_retry_attempts)
        4. Merge successful retries back into original result
        5. Repeat until all rows valid or max attempts reached

        Design Decision:
        - Creates NEW pipeline instance for retry (isolation)
        - Uses original preprocessed data (not re-preprocessed)
        - Disables auto_retry on retry pipeline (prevents infinite loop)
        - Uses pure Python iteration (no Pandas dependency internally)

        See Also:
        - RetryHandler: Request-level retry for transient errors
        - ErrorHandler: Policy-based error orchestration
        - docs/architecture/decisions/ADR-006-retry-levels.md

        Args:
            result: Initial execution result
            original_container: Original (preprocessed) input DataContainer
            ledger: The run's row ledger. Each pass's own ledger merges into it
                as a later attempt of the rows it re-ran, so a recovered row's
                status is the recovery. Without a contract the result's
                ``errors`` and counters are left as the first pass reported
                them, as they always were. Under a checked contract the
                ledger also picks the rows to re-run: those whose status is
                failed, never rejected ones.

        Returns:
            ExecutionResult with retried rows merged in
        """
        from ondine.adapters.containers.result_container import ResultContainerImpl

        if original_container is None:
            self.logger.warning("Cannot retry: original data is None")
            return result

        specs = self.specifications
        output_cols = specs.dataset.output_columns

        # Convert original container to list for indexing
        original_rows = original_container.to_list()

        # Under a checked contract the ledger says which rows failed (D-D).
        # Only a failed row (no usable answer) is re-run: a rejected row had
        # an answer that failed a check, and asking again with no feedback is
        # not a repair. Without a contract: the rows the ledger calls failed
        # (a skipped row still holds its [SKIPPED] marker here) and the rows
        # whose output cells are all empty.
        checked = ledger is not None and ledger.policy.checked
        # Unchecked: every row a pass re-ran, to take the recovered ones out
        # of the reported losses afterwards.
        retried: set[int] = set()

        # Budget: every pass shares the run's one cap. Rows asked so far, the
        # first pass's included, give the run's cost per row (_retry_estimate).
        max_budget = specs.processing.max_budget
        rows_asked = len(original_rows)

        # Try up to max_retry_attempts
        for attempt in range(1, specs.processing.max_retry_attempts + 1):
            # Get current result as list of dicts
            result_rows = result.to_list()

            # Find failed row indices (pure Python - no Pandas)
            failed_indices = (
                _failed_rows(ledger, len(result_rows))
                if checked and ledger is not None
                else _unchecked_retry_rows(result_rows, output_cols, ledger)
            )

            if failed_indices and max_budget is not None:
                remaining = Decimal(str(max_budget)) - Decimal(
                    str(result.costs.total_cost)
                )
                affordable = self._affordable_retries(
                    failed_indices,
                    remaining,
                    spent=Decimal(str(result.costs.total_cost)),
                    rows_asked=rows_asked,
                    ledger=ledger,
                )
                if len(affordable) < len(failed_indices):
                    self.logger.warning(
                        f"Retry attempt {attempt}: the budget left "
                        f"(${max(remaining, Decimal('0')):.4f}) pays for "
                        f"{len(affordable)} of {len(failed_indices)} failed rows"
                    )
                failed_indices = affordable

            if not failed_indices:
                break
            retried.update(failed_indices)

            self.logger.info(
                f"Retry attempt {attempt}/{specs.processing.max_retry_attempts}: "
                f"{len(failed_indices)} rows"
            )

            # Extract failed rows from original data
            retry_rows = [original_rows[i] for i in failed_indices]
            rows_asked += len(failed_indices)

            # Convert to DataFrame for pipeline (Pipeline still expects DataFrame input)
            retry_df = pd.DataFrame(retry_rows)

            # A retry pass that recovers nothing is expected: the loop must
            # be free to try again. Only the outer run gets the guard.
            retry_result = self._run_pass(retry_df)
            if ledger is not None:
                # Pass row i is input row failed_indices[i]: result rows are
                # in input order.
                retry_result.merge_ledger_into(
                    ledger, failed_indices, retry=True, step="auto-retry"
                )

            # Merge retry results back (pure Python)
            retry_result_rows = retry_result.to_list()
            for new_idx, original_idx in enumerate(failed_indices):
                for col in output_cols:
                    if new_idx < len(retry_result_rows):
                        result_rows[original_idx][col] = retry_result_rows[new_idx].get(
                            col
                        )

            # Update result with merged data
            result.data = ResultContainerImpl(
                data=result_rows,
                columns=list(result_rows[0].keys()) if result_rows else [],
            )

            # Update costs
            result.costs.total_cost += retry_result.costs.total_cost
            result.costs.total_tokens += retry_result.costs.total_tokens

            # Check quality again
            quality = result.validate_output_quality(output_cols)
            self.logger.info(
                f"After retry {attempt}: "
                f"{quality.valid_outputs}/{quality.total_rows} valid "
                f"({quality.success_rate:.1f}%), "
                f"{quality.null_outputs + quality.empty_outputs} still failed"
            )

            # Continue to next attempt to maximize completeness
            # (Don't stop early - use all attempts to get closest to 100%)

        if not checked and retried:
            self._drop_recovered_losses(result, retried, output_cols, ledger)
        return result

    def _escalation_step(self) -> RepairStep | None:
        """The escalation step ``with_escalation`` set up, its client built."""
        escalation = self.specifications.escalation
        if escalation is None:
            return None
        client = self._components.escalation_client
        if client is None and escalation.llm is not None:
            client = create_llm_client(escalation.llm)
        return RepairStep(
            "escalate", escalation.rounds, client=client, llm=escalation.llm
        )

    def _run_pass(
        self, frame: pd.DataFrame, step: RepairStep | None = None
    ) -> ExecutionResult:
        """Run a later pass of this run over ``frame``'s rows; its ledger unmerged.

        For auto-retry and the repair steps. The pass reads the frame it is
        given (no file, no preprocessing), never retries or repairs on its
        own (the run it belongs to does), writes nothing, and runs uncapped:
        its caller asks only rows the run's remaining budget pays for, and a
        cap inside the pass would stop it halfway, with answers paid for and
        lost.
        """
        specs = self._pass_specs()
        specs.processing.enable_preprocessing = False
        components = self._components
        if step is not None and step.client is not None:
            # The step asks its own model: its client, under its spec.
            specs.llm = step.llm or specs.llm
            components = replace(components, llm_client=step.client)
        pass_pipeline = Pipeline(specs, dataframe=frame, components=components)
        pass_pipeline._is_internal_retry = True
        pass_pipeline._is_subpipeline = True
        return pass_pipeline.execute()

    def _reference_pass(self, frame: pd.DataFrame, plan: _AuditPlan) -> ExecutionResult:
        """Ask an audit's reference model ``frame``'s rows, sharing nothing.

        The run's prompt, preprocessing and knowledge retrieval, so the
        reference sees what the run's model saw; no context store (so no
        evidence priming or grounding), no escalation, no cache, no writer.
        Judged by the run's contract with one re-ask, rejecting what still
        fails, never stopping early. Uncapped: the audit asks only rows its
        cap pays for.
        """
        specs = self._pass_specs()
        specs.escalation = None
        if plan.llm is not None:
            specs.llm = plan.llm
        policy = replace(
            plan.contract.policy,
            on_failure="reject",
            early_stop_fraction=None,
            re_ask=1,
        )
        components = replace(
            self._components,
            llm_client=plan.client,
            context_store=None,
            escalation_client=None,
            output_contract=replace(plan.contract, policy=policy),
        )
        reference_pipeline = Pipeline(specs, dataframe=frame, components=components)
        reference_pipeline._is_subpipeline = True
        return reference_pipeline.execute()

    def _pass_specs(self) -> PipelineSpecifications:
        """This run's specs for a pass over a given frame: no file, cap or output."""
        from ondine.core.specifications import DataSourceType

        specs = self.specifications.model_copy(deep=True)
        specs.dataset.source_type = DataSourceType.DATAFRAME
        specs.dataset.source_path = None
        specs.processing.auto_retry_failed = False
        specs.processing.max_budget = None
        specs.output = None
        return specs

    # ── Provider-batch mode (§5): submit + attach ─────────────────
    #
    # These two methods split the pipeline into the same shared front
    # half (Load → Format → Aggregate) and back half (Disaggregate →
    # Parse → Write) that ``execute()`` runs in one shot, with the
    # ProviderBatchBackend as the middle. ``submit()`` runs the front
    # half + ``backend.submit()`` and returns a RunHandle whose
    # ``provider_job_id`` is durable in the RunRegistry; ``attach()``
    # resumes from that handle, polls/collects the results, and runs the
    # back half. The split is what makes batch mode non-blocking.

    def submit(
        self,
        *,
        registry: RunRegistry | None = None,
    ) -> RunHandle:
        """Run the front half + submit a provider batch job (non-blocking).

        Loads and formats the data, compiles prompts to a provider
        JSONL, uploads it, and kicks off the batch job. Returns a
        :class:`RunHandle` — durable in the ``registry`` — carrying the
        ``provider_job_id`` so :meth:`attach` (in this or another
        process) can later poll and collect the results.

        Only valid when ``processing.execution_mode == 'provider_batch'``;
        live-mode pipelines must use :meth:`execute`.

        Args:
            registry: Where to persist the run. If omitted, a registry
                is created in the default checkpoint directory.

        Returns:
            RunHandle with ``status == SUBMITTED_REMOTE`` and the
            ``provider_job_id`` populated.

        Raises:
            NotImplementedError: An output contract is declared. Provider-batch
                mode has no parse step yet to check answers in (#338).
        """
        declared = self._components.output_contract
        if declared is not None and declared.checked:
            raise NotImplementedError(PROVIDER_BATCH_CONTRACT_MESSAGE)
        if self.specifications.processing.execution_mode != "provider_batch":
            raise ValueError(
                "submit() requires execution_mode='provider_batch'. "
                "Use execute() for live mode."
            )

        registry = registry or RunRegistry(
            Path(self.specifications.processing.checkpoint_dir)
        )
        # Front half: produce PromptBatches exactly as execute() does,
        # but stop before the LLM call.
        prompts = self._run_front_half()
        backend = self._build_batch_backend()
        provider_job_id = backend.submit(prompts)

        run_spec = RunSpec(
            pipeline_id=str(self.id),
            dataset=str(self.specifications.dataset.source_path or "dataframe"),
            spec_snapshot={
                "pipeline_id": str(self.id),
                "execution_mode": "provider_batch",
                "provider": self._provider_label(),
                "model": self.specifications.llm.model,
                "total_prompts": int(sum(len(b.prompts) for b in prompts)),
            },
        )
        handle = registry.create(run_spec)
        # PENDING → RUNNING → SUBMITTED_REMOTE in one logical hop; the
        # intermediate RUNNING is skipped because submit() is the whole
        # front-half run (fast, synchronous), so the externally-visible
        # state jumps straight to "job is with the provider".
        registry.transition(handle.run_id, RunStatus.RUNNING)
        registry.transition(
            handle.run_id,
            RunStatus.SUBMITTED_REMOTE,
            provider_job_id=provider_job_id,
            metrics={
                "total_rows": int(sum(len(b.prompts) for b in prompts)),
                "provider_job_id": provider_job_id,
            },
        )
        return registry.get(handle.run_id)  # type: ignore[return-value]

    @classmethod
    def attach(
        cls,
        run_id: UUID,
        *,
        registry: RunRegistry | None = None,
        checkpoint_dir: str | Path | None = None,
    ) -> RunHandle:
        """Resolve an existing batch run for polling/collection.

        Returns the current :class:`RunHandle` for ``run_id`` so a
        caller (the CLI ``collect`` command, or another process) can
        inspect status and decide whether to drain the results. This
        method does NOT block or collect — pair with a poll loop and
        :meth:`collect_batch` once terminal.

        Args:
            run_id: The run to attach to (must exist in the registry).
            registry: Open registry. If omitted, one is opened in
                ``checkpoint_dir`` (or the default checkpoint dir).
            checkpoint_dir: Used only when ``registry`` is None.
        """
        registry = registry or RunRegistry(
            Path(checkpoint_dir) if checkpoint_dir else Path(".checkpoints")
        )
        handle = registry.get(run_id)
        if handle is None:
            raise KeyError(f"No batch run found for run_id={run_id}")
        return handle

    def _build_batch_backend(self) -> "ProviderBatchBackend":
        """Construct the ProviderBatchBackend from this pipeline's LLMSpec."""
        from ondine.orchestration.backends.provider_batch import (
            ProviderBatchBackend,
        )

        return ProviderBatchBackend(llm_spec=self.specifications.llm)

    def _provider_label(self) -> str:
        provider = self.specifications.llm.provider
        return provider.value if hasattr(provider, "value") else str(provider)

    def _run_front_half(self) -> list:
        """Execute Load → Format → Aggregate and return the PromptBatches.

        Mirrors the first half of ``_execute_stages_with_tracking`` but
        stops before the LLM invocation — exactly the boundary where
        batch mode swaps in the ProviderBatchBackend. Kept separate so
        the working live path in ``execute()`` is untouched.
        """
        specs = self.specifications
        context = ExecutionContext(pipeline_id=self.id)

        loader = DataLoaderStage(self.dataframe)
        df = loader.process(specs.dataset, context)

        formatter = PromptFormatterStage(
            specs.processing.batch_size, use_jinja2=specs.processing.use_jinja2
        )
        batches = formatter.process((df, specs.prompt), context)

        if specs.prompt.batch_size > 1:
            from ondine.strategies.json_batch_strategy import JsonBatchStrategy

            aggregator = BatchAggregatorStage(
                batch_size=specs.prompt.batch_size,
                strategy=JsonBatchStrategy(),
                model=specs.llm.model,
                validate_context_window=False,
            )
            batches = aggregator.process(batches, context)
        return batches


def _build_rate_limiter(processing_spec):
    """Assemble the rate limiter for a pipeline run.

    When ``rate_limit_rpm`` is unset, returns ``None`` — no throttle.

    When ``rate_limit_rpm`` is set but ``rate_limit_redis_url`` is
    not, returns the in-process :class:`RateLimiter` (previous
    default behaviour — byte-identical).

    When both are set, returns a :class:`RedisRateLimiter` whose
    fallback is the in-process limiter at the same rpm, so one
    Redis outage cannot deadlock the pipeline.
    """
    rpm = processing_spec.rate_limit_rpm
    if not rpm:
        return None

    burst = min(20, processing_spec.concurrency)
    local = RateLimiter(rpm, burst_size=burst)

    redis_url = getattr(processing_spec, "rate_limit_redis_url", None)
    if not redis_url:
        return local

    from ondine.utils.redis_rate_limiter import RedisRateLimiter

    return RedisRateLimiter(
        requests_per_minute=rpm,
        redis_url=redis_url,
        scope=processing_spec.rate_limit_scope,
        burst_size=burst,
        fallback=local,
    )


def _bare(model: str) -> str:
    """A model name without its provider prefix, for comparing names."""
    return model.rsplit("/", 1)[-1].lower()

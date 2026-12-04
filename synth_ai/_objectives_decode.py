"""Pure decoders for Core objective endpoints, snapshots, and events (SYN-6108, SYN-6118)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import JsonValue, ValidationError

from ._generated.models import (
    ObjectiveAnswer,
    ObjectiveClaimedPayload,
    ObjectiveMetric,
    ObjectiveMetricState,
    ObjectiveProgressPayload,
    ObjectiveReceipt,
    ObjectiveVerdict,
    RunEvent,
    RunGuidancePriority,
    RunObjective,
    RunOutput,
    RunResult,
    RunSnapshot,
    RunSnapshotObjectivesRead,
)
from ._replay_errors import EPOCH_UNSETTLED_CODE
from ._retry import SETTLEMENT_PENDING_CODE
from .objectives import (
    OBJECTIVE_EVENT_KINDS,
    GuidanceCoverageRecord,
    GuidanceCoverageState,
    MetricMeasurementState,
    ObjectiveAnswerExport,
    ObjectiveAnswerExportState,
    ObjectiveDetail,
    ObjectiveEventRecord,
    ObjectiveMetricMeasurement,
    ObjectiveRevisionEntry,
    ObjectiveSetReview,
    ObjectivesReadStatus,
    RunObjectivesRead,
)

__all__ = [
    "answer_export_from_objective",
    "measurement_from_metric",
    "objective_detail_from_payload",
    "objective_detail_from_snapshot",
    "objectives_read_from_payload",
    "objectives_read_from_snapshot",
    "parse_guidance_coverage",
    "parse_objective_event",
]


def _opt_str(raw: JsonValue) -> str | None:
    return raw if isinstance(raw, str) and raw != "" else None


def _opt_int(raw: JsonValue) -> int | None:
    return raw if isinstance(raw, int) and not isinstance(raw, bool) else None


def _opt_bool(raw: JsonValue) -> bool | None:
    return raw if isinstance(raw, bool) else None


def _str_list(raw: JsonValue) -> list[str]:
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, str)]


def _parse_priority(raw: JsonValue) -> RunGuidancePriority | None:
    if not isinstance(raw, str):
        return None
    try:
        return RunGuidancePriority(raw)
    except ValueError:
        return None


def _parse_coverage_state(raw: JsonValue) -> GuidanceCoverageState | str:
    if not isinstance(raw, str) or raw == "":
        return GuidanceCoverageState.UNCOVERED
    try:
        return GuidanceCoverageState(raw)
    except ValueError:
        return raw


def _parse_export_state(raw: JsonValue) -> ObjectiveAnswerExportState:
    if not isinstance(raw, str):
        return ObjectiveAnswerExportState.UNAVAILABLE
    try:
        return ObjectiveAnswerExportState(raw)
    except ValueError:
        return ObjectiveAnswerExportState.UNAVAILABLE


def _decode_receipts(raw: JsonValue) -> list[ObjectiveReceipt]:
    if not isinstance(raw, list):
        return []
    out: list[ObjectiveReceipt] = []
    for item in raw:
        if isinstance(item, Mapping):
            try:
                out.append(ObjectiveReceipt.model_validate(item, strict=True))
            except ValidationError:
                continue
    return out


def _decode_review(raw: JsonValue) -> ObjectiveSetReview | None:
    if not isinstance(raw, Mapping):
        return None
    accepted = _opt_bool(raw.get("accepted"))
    reason = raw.get("reason")
    revision = _opt_int(raw.get("revision"))
    by = _opt_str(raw.get("by"))
    if accepted is None or not isinstance(reason, str) or revision is None or by is None:
        return None
    return ObjectiveSetReview(accepted=accepted, reason=reason, revision=revision, by=by)


def measurement_from_metric(
    metric: ObjectiveMetric | None,
    metric_state: ObjectiveMetricState | None,
    *,
    stale: bool = False,
    unavailable_reason: str | None = None,
) -> ObjectiveMetricMeasurement | None:
    """Build a metric measurement without ever coalescing missing/unsampled values to zero."""
    if metric is None:
        return None
    if metric_state is None:
        return ObjectiveMetricMeasurement(
            name=metric.name,
            direction=metric.direction,
            target=float(metric.target),
            source=metric.source,
            state=MetricMeasurementState.UNAVAILABLE,
            current=None,
            best=None,
            samples=None,
            met=None,
            percent=None,
            unavailable_reason=unavailable_reason or "metric_state_unavailable",
        )
    has_sample = metric_state.samples > 0 and (
        metric_state.current is not None or metric_state.best is not None
    )
    if stale:
        state = MetricMeasurementState.STALE
    elif has_sample:
        state = MetricMeasurementState.MEASURED
    elif metric_state.samples == 0 and metric_state.current is None and metric_state.best is None:
        state = MetricMeasurementState.UNSAMPLED
    else:
        state = MetricMeasurementState.UNAVAILABLE
    return ObjectiveMetricMeasurement(
        name=metric.name,
        direction=metric.direction,
        target=float(metric.target),
        source=metric.source,
        state=state,
        current=None if metric_state.current is None else float(metric_state.current),
        best=None if metric_state.best is None else float(metric_state.best),
        samples=metric_state.samples,
        met=metric_state.met if has_sample else None,
        percent=metric_state.percent if has_sample else None,
        best_rollout_id=metric_state.best_rollout_id,
        best_policy_sha256=metric_state.best_policy_sha256,
        best_receipt=metric_state.best_receipt,
        unavailable_reason=unavailable_reason
        if state is MetricMeasurementState.UNAVAILABLE
        else None,
    )


def parse_guidance_coverage(raw: JsonValue) -> list[GuidanceCoverageRecord]:
    """Decode run guidance coverage items from list or map wire representations."""
    items: list[GuidanceCoverageRecord] = []
    if isinstance(raw, Mapping):
        for guidance_id, entry in sorted(raw.items()):
            if isinstance(entry, Mapping):
                items.append(_decode_coverage_entry(guidance_id, entry))
        return items
    if isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, Mapping):
                continue
            gid = _opt_str(entry.get("guidance_id")) or _opt_str(entry.get("id"))
            if gid is not None:
                items.append(_decode_coverage_entry(gid, entry))
    return items


def _decode_coverage_entry(
    guidance_id: str, entry: Mapping[str, JsonValue]
) -> GuidanceCoverageRecord:
    raw_objectives = entry.get("objective_ids")
    if not isinstance(raw_objectives, list):
        raw_objectives = entry.get("objectives")
    raw_ws = entry.get("waiver_status")
    waiver_status: Literal["pending", "approved"] | None = (
        "pending" if raw_ws == "pending" else "approved" if raw_ws == "approved" else None
    )
    waiver_approved = _opt_bool(entry.get("waiver_approved"))
    if waiver_approved is None and waiver_status is not None:
        waiver_approved = waiver_status == "approved"
    waiver_approved_by = _opt_str(entry.get("waiver_approved_by")) or _opt_str(
        entry.get("approved_by")
    )
    return GuidanceCoverageRecord(
        guidance_id=guidance_id,
        priority=_parse_priority(entry.get("priority")),
        state=_parse_coverage_state(entry.get("state") or entry.get("status")),
        objective_ids=_str_list(raw_objectives),
        by=_opt_str(entry.get("by")),
        reason=_opt_str(entry.get("reason")),
        waiver_status=waiver_status,
        waiver_approved=waiver_approved,
        waiver_approved_by=waiver_approved_by,
        waiver_reason=_opt_str(entry.get("waiver_reason")),
        approved_by=waiver_approved_by,
    )


def _decode_revision(raw: JsonValue) -> ObjectiveRevisionEntry | None:
    if not isinstance(raw, Mapping):
        return None
    revision = _opt_int(raw.get("revision"))
    event_kind = _opt_str(raw.get("event_kind")) or _opt_str(raw.get("kind"))
    if revision is None or event_kind is None:
        return None
    return ObjectiveRevisionEntry(
        revision=revision,
        event_kind=event_kind,
        objective_id=_opt_str(raw.get("objective_id")),
        actor_id=_opt_str(raw.get("actor_id")) or _opt_str(raw.get("by")),
        observed_at=_opt_str(raw.get("observed_at")),
        observed_at_ms=_opt_int(raw.get("observed_at_ms")),
        definition_revision=_opt_int(raw.get("definition_revision")),
        summary=_opt_str(raw.get("summary")) or _opt_str(raw.get("reason")),
        state_digest=_opt_str(raw.get("state_digest")),
    )


def _decode_answer_export(objective_id: str, raw: JsonValue) -> ObjectiveAnswerExport | None:
    if raw is None or not isinstance(raw, Mapping):
        return None
    if "export_state" in raw or ("text" in raw and "state" not in raw):
        export_raw = raw.get("export")
        export_map = export_raw if isinstance(export_raw, Mapping) else {}
        return ObjectiveAnswerExport(
            objective_id=objective_id,
            state=_parse_export_state(raw.get("export_state")),
            definition_revision=_opt_int(export_map.get("definition_revision"))
            or _opt_int(raw.get("definition_revision")),
            answer_revision=_opt_int(export_map.get("answer_revision"))
            or _opt_int(raw.get("revision")),
            artifact_id=_opt_str(export_map.get("artifact_id")),
            output_id=_opt_str(export_map.get("output_id")),
            revision_id=_opt_str(export_map.get("revision_id")),
            digest_sha256=_opt_str(export_map.get("digest_sha256")),
            filename=_opt_str(export_map.get("filename")),
            by=_opt_str(raw.get("by")),
            sources=_decode_receipts(raw.get("sources")),
            answer_text=_opt_str(raw.get("text")),
            reason=_opt_str(raw.get("reason")),
        )
    decoded_answer: ObjectiveAnswer | None = None
    raw_answer = raw.get("answer")
    if isinstance(raw_answer, Mapping):
        try:
            decoded_answer = ObjectiveAnswer.model_validate(raw_answer, strict=True)
        except ValidationError:
            decoded_answer = None
    answer_text = _opt_str(raw.get("answer_text"))
    if answer_text is None and decoded_answer is not None:
        answer_text = decoded_answer.answer.text
    reference = raw.get("reference")
    ref_map = reference if isinstance(reference, Mapping) else {}
    return ObjectiveAnswerExport(
        objective_id=_opt_str(raw.get("objective_id")) or objective_id,
        state=_parse_export_state(raw.get("state") or raw.get("status")),
        definition_revision=_opt_int(raw.get("definition_revision")),
        answer_revision=_opt_int(raw.get("answer_revision")),
        artifact_id=_opt_str(raw.get("artifact_id")),
        output_id=_opt_str(raw.get("output_id")),
        revision_id=_opt_str(raw.get("revision_id")) or _opt_str(ref_map.get("revision_id")),
        digest_sha256=(
            _opt_str(raw.get("digest_sha256"))
            or _opt_str(raw.get("answer_digest"))
            or _opt_str(ref_map.get("digest_sha256"))
        ),
        filename=_opt_str(raw.get("filename")),
        by=_opt_str(raw.get("by")),
        sources=_decode_receipts(raw.get("sources")),
        answer=decoded_answer,
        answer_text=answer_text,
        reason=_opt_str(raw.get("reason")),
    )


def _priority_for_objective(
    objective_id: str, coverage: Sequence[GuidanceCoverageRecord]
) -> RunGuidancePriority | None:
    order = {
        RunGuidancePriority.MUST: 3,
        RunGuidancePriority.SHOULD: 2,
        RunGuidancePriority.NICE: 1,
    }
    best: RunGuidancePriority | None = None
    for item in coverage:
        if (
            objective_id in item.objective_ids
            and item.priority is not None
            and (best is None or order[item.priority] > order[best])
        ):
            best = item.priority
    return best


def _apply_revision_staleness(
    definition_revision: int | None, answer_export: ObjectiveAnswerExport | None
) -> ObjectiveAnswerExport | None:
    if answer_export is None or answer_export.state is ObjectiveAnswerExportState.ABSENT:
        return answer_export
    if (
        definition_revision is not None
        and answer_export.definition_revision is not None
        and answer_export.definition_revision != definition_revision
        and answer_export.state is not ObjectiveAnswerExportState.SUPERSEDED
    ):
        return ObjectiveAnswerExport(
            objective_id=answer_export.objective_id,
            state=ObjectiveAnswerExportState.SUPERSEDED,
            definition_revision=answer_export.definition_revision,
            answer_revision=answer_export.answer_revision,
            artifact_id=answer_export.artifact_id,
            output_id=answer_export.output_id,
            revision_id=answer_export.revision_id,
            digest_sha256=answer_export.digest_sha256,
            filename=answer_export.filename,
            by=answer_export.by,
            sources=list(answer_export.sources),
            answer=answer_export.answer,
            answer_text=answer_export.answer_text,
            reason=answer_export.reason,
        )
    return answer_export


def _is_stale_export(
    definition_revision: int | None, answer_export: ObjectiveAnswerExport | None
) -> bool:
    if answer_export is None:
        return False
    return answer_export.state is ObjectiveAnswerExportState.SUPERSEDED or (
        definition_revision is not None
        and answer_export.definition_revision is not None
        and answer_export.definition_revision != definition_revision
    )


def objective_detail_from_snapshot(
    objective: RunObjective,
    *,
    guidance_coverage: Sequence[GuidanceCoverageRecord] = (),
    answer_export: ObjectiveAnswerExport | None = None,
    revisions: Sequence[ObjectiveRevisionEntry] = (),
) -> ObjectiveDetail:
    """Convert a RunSnapshot RunObjective into a full ObjectiveDetail record."""
    extra = objective.model_extra or {}
    definition_revision = _opt_int(extra.get("definition_revision"))
    raw_export = extra.get("answer_export")
    if raw_export is None:
        raw_export = extra.get("answer")
    resolved_export = _apply_revision_staleness(
        definition_revision, answer_export or _decode_answer_export(objective.id, raw_export)
    )
    raw_revisions = extra.get("revisions")
    parsed_revisions = list(revisions)
    if not parsed_revisions and isinstance(raw_revisions, list):
        parsed_revisions = [r for item in raw_revisions if (r := _decode_revision(item))]
    priority = _parse_priority(extra.get("guidance_priority")) or _priority_for_objective(
        objective.id, guidance_coverage
    )
    return ObjectiveDetail(
        id=objective.id,
        kind=objective.kind,
        title=objective.title,
        statement=objective.statement,
        required=objective.required,
        criteria=list(objective.criteria),
        state=objective.state,
        definition_revision=definition_revision,
        evidence_requirements=_str_list(extra.get("evidence_requirements")),
        deliverable_requirements=_str_list(extra.get("deliverable_requirements")),
        derived_from=_str_list(extra.get("derived_from")),
        coverage_guidance_ids=_str_list(extra.get("coverage_guidance_ids")),
        guidance_priority=priority,
        not_applicable_reason=_opt_str(extra.get("not_applicable_reason")),
        metric=objective.metric,
        metric_state=objective.metric_state,
        metric_measurement=measurement_from_metric(
            objective.metric,
            objective.metric_state,
            stale=_is_stale_export(definition_revision, resolved_export),
        ),
        claims=list(objective.claims),
        verdict=objective.verdict,
        answer_export=resolved_export,
        revisions=parsed_revisions,
        read_source="run_snapshot",
    )


def objective_detail_from_payload(
    payload: Mapping[str, JsonValue],
    *,
    guidance_coverage: Sequence[GuidanceCoverageRecord] = (),
    read_source: Literal["detail_endpoint", "list_endpoint"] = "detail_endpoint",
) -> ObjectiveDetail:
    """Decode one objective from Core's dedicated objectives endpoint payload."""
    source = payload.get("objective")
    record = source if isinstance(source, Mapping) else payload
    base = RunObjective.model_validate(record, strict=True)
    raw_revisions = record.get("revisions")
    if not isinstance(raw_revisions, list):
        raw_revisions = payload.get("history")
    if not isinstance(raw_revisions, list):
        raw_revisions = payload.get("revisions")
    revisions = (
        [r for item in raw_revisions if (r := _decode_revision(item))]
        if isinstance(raw_revisions, list)
        else []
    )
    verdict_history: list[ObjectiveVerdict] = []
    raw_vh = payload.get("verdict_history")
    if isinstance(raw_vh, list):
        for item in raw_vh:
            if isinstance(item, Mapping):
                try:
                    verdict_history.append(ObjectiveVerdict.model_validate(item, strict=True))
                except ValidationError:
                    continue
    raw_export = record.get("answer_export")
    if raw_export is None:
        raw_export = record.get("answer")
    if raw_export is None:
        raw_export = payload.get("answer_export")
    definition_revision = _opt_int(record.get("definition_revision"))
    answer_export = _apply_revision_staleness(
        definition_revision, _decode_answer_export(base.id, raw_export)
    )
    priority = _parse_priority(record.get("guidance_priority")) or _priority_for_objective(
        base.id, guidance_coverage
    )
    raw_hist_avail = payload.get("history_availability")
    hist_avail: Literal["available", "empty", "unavailable"] | None = (
        "available"
        if raw_hist_avail == "available"
        else "empty"
        if raw_hist_avail == "empty"
        else "unavailable"
        if raw_hist_avail == "unavailable"
        else None
    )
    return ObjectiveDetail(
        id=base.id,
        kind=base.kind,
        title=base.title,
        statement=base.statement,
        required=base.required,
        criteria=list(base.criteria),
        state=base.state,
        definition_revision=definition_revision,
        evidence_requirements=_str_list(record.get("evidence_requirements")),
        deliverable_requirements=_str_list(record.get("deliverable_requirements")),
        derived_from=_str_list(record.get("derived_from")),
        coverage_guidance_ids=_str_list(record.get("coverage_guidance_ids")),
        guidance_priority=priority,
        not_applicable_reason=_opt_str(record.get("not_applicable_reason")),
        metric=base.metric,
        metric_state=base.metric_state,
        metric_measurement=measurement_from_metric(
            base.metric,
            base.metric_state,
            stale=_is_stale_export(definition_revision, answer_export),
        ),
        claims=list(base.claims),
        verdict=base.verdict,
        verdict_history=verdict_history,
        answer_export=answer_export,
        revisions=revisions,
        history_availability=hist_avail,
        history_truncated=_opt_bool(payload.get("history_truncated")),
        read_source=read_source,
    )


def objectives_read_from_snapshot(
    snapshot: RunSnapshot,
    *,
    outputs: Sequence[RunOutput] = (),
    result: RunResult | None = None,
) -> RunObjectivesRead:
    """Project a typed RunObjectivesRead from a RunSnapshot (and optional outputs/result)."""
    coverage = parse_guidance_coverage(snapshot.guidance_coverage)
    if snapshot.objectives_read is RunSnapshotObjectivesRead.PENDING:
        # The run read succeeded but Orchestra refused the ledger read before reading:
        # `objectives` is empty and is not the run's answer.
        return RunObjectivesRead(
            run_id=snapshot.run_id,
            read_status=ObjectivesReadStatus.PENDING,
            unavailable_reason=SETTLEMENT_PENDING_CODE,
            retry_after_ms=snapshot.objectives_retry_after_ms,
            objectives=[],
            guidance_coverage=coverage,
            read_source="run_snapshot",
        )
    if snapshot.objectives_read is RunSnapshotObjectivesRead.UNSETTLED:
        # Final: no known replay epoch reproduces the run; `objectives` is not its answer.
        return RunObjectivesRead(
            run_id=snapshot.run_id,
            read_status=ObjectivesReadStatus.UNSETTLED,
            unavailable_reason=EPOCH_UNSETTLED_CODE,
            objectives=[],
            guidance_coverage=coverage,
            read_source="run_snapshot",
        )
    if snapshot.objectives_read is RunSnapshotObjectivesRead.UNAVAILABLE:
        return RunObjectivesRead(
            run_id=snapshot.run_id,
            read_status=ObjectivesReadStatus.UNAVAILABLE,
            unavailable_reason="objectives_read_unavailable",
            objectives=[],
            guidance_coverage=coverage,
            read_source="run_snapshot",
        )
    if snapshot.objectives is None:
        return RunObjectivesRead(
            run_id=snapshot.run_id,
            read_status=ObjectivesReadStatus.MISSING,
            unavailable_reason="objectives_field_absent",
            objectives=[],
            guidance_coverage=coverage,
            read_source="run_snapshot",
        )
    exports_by_id: dict[str, ObjectiveAnswerExport] = {}
    if result is not None and result.objective_answer is not None:
        ans = result.objective_answer
        out = result.answer_output
        ref = out.reference if out is not None and out.reference is not None else {}
        exports_by_id[ans.objective_id] = ObjectiveAnswerExport(
            objective_id=ans.objective_id,
            state=ObjectiveAnswerExportState.AVAILABLE,
            definition_revision=ans.definition_revision,
            answer_revision=ans.answer.revision,
            output_id=out.output_id if out is not None else None,
            revision_id=ref.get("revision_id"),
            digest_sha256=ref.get("digest_sha256"),
            filename=out.filename if out is not None else None,
            answer=ans,
            answer_text=ans.answer.text,
        )
    for out in outputs:
        if (
            out.filename
            and out.filename.startswith("objective-")
            and out.filename.endswith(".json")
        ):
            oid = out.filename.removeprefix("objective-").removesuffix(".json")
            if oid and oid not in exports_by_id:
                ref = out.reference or {}
                exports_by_id[oid] = ObjectiveAnswerExport(
                    objective_id=oid,
                    state=ObjectiveAnswerExportState.AVAILABLE
                    if out.state == "available"
                    else ObjectiveAnswerExportState.PENDING,
                    output_id=out.output_id,
                    revision_id=ref.get("revision_id"),
                    digest_sha256=ref.get("digest_sha256"),
                    filename=out.filename,
                )
    details = [
        objective_detail_from_snapshot(
            item, guidance_coverage=coverage, answer_export=exports_by_id.get(item.id)
        )
        for item in snapshot.objectives
    ]
    return RunObjectivesRead(
        run_id=snapshot.run_id,
        read_status=ObjectivesReadStatus.OK,
        objectives=details,
        guidance_coverage=coverage,
        read_source="run_snapshot",
    )


def objectives_read_from_payload(
    run_id: str, payload: Mapping[str, JsonValue]
) -> RunObjectivesRead:
    """Decode GET /v1/runs/{run_id}/objectives payload into RunObjectivesRead."""
    coverage = parse_guidance_coverage(payload.get("guidance_coverage"))
    review = _decode_review(payload.get("review"))
    raw_status = (
        _opt_str(payload.get("objectives_read"))
        or _opt_str(payload.get("read_status"))
        or _opt_str(payload.get("availability"))
    )
    if raw_status == "pending":
        return RunObjectivesRead(
            run_id=_opt_str(payload.get("run_id")) or run_id,
            read_status=ObjectivesReadStatus.PENDING,
            unavailable_reason=SETTLEMENT_PENDING_CODE,
            retry_after_ms=_opt_int(payload.get("objectives_retry_after_ms")),
            objectives=[],
            guidance_coverage=coverage,
            read_source="objectives_endpoint",
        )
    if raw_status == "unsettled":
        return RunObjectivesRead(
            run_id=_opt_str(payload.get("run_id")) or run_id,
            read_status=ObjectivesReadStatus.UNSETTLED,
            unavailable_reason=EPOCH_UNSETTLED_CODE,
            objectives=[],
            guidance_coverage=coverage,
            read_source="objectives_endpoint",
        )
    if raw_status == "unavailable":
        return RunObjectivesRead(
            run_id=_opt_str(payload.get("run_id")) or run_id,
            read_status=ObjectivesReadStatus.UNAVAILABLE,
            unavailable_reason=_opt_str(payload.get("unavailable_reason"))
            or _opt_str(payload.get("reason"))
            or "objectives_unavailable",
            revision=_opt_int(payload.get("revision")),
            review=review,
            objectives=[],
            guidance_coverage=coverage,
            read_source="objectives_endpoint",
        )
    if raw_status == "missing":
        return RunObjectivesRead(
            run_id=_opt_str(payload.get("run_id")) or run_id,
            read_status=ObjectivesReadStatus.MISSING,
            unavailable_reason=_opt_str(payload.get("unavailable_reason"))
            or _opt_str(payload.get("reason")),
            revision=_opt_int(payload.get("revision")),
            review=review,
            objectives=[],
            guidance_coverage=coverage,
            read_source="objectives_endpoint",
        )
    raw_items = payload.get("objectives")
    if raw_items is None:
        raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        return RunObjectivesRead(
            run_id=_opt_str(payload.get("run_id")) or run_id,
            read_status=ObjectivesReadStatus.MISSING,
            unavailable_reason="objectives_list_absent",
            revision=_opt_int(payload.get("revision")),
            review=review,
            objectives=[],
            guidance_coverage=coverage,
            read_source="objectives_endpoint",
        )
    items = [
        objective_detail_from_payload(item, guidance_coverage=coverage, read_source="list_endpoint")
        for item in raw_items
        if isinstance(item, Mapping)
    ]
    return RunObjectivesRead(
        run_id=_opt_str(payload.get("run_id")) or run_id,
        read_status=ObjectivesReadStatus.OK,
        revision=_opt_int(payload.get("revision")),
        review=review,
        objectives=items,
        guidance_coverage=coverage,
        read_source="objectives_endpoint",
    )


def answer_export_from_objective(detail: ObjectiveDetail) -> ObjectiveAnswerExport:
    """Return the objective's answer export record, keeping absent distinct from pending."""
    if detail.answer_export is not None:
        return detail.answer_export
    return ObjectiveAnswerExport(
        objective_id=detail.id,
        state=ObjectiveAnswerExportState.ABSENT,
        definition_revision=detail.definition_revision,
    )


def parse_objective_event(
    event: RunEvent | Mapping[str, JsonValue],
) -> ObjectiveEventRecord | None:
    """Parse old and new objective/guidance event payloads into one typed record."""
    if isinstance(event, RunEvent):
        if event.kind not in OBJECTIVE_EVENT_KINDS and not event.kind.startswith("objective."):
            return None
        progress = event.payload if isinstance(event.payload, ObjectiveProgressPayload) else None
        claimed = event.payload if isinstance(event.payload, ObjectiveClaimedPayload) else None
        payload_dict = (
            event.payload.model_dump(mode="json", exclude_unset=True)
            if event.payload is not None
            else None
        )
        objective_id = (
            progress.objective_id
            if progress is not None
            else claimed.objective_id
            if claimed is not None
            else _opt_str(payload_dict.get("objective_id"))
            if isinstance(payload_dict, Mapping)
            else None
        )
        return ObjectiveEventRecord(
            event_id=event.event_id,
            run_id=event.run_id,
            sequence=event.sequence,
            kind=event.kind,
            observed_at=event.observed_at,
            objective_id=objective_id,
            progress=progress,
            claimed=claimed,
            payload=payload_dict,
        )
    kind = _opt_str(event.get("kind"))
    if kind is None or (kind not in OBJECTIVE_EVENT_KINDS and not kind.startswith("objective.")):
        return None
    event_id = _opt_str(event.get("event_id"))
    run_id = _opt_str(event.get("run_id"))
    sequence = _opt_int(event.get("sequence"))
    if event_id is None or run_id is None or sequence is None:
        return None
    raw_payload = event.get("payload")
    payload_map = dict(raw_payload) if isinstance(raw_payload, Mapping) else None
    progress: ObjectiveProgressPayload | None = None
    claimed: ObjectiveClaimedPayload | None = None
    if payload_map is not None:
        if kind == "objective.progress":
            try:
                progress = ObjectiveProgressPayload.model_validate(payload_map, strict=True)
            except ValidationError:
                progress = None
        elif kind == "objective.claimed":
            try:
                claimed = ObjectiveClaimedPayload.model_validate(payload_map, strict=True)
            except ValidationError:
                claimed = None
    return ObjectiveEventRecord(
        event_id=event_id,
        run_id=run_id,
        sequence=sequence,
        kind=kind,
        observed_at=_opt_str(event.get("observed_at")),
        objective_id=_opt_str(payload_map.get("objective_id")) if payload_map is not None else None,
        guidance_id=_opt_str(payload_map.get("guidance_id")) if payload_map is not None else None,
        progress=progress,
        claimed=claimed,
        payload=payload_map,
    )

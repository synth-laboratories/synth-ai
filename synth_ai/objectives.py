"""Typed models for run objectives, guidance coverage, verdicts, and answers (SYN-6118)."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import Field, JsonValue

from ._generated.models import (
    ObjectiveAnswer,
    ObjectiveAnswerAnswer,
    ObjectiveClaim,
    ObjectiveClaimedPayload,
    ObjectiveMetric,
    ObjectiveMetricState,
    ObjectiveProgressPayload,
    ObjectiveReceipt,
    ObjectiveVerdict,
    RunGuidance,
    RunGuidanceKind,
    RunGuidanceMetric,
    RunGuidanceMetricDirection,
    RunGuidanceMetricSource,
    RunGuidancePriority,
    RunObjective,
    RunObjectiveState,
    RunSnapshotObjectivesRead,
)
from ._wire import WireModel

OBJECTIVE_EVENT_KINDS: frozenset[str] = frozenset(
    {
        "objective.progress",
        "objective.claimed",
        "objective.created",
        "objective.revised",
        "objective.revision_approved",
        "objective.not_applicable",
        "objective.answered",
        "objective.answer_written",
        "objective.answer_exported",
        "objective.verified",
        "objective.rejected",
        "objective.partial",
        "objective.verdict_recorded",
        "objective.review_recorded",
        "guidance.covered",
        "guidance.declined",
    }
)


class ObjectiveKind(StrEnum):
    """Canonical objective classes: open-ended question (OEQ) and empirical outcome (DEO)."""

    OEQ = "oeq"
    DEO = "deo"


class ObjectivesReadStatus(StrEnum):
    """Distinguishes an authoritative empty objective set from unavailable or absent reads."""

    OK = "ok"
    UNAVAILABLE = "unavailable"
    MISSING = "missing"
    # Orchestra is still settling the run's replay history (run_replay_settlement_pending):
    # nothing was read yet; read again after `RunObjectivesRead.retry_after_ms`.
    PENDING = "pending"
    # No replay epoch the current code knows reproduces the run's stored history
    # (run_replay_epoch_unsettled). Final: rereading answers the same.
    UNSETTLED = "unsettled"


class GuidanceCoverageState(StrEnum):
    """Lifecycle disposition of one customer guidance item."""

    COVERED = "covered"
    DECLINED = "declined"
    UNCOVERED = "uncovered"
    WAIVED = "waived"


class ObjectiveAnswerExportState(StrEnum):
    """Availability state of an objective's exported answer artifact."""

    PENDING = "pending"
    AVAILABLE = "available"
    SUPERSEDED = "superseded"
    ABSENT = "absent"
    UNAVAILABLE = "unavailable"


class MetricMeasurementState(StrEnum):
    """Explicit measurement status keeping missing/unsampled distinct from measured 0.0."""

    MEASURED = "measured"
    UNSAMPLED = "unsampled"
    UNAVAILABLE = "unavailable"
    STALE = "stale"


class GuidanceCoverageRecord(WireModel):
    """Coverage record linking a launch guidance item to objective IDs or a decline/waiver."""

    guidance_id: str
    priority: RunGuidancePriority | None = None
    state: GuidanceCoverageState | str
    objective_ids: list[str] = Field(default_factory=list)
    by: str | None = None
    reason: str | None = None
    waiver_status: Literal["pending", "approved"] | None = None
    waiver_approved: bool | None = None
    waiver_approved_by: str | None = None
    waiver_reason: str | None = None
    approved_by: str | None = None


class ObjectiveSetReview(WireModel):
    """Independent reviewer assessment of the run's objective set."""

    accepted: bool
    reason: str
    revision: int
    by: str


class ObjectiveRevisionEntry(WireModel):
    """One bounded revision/lifecycle history entry from the retained objective ledger."""

    revision: int
    event_kind: str
    objective_id: str | None = None
    actor_id: str | None = None
    observed_at: str | None = None
    observed_at_ms: int | None = None
    definition_revision: int | None = None
    summary: str | None = None
    state_digest: str | None = None


class ObjectiveAnswerExport(WireModel):
    """Answer export state, pinned output reference, and decoded objective answer when available."""

    objective_id: str
    state: ObjectiveAnswerExportState
    definition_revision: int | None = None
    answer_revision: int | None = None
    artifact_id: str | None = None
    output_id: str | None = None
    revision_id: str | None = None
    digest_sha256: str | None = None
    filename: str | None = None
    by: str | None = None
    sources: list[ObjectiveReceipt] = Field(default_factory=list)
    answer: ObjectiveAnswer | None = None
    answer_text: str | None = None
    reason: str | None = None


class ObjectiveMetricMeasurement(WireModel):
    """Typed metric measurement preserving None/unavailable distinct from measured 0.0."""

    name: str
    direction: str
    target: float | None = None
    source: str
    state: MetricMeasurementState
    current: float | None = None
    best: float | None = None
    samples: int | None = None
    met: bool | None = None
    percent: int | None = None
    best_rollout_id: str | None = None
    best_policy_sha256: str | None = None
    best_receipt: ObjectiveReceipt | None = None
    unavailable_reason: str | None = None


class ObjectiveDetail(WireModel):
    """Complete public read of one run objective across snapshot and detail endpoints."""

    id: str
    kind: str
    title: str
    statement: str
    required: bool
    criteria: list[str] = Field(default_factory=list)
    state: RunObjectiveState | str
    definition_revision: int | None = None
    evidence_requirements: list[str] = Field(default_factory=list)
    deliverable_requirements: list[str] = Field(default_factory=list)
    derived_from: list[str] = Field(default_factory=list)
    coverage_guidance_ids: list[str] = Field(default_factory=list)
    guidance_priority: RunGuidancePriority | None = None
    not_applicable_reason: str | None = None
    metric: ObjectiveMetric | None = None
    metric_state: ObjectiveMetricState | None = None
    metric_measurement: ObjectiveMetricMeasurement | None = None
    claims: list[ObjectiveClaim] = Field(default_factory=list)
    verdict: ObjectiveVerdict | None = None
    verdict_history: list[ObjectiveVerdict] = Field(default_factory=list)
    answer_export: ObjectiveAnswerExport | None = None
    revisions: list[ObjectiveRevisionEntry] = Field(default_factory=list)
    history_availability: Literal["available", "empty", "unavailable"] | None = None
    history_truncated: bool | None = None
    read_source: Literal["detail_endpoint", "list_endpoint", "run_snapshot"]


class RunObjectivesRead(WireModel):
    """Typed read of a run's objectives and guidance coverage."""

    run_id: str
    read_status: ObjectivesReadStatus
    unavailable_reason: str | None = None
    retry_after_ms: int | None = None
    """Core's retry advice; set only when `read_status` is PENDING."""
    revision: int | None = None
    review: ObjectiveSetReview | None = None
    objectives: list[ObjectiveDetail] = Field(default_factory=list)
    guidance_coverage: list[GuidanceCoverageRecord] = Field(default_factory=list)
    read_source: Literal["objectives_endpoint", "run_snapshot"]


class ObjectiveEventRecord(WireModel):
    """Normalized objective lifecycle or progress event supporting old and new wire payloads."""

    event_id: str
    run_id: str
    sequence: int
    kind: str
    observed_at: str | None = None
    objective_id: str | None = None
    guidance_id: str | None = None
    progress: ObjectiveProgressPayload | None = None
    claimed: ObjectiveClaimedPayload | None = None
    payload: dict[str, JsonValue] | None = None


from ._objectives_decode import (  # noqa: E402
    answer_export_from_objective,
    measurement_from_metric,
    objective_detail_from_payload,
    objective_detail_from_snapshot,
    objectives_read_from_payload,
    objectives_read_from_snapshot,
    parse_guidance_coverage,
    parse_objective_event,
)

__all__ = [
    "OBJECTIVE_EVENT_KINDS",
    "GuidanceCoverageRecord",
    "GuidanceCoverageState",
    "MetricMeasurementState",
    "ObjectiveAnswer",
    "ObjectiveAnswerAnswer",
    "ObjectiveAnswerExport",
    "ObjectiveAnswerExportState",
    "ObjectiveClaim",
    "ObjectiveClaimedPayload",
    "ObjectiveDetail",
    "ObjectiveEventRecord",
    "ObjectiveKind",
    "ObjectiveMetric",
    "ObjectiveMetricMeasurement",
    "ObjectiveMetricState",
    "ObjectiveProgressPayload",
    "ObjectiveReceipt",
    "ObjectiveRevisionEntry",
    "ObjectiveSetReview",
    "ObjectiveVerdict",
    "ObjectivesReadStatus",
    "RunGuidance",
    "RunGuidanceKind",
    "RunGuidanceMetric",
    "RunGuidanceMetricDirection",
    "RunGuidanceMetricSource",
    "RunGuidancePriority",
    "RunObjective",
    "RunObjectiveState",
    "RunObjectivesRead",
    "RunSnapshotObjectivesRead",
    "answer_export_from_objective",
    "measurement_from_metric",
    "objective_detail_from_payload",
    "objective_detail_from_snapshot",
    "objectives_read_from_payload",
    "objectives_read_from_snapshot",
    "parse_guidance_coverage",
    "parse_objective_event",
]

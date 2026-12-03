"""Human-readable CLI rendering for run objectives, guidance coverage, and answers (SYN-6118)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._cli_table import facts, table
from ._generated.models import RunSnapshotObjectivesRead
from .errors import RunReplayEpochUnsettledError, SwarmsAPIError
from .objectives import (
    MetricMeasurementState,
    ObjectiveAnswerExport,
    ObjectiveDetail,
    ObjectiveMetricMeasurement,
    ObjectivesReadStatus,
    RunObjectivesRead,
    objectives_read_from_snapshot,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ._generated.models import ObjectiveProgressPayload, RunSnapshot
    from .swarms import AsyncSwarms

__all__ = [
    "format_metric_cell",
    "format_progress_payload",
    "objective_answer",
    "objective_detail",
    "objectives_list",
    "status_objectives_block",
    "unsettled_candidates",
    "unsettled_line",
]


def _fmt_number(value: float | None) -> str:
    if value is None:
        return "unavailable"
    return f"{value:g}"


def format_metric_cell(measurement: ObjectiveMetricMeasurement | None) -> str:
    """Render one metric summary cell without ever coercing missing/unsampled values to zero."""
    if measurement is None:
        return "-"
    target = _fmt_number(measurement.target)
    if measurement.state is MetricMeasurementState.UNSAMPLED:
        return f"{measurement.name}: unsampled (target {target})"
    if measurement.state is MetricMeasurementState.UNAVAILABLE:
        reason = measurement.unavailable_reason or "unavailable"
        return f"{measurement.name}: unavailable ({reason})"
    best = _fmt_number(measurement.best)
    pct = f"{measurement.percent}%" if measurement.percent is not None else "unavailable"
    prefix = "stale " if measurement.state is MetricMeasurementState.STALE else ""
    return f"{prefix}{measurement.name}: {best}/{target} ({pct}, n={measurement.samples})"


def format_progress_payload(payload: ObjectiveProgressPayload) -> str:
    """Format an objective.progress event keeping None values distinct from 0."""
    current = "unavailable" if payload.current is None else f"{payload.current:g}"
    best = "unavailable" if payload.best is None else f"{payload.best:g}"
    target = "unavailable" if payload.target is None else f"{payload.target:g}"
    if payload.samples == 0 and payload.current is None and payload.best is None:
        return f"[progress] {payload.name} unsampled (target={target}, samples=0)"
    return (
        f"[progress] {payload.name} {payload.percent}% "
        f"(current={current}, best={best}, target={target}, samples={payload.samples})"
    )


def _format_verdict_cell(detail: ObjectiveDetail) -> str:
    if detail.verdict is None:
        return "-"
    score = f" ({detail.verdict.score / 100:.1f}%)" if detail.verdict.score is not None else ""
    return f"{detail.verdict.decision}{score}"


def _format_answer_cell(detail: ObjectiveDetail) -> str:
    if detail.answer_export is None:
        return "-"
    return str(detail.answer_export.state)


def objectives_list(value: RunObjectivesRead) -> str:
    """Render a run's objectives and guidance coverage as human-readable tables."""
    header_rows: list[tuple[str, object]] = [
        ("run", value.run_id),
        ("read", str(value.read_status)),
        ("source", value.read_source),
    ]
    if value.revision is not None:
        header_rows.append(("revision", value.revision))
    if value.unavailable_reason is not None:
        header_rows.append(("reason", value.unavailable_reason))
    if value.retry_after_ms is not None:
        header_rows.append(("retry after", f"{value.retry_after_ms} ms"))
    sections: list[str] = [facts(header_rows)]
    if value.read_status is ObjectivesReadStatus.OK:
        if value.objectives:
            sections.append(
                table(
                    ["OBJECTIVE", "KIND", "REQ", "STATE", "METRIC", "VERDICT", "ANSWER"],
                    [
                        [
                            item.id,
                            item.kind,
                            "must"
                            if item.guidance_priority is not None
                            and item.guidance_priority == "must"
                            else str(item.guidance_priority)
                            if item.guidance_priority is not None
                            else ("yes" if item.required else "no"),
                            str(item.state),
                            format_metric_cell(item.metric_measurement),
                            _format_verdict_cell(item),
                            _format_answer_cell(item),
                        ]
                        for item in value.objectives
                    ],
                )
            )
        else:
            sections.append("objectives: none")
    if value.guidance_coverage:
        sections.append(
            table(
                ["GUIDANCE", "PRIORITY", "STATE", "OBJECTIVES", "REASON"],
                [
                    [
                        item.guidance_id,
                        str(item.priority) if item.priority is not None else "-",
                        str(item.state),
                        ", ".join(item.objective_ids) or "-",
                        item.reason or "-",
                    ]
                    for item in value.guidance_coverage
                ],
            )
        )
    return "\n\n".join(sections)


def objective_detail(value: ObjectiveDetail) -> str:
    """Render one objective's definition, metric measurement, claims, verdict, and history."""
    rows: list[tuple[str, object]] = [
        ("objective", value.id),
        ("kind", value.kind),
        ("title", value.title),
        ("statement", value.statement),
        ("required", "yes" if value.required else "no"),
        ("priority", str(value.guidance_priority) if value.guidance_priority is not None else None),
        ("state", str(value.state)),
        ("definition rev", value.definition_revision),
        ("derived from", ", ".join(value.derived_from) or None),
        ("not applicable", value.not_applicable_reason),
        ("source", value.read_source),
    ]
    if value.metric_measurement is not None:
        m = value.metric_measurement
        rows += [
            ("metric", f"{m.name} ({m.direction}, target {_fmt_number(m.target)}, {m.source})"),
            ("measurement", str(m.state)),
            ("current", _fmt_number(m.current)),
            ("best", _fmt_number(m.best)),
            ("samples", "unavailable" if m.samples is None else m.samples),
            ("percent", "unavailable" if m.percent is None else f"{m.percent}%"),
        ]
    if value.verdict is not None:
        score = f"{value.verdict.score} bps" if value.verdict.score is not None else "unavailable"
        rows += [
            ("verdict", f"{value.verdict.decision} by {value.verdict.by} (score: {score})"),
            ("verdict reason", value.verdict.reason or None),
        ]
    if value.answer_export is not None:
        rows.append(("answer export", str(value.answer_export.state)))
        if value.answer_export.output_id is not None:
            rows.append(("answer output", value.answer_export.output_id))
    sections: list[str] = [facts(rows)]
    if value.criteria:
        sections.append("criteria:\n" + "\n".join(f"  - {item}" for item in value.criteria))
    if value.claims:
        sections.append(
            table(
                ["CLAIM", "KIND", "PCT", "BY", "SUMMARY"],
                [[c.id, c.kind, f"{c.percent_complete}%", c.by, c.summary] for c in value.claims],
            )
        )
    if value.revisions:
        sections.append(
            table(
                ["REV", "EVENT", "ACTOR", "DEF_REV", "SUMMARY"],
                [
                    [
                        r.revision,
                        r.event_kind,
                        r.actor_id or "-",
                        r.definition_revision if r.definition_revision is not None else "-",
                        r.summary or "-",
                    ]
                    for r in value.revisions
                ],
            )
        )
    return "\n\n".join(sections)


def objective_answer(value: ObjectiveAnswerExport) -> str:
    """Render an objective answer export state and text payload."""
    rows: list[tuple[str, object]] = [
        ("objective", value.objective_id),
        ("state", str(value.state)),
        ("definition rev", value.definition_revision),
        ("answer rev", value.answer_revision),
        ("output", value.output_id),
        ("revision", value.revision_id),
        ("digest", value.digest_sha256),
        ("reason", value.reason),
    ]
    header = facts(rows)
    if value.answer_text is not None:
        return f"{header}\n\n{value.answer_text}"
    return header


def unsettled_line(candidates: Sequence[str]) -> str:
    """The final run_replay_epoch_unsettled state, naming the epochs tried when known."""
    named = f" (replay epoch candidates: {', '.join(candidates)})" if candidates else ""
    return f"objectives: unsettled{named}"


async def unsettled_candidates(swarms: AsyncSwarms, snapshot: RunSnapshot) -> tuple[str, ...]:
    """Best effort: the replay epochs Core's 422 names for a run read that says unsettled.

    One objectives read, made only when the run read says unsettled. Any other outcome
    leaves the plain `objectives: unsettled` line; the run read already succeeded.
    """
    if snapshot.objectives_read is not RunSnapshotObjectivesRead.UNSETTLED:
        return ()
    try:
        await swarms.list_objectives(snapshot.run_id)
    except RunReplayEpochUnsettledError as refusal:
        return refusal.replay_epoch_candidates
    except SwarmsAPIError:
        return ()
    return ()


def status_objectives_block(snapshot: RunSnapshot, candidates: Sequence[str] = ()) -> str | None:
    """Render a concise objectives table appended to human `synth status` output when relevant.

    `candidates` are the replay epochs from Core's 422 run_replay_epoch_unsettled; the run
    read itself names none.
    """
    read = objectives_read_from_snapshot(snapshot)
    if read.read_status is ObjectivesReadStatus.UNSETTLED:
        return unsettled_line(candidates)
    if read.read_status is ObjectivesReadStatus.PENDING:
        # Orchestra is still settling the run's replay history; empty is not the answer.
        delay = "" if read.retry_after_ms is None else f" (retry after {read.retry_after_ms} ms)"
        return f"objectives: pending{delay}"
    if read.read_status is ObjectivesReadStatus.UNAVAILABLE:
        return "objectives: unavailable"
    if read.read_status is ObjectivesReadStatus.MISSING:
        return None
    if not read.objectives and not read.guidance_coverage:
        return None
    if not read.objectives:
        return None
    return table(
        ["OBJECTIVE", "KIND", "REQ", "STATE", "METRIC", "VERDICT"],
        [
            [
                item.id,
                item.kind,
                "yes" if item.required else "no",
                str(item.state),
                format_metric_cell(item.metric_measurement),
                _format_verdict_cell(item),
            ]
            for item in read.objectives
        ],
    )

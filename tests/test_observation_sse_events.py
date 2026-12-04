"""Unit tests for rollout.progress and target.visual supplemental SSE frames (SYN-6204)."""

from __future__ import annotations

import json

import httpx
import pytest
from test_observer import client
from test_routing_lifecycle import snapshot

from synth_ai._generated.models import (
    EventPage,
    RolloutProgressPayloadAllowanceAvailability,
    RolloutProgressPayloadAllowanceDimensionsItemAvailability,
    RolloutProgressPayloadAllowanceDimensionsItemState,
    RolloutProgressPayloadLivenessAvailability,
    RolloutProgressPayloadLivenessStatus,
    RolloutProgressPayloadObjectiveMetricAuthority,
    RolloutProgressPayloadObjectiveMetricAvailability,
    RolloutProgressPayloadWorkCoverageAvailability,
    RunEvent,
    RunMilestone,
    TargetVisualPayloadArtifactRef1,
    TargetVisualPayloadJoinKeyOrigin1,
)
from synth_ai._stream import StreamCheckpoint
from synth_ai.errors import ResponseContractError
from synth_ai.models import RolloutProgressPayload, TargetVisualPayload

DIGEST_A = "sha256:" + ("a" * 64)
DIGEST_B = "sha256:" + ("b" * 64)


def _sse_frame(event_type: str, payload: object, cursor: str | None = None) -> bytes:
    lines = [f"event: {event_type}"]
    if cursor is not None:
        lines.append(f"id: {cursor}")
    lines.append("data: " + json.dumps(payload))
    return ("\n".join(lines) + "\n\n").encode()


def _event_envelope(
    run_id: str,
    *,
    event_suffix: str,
    sequence: int,
    kind: str,
    payload: object,
    observed_at: str = "2026-12-01T18:10:00Z",
) -> dict[str, object]:
    return {
        "event_id": "evt_" + (event_suffix * 22)[:22],
        "run_id": run_id,
        "sequence": sequence,
        "kind": kind,
        "original_kind": kind,
        "usage": None,
        "observed_at": observed_at,
        "approval_id": None,
        "payload": payload,
    }


def _rhodes_rollout_progress_payload() -> dict[str, object]:
    return {
        "schema_version": "synth.rollout-progress.v1",
        "as_of_ms": 1796148600000,
        "observed_at_unix_ms": 1796148600000,
        "rollout_id": "ro_01",
        "trial_id": "tr_01",
        "phase": "agent",
        "sequence": 7,
        "run_id": "run_obs_1",
        "source": "rhodes",
        "sandbox_id": "sbx_01",
        "operation_id": "op_01",
        "actor_id": "actor_worker_1",
        "allowance": {
            "availability": "known",
            "limits_revision": 3,
            "dimensions": [
                {
                    "dimension": "budget_usd",
                    "unit": "usd",
                    "used": 1.25,
                    "reserved": 0.5,
                    "cap": 10,
                    "remaining": 8.25,
                    "state": "ok",
                    "availability": "known",
                    "reason_code": None,
                },
                {
                    "dimension": "wall_seconds",
                    "unit": "seconds",
                    "used": 42,
                    "cap": 300,
                    "state": "warning",
                    "availability": "stale",
                    "reason_code": "approaching_cap",
                },
            ],
        },
        "work_coverage": {
            "unit": "episode",
            "completed": 2,
            "planned": 4,
            "in_flight": 1,
            "failed": 0,
            "split": "train",
            "availability": "known",
        },
        "objective_metric": {
            "objective_id": "obj_reward",
            "split": "validation",
            "current": 0.75,
            "best": 1,
            "samples": 2,
            "unit": "reward",
            "authority": "settled",
            "availability": "known",
        },
        "liveness": {
            "status": "active",
            "active_workers": 2,
            "last_heartbeat_at": "2026-12-01T18:10:00Z",
            "heartbeat_age_ms": 150,
            "phase": "agent",
            "availability": "known",
        },
    }


def _boat_rollout_progress_payload() -> dict[str, object]:
    return {
        "schema_version": "synth.rollout-progress.v1",
        "as_of_ms": 1796148601000,
        "phase": "verification",
        "source": "boat.sandbox",
        "sandbox_id": "bx_1",
        "allowance": {
            "availability": "not_applicable",
            "dimensions": [],
        },
        "work_coverage": {
            "unit": "sandbox_exec",
            "completed": 1,
            "planned": None,
            "in_flight": 0,
            "failed": 0,
            "split": None,
            "availability": "known",
        },
        "objective_metric": {
            "objective_id": None,
            "split": None,
            "current": None,
            "best": None,
            "samples": 0,
            "authority": "provisional",
            "availability": "not_applicable",
        },
        "liveness": {
            "status": "closed",
            "active_workers": 0,
            "last_heartbeat_at": None,
            "heartbeat_age_ms": None,
            "availability": "known",
        },
    }


def _target_visual_payload(
    *,
    origin: object = "fresh",
    include_artifact_ref: bool = True,
    inline_summary: dict[str, object] | None = None,
    inline_summary_bytes: int | None = None,
    summary_text: str | None = "Floor 2, HP 8/10",
) -> dict[str, object]:
    summary = inline_summary if inline_summary is not None else {"floor": 2, "hp": 8, "score": 42}
    summary_bytes = (
        inline_summary_bytes
        if inline_summary_bytes is not None
        else len(json.dumps(summary, separators=(",", ":")).encode("utf-8"))
    )
    body: dict[str, object] = {
        "schema_version": "synth.target-visual.v1",
        "target_id": "craftax",
        "join_key": {
            "trial_id": "tr_01",
            "policy_id": "pol_01",
            "rollout_id": "ro_01",
            "task_id": "task_01",
            "seed": 42,
            "split": "public",
            "origin": origin,
        },
        "inline_summary_bytes": summary_bytes,
        "inline_summary": summary,
        "summary_text": summary_text,
    }
    if include_artifact_ref:
        body["artifact_ref"] = {
            "artifact_id": "art_frame_1",
            "revision_id": "rev_1",
            "digest_sha256": DIGEST_A,
            "media_type": "image/png",
            "size_bytes": 4096,
        }
        body["artifact_id"] = "art_frame_1"
        body["artifact_digest_sha256"] = DIGEST_A
    else:
        body["artifact_ref"] = None
    return body


async def test_rollout_progress_and_target_visual_sse_frames_round_trip(contract):
    snap = snapshot(contract, execution_closed=True)
    run_id = snap["run_id"]
    ev_rhodes = _event_envelope(
        run_id,
        event_suffix="A",
        sequence=1,
        kind="rollout.progress",
        payload=_rhodes_rollout_progress_payload(),
    )
    ev_boat = _event_envelope(
        run_id,
        event_suffix="B",
        sequence=1,
        kind="rollout.progress",
        payload=_boat_rollout_progress_payload(),
        observed_at="2026-12-01T18:10:01Z",
    )
    ev_visual_fresh = _event_envelope(
        run_id,
        event_suffix="C",
        sequence=1,
        kind="target.visual",
        payload=_target_visual_payload(origin="fresh", include_artifact_ref=True),
        observed_at="2026-12-01T18:10:02Z",
    )
    ev_visual_ckpt = _event_envelope(
        run_id,
        event_suffix="D",
        sequence=1,
        kind="target.visual",
        payload=_target_visual_payload(
            origin={"checkpoint": {"parent_rollout_id": "ro_00", "policy_call_index": 3}},
            include_artifact_ref=False,
            summary_text="x" * 16384,
            inline_summary_bytes=16384,
        ),
        observed_at="2026-12-01T18:10:03Z",
    )
    state_frame = {
        "run_id": run_id,
        "state": "running",
        "pause": None,
        "pause_expires_at_ms": None,
        "limits_revision": 3,
        "execution_closed": False,
        "accounting_final": False,
        "cleanup_complete": False,
    }
    milestone_final = {
        "milestone": "cleanup_complete",
        "run_id": run_id,
        "state": "completed",
        "execution_closed": True,
        "accounting_final": True,
        "cleanup_complete": True,
        "result_available": True,
        "failure": None,
        "final": True,
    }
    transcript = (
        _sse_frame("state", state_frame)
        + _sse_frame("event", ev_rhodes, "1+1")
        + _sse_frame("event", ev_boat, "1+2")
        + _sse_frame("event", ev_visual_fresh, "1+3")
        + _sse_frame("event", ev_visual_ckpt, "1+4")
        + _sse_frame("milestone", milestone_final, "1.3+4")
    )

    def handle(request: httpx.Request) -> httpx.Response:
        if request.headers["accept"] == "text/event-stream":
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, content=transcript
            )
        return httpx.Response(200, json=snap)

    checkpoint = StreamCheckpoint(run_id=run_id)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        async with client(http) as api:
            items = [item async for item in api.swarms.watch(run_id, checkpoint=checkpoint)]

    assert len(items) == 5
    events = [item for item in items if isinstance(item, RunEvent)]
    milestones = [item for item in items if isinstance(item, RunMilestone)]
    assert len(events) == 4
    assert len(milestones) == 1
    assert checkpoint.last_event_id == "1.3+4"
    assert StreamCheckpoint.from_dict(checkpoint.to_dict()).last_event_id == "1.3+4"

    # Family 1-4 verification on Rhodes rollout.progress.
    rhodes = events[0].payload
    assert isinstance(rhodes, RolloutProgressPayload)
    assert rhodes.schema_version == "synth.rollout-progress.v1"
    assert rhodes.source == "rhodes"
    assert rhodes.phase == "agent"
    assert rhodes.allowance.availability == RolloutProgressPayloadAllowanceAvailability.KNOWN
    assert rhodes.allowance.limits_revision == 3
    assert len(rhodes.allowance.dimensions) == 2
    assert rhodes.allowance.dimensions[0].used == 1.25
    assert rhodes.allowance.dimensions[0].cap == 10.0
    assert (
        rhodes.allowance.dimensions[0].state
        == RolloutProgressPayloadAllowanceDimensionsItemState.OK
    )
    assert (
        rhodes.allowance.dimensions[1].availability
        == RolloutProgressPayloadAllowanceDimensionsItemAvailability.STALE
    )
    assert rhodes.work_coverage.unit == "episode"
    assert rhodes.work_coverage.completed == 2
    assert rhodes.work_coverage.planned == 4
    assert rhodes.work_coverage.in_flight == 1
    assert rhodes.work_coverage.failed == 0
    assert rhodes.work_coverage.split == "train"
    assert rhodes.work_coverage.availability == RolloutProgressPayloadWorkCoverageAvailability.KNOWN
    assert rhodes.objective_metric.objective_id == "obj_reward"
    assert rhodes.objective_metric.split == "validation"
    assert rhodes.objective_metric.current == 0.75
    assert rhodes.objective_metric.best == 1.0
    assert rhodes.objective_metric.samples == 2
    assert (
        rhodes.objective_metric.authority == RolloutProgressPayloadObjectiveMetricAuthority.SETTLED
    )
    assert (
        rhodes.objective_metric.availability
        == RolloutProgressPayloadObjectiveMetricAvailability.KNOWN
    )
    assert rhodes.liveness.status == RolloutProgressPayloadLivenessStatus.ACTIVE
    assert rhodes.liveness.active_workers == 2
    assert rhodes.liveness.heartbeat_age_ms == 150
    assert rhodes.liveness.availability == RolloutProgressPayloadLivenessAvailability.KNOWN

    # Boat sandbox rollout.progress with nullable/not_applicable families.
    boat = events[1].payload
    assert isinstance(boat, RolloutProgressPayload)
    assert boat.source == "boat.sandbox"
    assert boat.sandbox_id == "bx_1"
    assert boat.allowance.availability == RolloutProgressPayloadAllowanceAvailability.NOT_APPLICABLE
    assert boat.allowance.dimensions == []
    assert boat.work_coverage.planned is None
    assert (
        boat.objective_metric.availability
        == RolloutProgressPayloadObjectiveMetricAvailability.NOT_APPLICABLE
    )
    assert boat.objective_metric.current is None
    assert boat.liveness.status == RolloutProgressPayloadLivenessStatus.CLOSED
    assert boat.liveness.last_heartbeat_at is None

    # target.visual with fresh origin + Artifact Platform digest ref.
    visual_fresh = events[2].payload
    assert isinstance(visual_fresh, TargetVisualPayload)
    assert visual_fresh.schema_version == "synth.target-visual.v1"
    assert visual_fresh.target_id == "craftax"
    assert visual_fresh.join_key.origin == "fresh"
    assert visual_fresh.inline_summary == {"floor": 2, "hp": 8, "score": 42}
    assert isinstance(visual_fresh.artifact_ref, TargetVisualPayloadArtifactRef1)
    assert visual_fresh.artifact_ref.artifact_id == "art_frame_1"
    assert visual_fresh.artifact_ref.digest_sha256 == DIGEST_A
    assert visual_fresh.artifact_ref.size_bytes == 4096
    assert visual_fresh.artifact_digest_sha256 == DIGEST_A

    # target.visual with checkpoint origin + 16 KiB boundary summary and null artifact_ref.
    visual_ckpt = events[3].payload
    assert isinstance(visual_ckpt, TargetVisualPayload)
    assert isinstance(visual_ckpt.join_key.origin, TargetVisualPayloadJoinKeyOrigin1)
    assert visual_ckpt.join_key.origin.checkpoint.parent_rollout_id == "ro_00"
    assert visual_ckpt.join_key.origin.checkpoint.policy_call_index == 3
    assert visual_ckpt.inline_summary_bytes == 16384
    assert visual_ckpt.summary_text is not None and len(visual_ckpt.summary_text) == 16384
    assert visual_ckpt.artifact_ref is None


async def test_supplemental_sse_resume_dedup_and_forward_compatibility(contract):
    snap = snapshot(contract, execution_closed=True)
    run_id = snap["run_id"]
    rhodes_base = _rhodes_rollout_progress_payload()
    rhodes_allowance = rhodes_base["allowance"]
    rhodes_liveness = rhodes_base["liveness"]
    assert isinstance(rhodes_allowance, dict)
    assert isinstance(rhodes_liveness, dict)
    rhodes_with_future_fields = {
        **rhodes_base,
        "future_envelope_field": "ignored",
        "allowance": {
            **rhodes_allowance,
            "future_allowance_hint": True,
        },
        "liveness": {
            **rhodes_liveness,
            "future_liveness_metric": 99,
        },
    }
    visual_with_future_fields = {
        **_target_visual_payload(origin="fresh", include_artifact_ref=True),
        "future_visual_flag": ["v2"],
        "artifact_ref": {
            "artifact_id": "art_frame_2",
            "revision_id": "rev_2",
            "digest_sha256": DIGEST_B,
            "media_type": "image/webp",
            "size_bytes": 2048,
            "future_storage_tier": "hot",
        },
        "artifact_id": "art_frame_2",
        "artifact_digest_sha256": DIGEST_B,
    }
    ev_replay = _event_envelope(
        run_id,
        event_suffix="A",
        sequence=1,
        kind="rollout.progress",
        payload=rhodes_with_future_fields,
    )
    ev_next = _event_envelope(
        run_id,
        event_suffix="B",
        sequence=1,
        kind="target.visual",
        payload=visual_with_future_fields,
    )
    ev_legacy_null = _event_envelope(
        run_id,
        event_suffix="C",
        sequence=1,
        kind="rollout.progress",
        payload=None,
    )
    # Replayed cursor 1+1 must be suppressed; 1+2 and 1+3 must be delivered cleanly.
    transcript = (
        _sse_frame("event", ev_replay, "1+1")
        + _sse_frame("event", ev_next, "1+2")
        + _sse_frame("event", ev_next, "1+2")
        + _sse_frame("event", ev_legacy_null, "1+3")
    )
    seen_last_event_ids: list[str | None] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.headers["accept"] == "text/event-stream":
            seen_last_event_ids.append(request.headers.get("last-event-id"))
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, content=transcript
            )
        return httpx.Response(200, json=snap)

    checkpoint = StreamCheckpoint(run_id=run_id, last_event_id="1+1")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        async with client(http) as api:
            received = [item async for item in api.swarms.follow(run_id, checkpoint=checkpoint)]

    assert seen_last_event_ids == ["1+1"]
    assert [item.event_id for item in received] == [
        ev_next["event_id"],
        ev_legacy_null["event_id"],
    ]
    assert isinstance(received[0].payload, TargetVisualPayload)
    assert received[0].payload.artifact_ref is not None
    assert received[0].payload.artifact_ref.digest_sha256 == DIGEST_B
    assert received[1].payload is None
    assert checkpoint.last_event_id == "1+3"

    # EventPage (REST listRunEvents) also parses both observation payload kinds.
    page = EventPage.model_validate(
        {
            "items": [ev_replay, ev_next],
            "has_more": False,
            "resume_cursor": "1+2",
        }
    )
    assert isinstance(page.items[0].payload, RolloutProgressPayload)
    assert isinstance(page.items[1].payload, TargetVisualPayload)


@pytest.mark.parametrize(
    ("kind", "mutator", "reason"),
    [
        (
            "target.visual",
            lambda p: {**p, "inline_summary_bytes": 16385},
            "inline_summary_bytes_exceeds_16kib",
        ),
        (
            "target.visual",
            lambda p: {**p, "summary_text": "x" * 16385},
            "summary_text_exceeds_16kib",
        ),
        (
            "target.visual",
            lambda p: {**p, "artifact_digest_sha256": "md5:not-a-sha256"},
            "invalid_artifact_digest_pattern",
        ),
        (
            "rollout.progress",
            lambda p: {**p, "schema_version": "synth.rollout-progress.v99"},
            "wrong_schema_version",
        ),
        (
            "rollout.progress",
            lambda p: {k: v for k, v in p.items() if k != "liveness"},
            "missing_required_liveness_family",
        ),
        (
            "rollout.progress",
            lambda p: {**p, "liveness": {**p["liveness"], "status": "bogus"}},
            "invalid_liveness_status",
        ),
    ],
)
async def test_invalid_observation_sse_frames_fail_closed(contract, kind, mutator, reason):
    snap = snapshot(contract)
    run_id = snap["run_id"]
    base_payload = (
        _rhodes_rollout_progress_payload()
        if kind == "rollout.progress"
        else _target_visual_payload(origin="fresh", include_artifact_ref=True)
    )
    bad_event = _event_envelope(
        run_id,
        event_suffix="Z",
        sequence=1,
        kind=kind,
        payload=mutator(base_payload),
    )
    raw = _sse_frame("event", bad_event, "1+9")
    checkpoint = StreamCheckpoint(run_id=run_id, last_event_id="1+8")
    prior = checkpoint.to_dict()

    async with (
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(
                    200, headers={"Content-Type": "text/event-stream"}, content=raw
                )
            )
        ) as http,
        client(http) as api,
    ):
        with pytest.raises(ResponseContractError) as caught:
            await anext(api.swarms.follow(run_id, checkpoint=checkpoint))

    assert caught.value.problem.code == "event_stream_invalid", reason
    assert checkpoint.to_dict() == prior

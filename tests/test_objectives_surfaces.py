"""Contract, client, CLI, and stdio MCP tests for typed objective reads (SYN-6118, SYN-6121)."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

import httpx
import pytest
from pydantic import JsonValue

from synth_ai import (
    AsyncSynthClient,
    GuidanceCoverageState,
    MetricMeasurementState,
    ObjectiveAnswerExportState,
    ObjectivesReadStatus,
    RunGuidance,
    RunGuidanceKind,
    RunGuidanceMetric,
    RunGuidanceMetricDirection,
    RunGuidanceMetricSource,
    RunGuidancePriority,
    SynthClient,
    cli,
    parse_objective_event,
)
from synth_ai.errors import NotFoundError, SwarmsAPIError
from synth_ai.objectives import (
    measurement_from_metric,
    objective_detail_from_payload,
    objectives_read_from_payload,
)

if TYPE_CHECKING:
    from pathlib import Path

RUN_ID = "run_AAAAAAAAAAAAAAAAAAAAAA"
DIGEST = "a" * 64


def _snapshot(**overrides: JsonValue) -> dict[str, JsonValue]:
    base: dict[str, JsonValue] = {
        "metadata": {},
        "run_id": RUN_ID,
        "labels": {},
        "labels_revision": 1,
        "objectives": [],
        "objectives_read": "ok",
        "guidance_coverage": [],
        "state": "running",
        "model": "gpt-6-luna",
        "provider": "openai",
        "result_available": False,
        "execution_closed": False,
        "accounting_final": False,
        "cleanup_complete": False,
        "problems": [],
        "problems_observed": True,
        "created_at": "2026-11-30T00:00:00Z",
        "started_at": "2026-11-30T00:00:01Z",
        "closed_at": None,
    }
    base.update(overrides)
    return base


def _oeq_objective(**overrides: JsonValue) -> dict[str, JsonValue]:
    base: dict[str, JsonValue] = {
        "id": "q-root-cause",
        "kind": "oeq",
        "title": "Identify dominant failure mode",
        "statement": "Which failure mode causes most episode aborts?",
        "required": True,
        "criteria": ["Cite verified trace IDs"],
        "state": "verified",
        "definition_revision": 2,
        "derived_from": ["g-q1"],
        "guidance_priority": "must",
        "metric": None,
        "metric_state": None,
        "claims": [
            {
                "id": "c-oeq-1",
                "kind": "achievement",
                "percent_complete": 100,
                "summary": "Timeout in planner step accounts for 74% of aborts.",
                "by": "worker-1",
                "observed_at": "2026-11-30T00:02:00Z",
            }
        ],
        "verdict": {
            "decision": "verified",
            "by": "reviewer-1",
            "score": 9500,
            "reason": "Supported by cited trace receipts.",
        },
        "answer_export": {
            "state": "available",
            "objective_id": "q-root-cause",
            "definition_revision": 2,
            "answer_revision": 1,
            "output_id": "out_AAAAAAAAAAAAAAAAAAAAAA",
            "revision_id": "rev_1",
            "digest_sha256": DIGEST,
            "filename": "objective-q-root-cause.json",
        },
        "revisions": [
            {
                "revision": 1,
                "event_kind": "objective.created",
                "actor_id": "planner-1",
                "definition_revision": 1,
                "summary": "Initial definition",
            },
            {
                "revision": 4,
                "event_kind": "objective.verdict_recorded",
                "actor_id": "reviewer-1",
                "definition_revision": 2,
                "summary": "verified",
            },
        ],
    }
    base.update(overrides)
    return base


def _deo_objective(**overrides: JsonValue) -> dict[str, JsonValue]:
    base: dict[str, JsonValue] = {
        "id": "m-score",
        "kind": "deo",
        "title": "Beat heldout score 0.75",
        "statement": "Achieve heldout_score >= 0.75",
        "required": True,
        "criteria": ["heldout_score >= 0.75"],
        "state": "claimed",
        "definition_revision": 1,
        "derived_from": ["g-m1"],
        "guidance_priority": "must",
        "metric": {
            "name": "heldout_score",
            "direction": "maximize",
            "target": 0.75,
            "source": "rollout_score",
        },
        "metric_state": {
            "current": 0.0,
            "best": 0.0,
            "best_rollout_id": "rollout_zero",
            "best_policy_sha256": None,
            "best_receipt": None,
            "samples": 1,
            "met": False,
            "percent": 0,
        },
        "claims": [],
        "verdict": None,
    }
    base.update(overrides)
    return base


def _problem(status: int, code: str, detail: str) -> dict[str, JsonValue]:
    return {
        "type": f"https://docs.usesynth.ai/errors/{code}",
        "title": code,
        "status": status,
        "instance": "urn:request:test",
        "outcome": "not_accepted",
        "code": code,
        "service": "synth-backend",
        "stage": "objectives",
        "detail": detail,
    }


def test_metric_measurement_keeps_unsampled_unavailable_and_zero_distinct() -> None:
    measured_zero = objective_detail_from_payload(_deo_objective())
    assert measured_zero.metric_measurement is not None
    assert measured_zero.metric_measurement.state is MetricMeasurementState.MEASURED
    assert measured_zero.metric_measurement.current == 0.0
    assert measured_zero.metric_measurement.best == 0.0
    assert measured_zero.metric_measurement.samples == 1
    assert measured_zero.metric_measurement.percent == 0

    unsampled = objective_detail_from_payload(
        _deo_objective(
            metric_state={
                "current": None,
                "best": None,
                "best_rollout_id": None,
                "best_policy_sha256": None,
                "best_receipt": None,
                "samples": 0,
                "met": False,
                "percent": 0,
            }
        )
    )
    assert unsampled.metric_measurement is not None
    assert unsampled.metric_measurement.state is MetricMeasurementState.UNSAMPLED
    assert unsampled.metric_measurement.current is None
    assert unsampled.metric_measurement.best is None
    assert unsampled.metric_measurement.percent is None
    assert unsampled.metric_measurement.met is None

    unavailable = objective_detail_from_payload(_deo_objective(metric_state=None))
    assert unavailable.metric_measurement is not None
    assert unavailable.metric_measurement.state is MetricMeasurementState.UNAVAILABLE
    assert unavailable.metric_measurement.current is None
    assert unavailable.metric_measurement.samples is None
    assert unavailable.metric_measurement.unavailable_reason == "metric_state_unavailable"

    stale = measurement_from_metric(measured_zero.metric, measured_zero.metric_state, stale=True)
    assert stale is not None
    assert stale.state is MetricMeasurementState.STALE


def test_objectives_read_payload_distinguishes_ok_empty_unavailable_and_missing() -> None:
    empty_ok = objectives_read_from_payload(
        RUN_ID,
        {"run_id": RUN_ID, "objectives_read": "ok", "objectives": [], "guidance_coverage": []},
    )
    assert empty_ok.read_status is ObjectivesReadStatus.OK
    assert empty_ok.objectives == []

    unavailable = objectives_read_from_payload(
        RUN_ID,
        {
            "run_id": RUN_ID,
            "objectives_read": "unavailable",
            "reason": "orchestra_ledger_timeout",
            "objectives": [],
        },
    )
    assert unavailable.read_status is ObjectivesReadStatus.UNAVAILABLE
    assert unavailable.unavailable_reason == "orchestra_ledger_timeout"

    missing = objectives_read_from_payload(RUN_ID, {"run_id": RUN_ID})
    assert missing.read_status is ObjectivesReadStatus.MISSING


def test_parse_objective_event_handles_old_and_new_payloads() -> None:
    legacy = parse_objective_event(
        {
            "event_id": "evt_1",
            "run_id": RUN_ID,
            "sequence": 7,
            "kind": "objective.progress",
            "observed_at": "2026-11-30T00:01:00Z",
            "payload": {
                "objective_id": "m-score",
                "name": "heldout_score",
                "current": None,
                "best": None,
                "target": 0.75,
                "direction": "maximize",
                "met": False,
                "percent": 0,
                "samples": 0,
                "rollout_id": "",
                "receipt_digest": "",
            },
        }
    )
    assert legacy is not None
    assert legacy.progress is not None
    assert legacy.progress.current is None
    assert legacy.objective_id == "m-score"

    modern = parse_objective_event(
        {
            "event_id": "evt_2",
            "run_id": RUN_ID,
            "sequence": 8,
            "kind": "objective.verdict_recorded",
            "observed_at": "2026-11-30T00:02:00Z",
            "payload": {
                "objective_id": "q-root-cause",
                "decision": "verified",
                "definition_revision": 2,
            },
        }
    )
    assert modern is not None
    assert modern.kind == "objective.verdict_recorded"
    assert modern.objective_id == "q-root-cause"
    assert modern.payload is not None
    assert modern.payload["decision"] == "verified"

    declined = parse_objective_event(
        {
            "event_id": "evt_3",
            "run_id": RUN_ID,
            "sequence": 9,
            "kind": "guidance.declined",
            "payload": {"guidance_id": "g-nice", "reason": "out_of_scope"},
        }
    )
    assert declined is not None
    assert declined.guidance_id == "g-nice"
    assert (
        parse_objective_event(
            {"event_id": "evt_4", "run_id": RUN_ID, "sequence": 10, "kind": "run.started"}
        )
        is None
    )


async def test_async_and_sync_client_read_dedicated_objectives_and_verified_answer() -> None:
    answer_doc = {
        "schema_version": "synth.objective-answer.v1",
        "objective_id": "q-root-cause",
        "definition_revision": 2,
        "answer": {
            "text": "Planner timeouts cause 74% of aborts.",
            "by": "worker-1",
            "revision": 1,
            "sources": [{"trace_id": "tr_1"}],
        },
    }
    answer_bytes = json.dumps(answer_doc).encode("utf-8")
    digest = hashlib.sha256(answer_bytes).hexdigest()
    oeq = _oeq_objective(
        answer_export={
            "state": "available",
            "objective_id": "q-root-cause",
            "definition_revision": 2,
            "answer_revision": 1,
            "output_id": "out_AAAAAAAAAAAAAAAAAAAAAA",
            "revision_id": "rev_1",
            "digest_sha256": digest,
            "filename": "objective-q-root-cause.json",
        }
    )
    deo = _deo_objective()

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/v1/runs/{RUN_ID}/objectives":
            return httpx.Response(
                200,
                json={
                    "run_id": RUN_ID,
                    "objectives_read": "ok",
                    "revision": 4,
                    "objectives": [oeq, deo],
                    "guidance_coverage": [
                        {
                            "guidance_id": "g-q1",
                            "priority": "must",
                            "state": "covered",
                            "objective_ids": ["q-root-cause"],
                        },
                        {
                            "guidance_id": "g-opt",
                            "priority": "nice",
                            "state": "declined",
                            "objective_ids": [],
                            "reason": "budget_bound",
                        },
                    ],
                },
            )
        if request.url.path == f"/v1/runs/{RUN_ID}/objectives/q-root-cause":
            return httpx.Response(200, json={"objective": oeq})
        if request.url.path == f"/v1/runs/{RUN_ID}/outputs/out_AAAAAAAAAAAAAAAAAAAAAA/content":
            assert request.url.params["revision_id"] == "rev_1"
            assert request.url.params["digest_sha256"] == digest
            return httpx.Response(
                200, content=answer_bytes, headers={"content-type": "application/json"}
            )
        return httpx.Response(404, json=_problem(404, "route_not_found", "not found"))

    http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    async with AsyncSynthClient(
        "fixture", base_url="http://127.0.0.1:9", http_client=http
    ) as client:
        listed = await client.swarms.list_objectives(RUN_ID)
        assert listed.read_source == "objectives_endpoint"
        assert listed.read_status is ObjectivesReadStatus.OK
        assert listed.revision == 4
        assert len(listed.objectives) == 2
        assert listed.guidance_coverage[0].state is GuidanceCoverageState.COVERED
        assert listed.guidance_coverage[1].state is GuidanceCoverageState.DECLINED

        alias = await client.swarms.objectives(RUN_ID)
        assert alias == listed

        detail = await client.swarms.get_objective(RUN_ID, "q-root-cause")
        assert detail.read_source == "detail_endpoint"
        assert detail.definition_revision == 2
        assert len(detail.revisions) == 2
        assert detail.verdict is not None and detail.verdict.decision == "verified"

        answer = await client.swarms.get_objective_answer(RUN_ID, "q-root-cause")
        assert answer.state is ObjectiveAnswerExportState.AVAILABLE
        assert answer.answer_text == "Planner timeouts cause 74% of aborts."
        assert answer.answer is not None and answer.answer.definition_revision == 2

    sync_http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    with SynthClient(
        "fixture", base_url="http://127.0.0.1:9", http_client=sync_http
    ) as sync_client:
        sync_listed = sync_client.swarms.list_objectives(RUN_ID)
        sync_detail = sync_client.swarms.get_objective(RUN_ID, "q-root-cause")
        sync_answer = sync_client.swarms.get_objective_answer(RUN_ID, "q-root-cause")
    assert len(sync_listed.objectives) == 2
    assert sync_detail.id == "q-root-cause"
    assert sync_answer.state is ObjectiveAnswerExportState.AVAILABLE


async def test_client_falls_back_to_snapshot_only_on_route_absent_and_marks_superseded() -> None:
    answer_doc = {
        "schema_version": "synth.objective-answer.v1",
        "objective_id": "q-root-cause",
        "definition_revision": 1,
        "answer": {"text": "Old answer for rev 1", "by": "worker-1", "revision": 1, "sources": []},
    }
    answer_bytes = json.dumps(answer_doc).encode("utf-8")
    digest = hashlib.sha256(answer_bytes).hexdigest()
    snap = _snapshot(
        objectives=[
            _oeq_objective(
                definition_revision=2,
                answer_export={
                    "state": "available",
                    "objective_id": "q-root-cause",
                    "definition_revision": 1,
                    "answer_revision": 1,
                    "output_id": "out_AAAAAAAAAAAAAAAAAAAAAA",
                    "revision_id": "rev_1",
                    "digest_sha256": digest,
                },
            )
        ],
        guidance_coverage=[
            {
                "guidance_id": "g-q1",
                "priority": "must",
                "state": "covered",
                "objectives": ["q-root-cause"],
            }
        ],
    )

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith(f"/v1/runs/{RUN_ID}/objectives"):
            return httpx.Response(404, json=_problem(404, "route_not_found", "older server"))
        if request.url.path == f"/v1/runs/{RUN_ID}":
            return httpx.Response(200, json=snap)
        if request.url.path == f"/v1/runs/{RUN_ID}/outputs/out_AAAAAAAAAAAAAAAAAAAAAA/content":
            return httpx.Response(200, content=answer_bytes)
        return httpx.Response(404, json=_problem(404, "route_not_found", "missing"))

    http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    async with AsyncSynthClient(
        "fixture", base_url="http://127.0.0.1:9", http_client=http
    ) as client:
        listed = await client.swarms.list_objectives(RUN_ID)
        assert listed.read_source == "run_snapshot"
        assert listed.objectives[0].guidance_priority is RunGuidancePriority.MUST

        answer = await client.swarms.get_objective_answer(RUN_ID, "q-root-cause")
        assert answer.state is ObjectiveAnswerExportState.SUPERSEDED
        assert answer.answer_text == "Old answer for rev 1"

        with pytest.raises(NotFoundError) as missing_exc:
            await client.swarms.get_objective(RUN_ID, "nonexistent")
        assert missing_exc.value.problem.code == "objective_not_found"


async def test_client_does_not_mask_run_not_found_or_server_error() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/v1/runs/{RUN_ID}/objectives":
            return httpx.Response(404, json=_problem(404, "run_not_found", "unknown run"))
        if request.url.path == f"/v1/runs/{RUN_ID}/objectives/m-score":
            return httpx.Response(500, json=_problem(500, "internal_error", "boom"))
        raise AssertionError(f"unexpected fallback request to {request.url.path}")

    http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    async with AsyncSynthClient(
        "fixture", base_url="http://127.0.0.1:9", http_client=http, retries=0
    ) as client:
        with pytest.raises(NotFoundError) as exc:
            await client.swarms.list_objectives(RUN_ID)
        assert exc.value.problem.code == "run_not_found"
        with pytest.raises(SwarmsAPIError) as err:
            await client.swarms.get_objective(RUN_ID, "m-score")
        assert err.value.problem.status == 500


def test_cli_objectives_status_watch_and_mixed_guidance_launch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SYNTH_API_KEY", "fixture")
    monkeypatch.setenv("SYNTH_AUTH_FILE", str(tmp_path / "absent.json"))

    guidance_file = tmp_path / "guidance.json"
    guidance_payload = [
        RunGuidance(
            id="g-q1",
            kind=RunGuidanceKind.QUESTION,
            priority=RunGuidancePriority.MUST,
            text="What causes the baseline failure?",
            evidence="Trace IDs",
        ).model_dump(mode="json", exclude_none=True),
        RunGuidance(
            id="g-m1",
            kind=RunGuidanceKind.OUTCOME,
            priority=RunGuidancePriority.MUST,
            text="Beat 0.75 heldout score",
            metric=RunGuidanceMetric(
                name="heldout_score",
                direction=RunGuidanceMetricDirection.MAXIMIZE,
                target="0.75",
                source=RunGuidanceMetricSource.ROLLOUT_SCORE,
            ),
        ).model_dump(mode="json", exclude_none=True),
    ]
    guidance_file.write_text(json.dumps(guidance_payload))

    oeq = _oeq_objective(
        answer_export={
            "state": "pending",
            "objective_id": "q-root-cause",
            "definition_revision": 2,
            "reason": "export_in_progress",
        }
    )
    deo_unsampled = _deo_objective(
        metric_state={
            "current": None,
            "best": None,
            "best_rollout_id": None,
            "best_policy_sha256": None,
            "best_receipt": None,
            "samples": 0,
            "met": False,
            "percent": 0,
        }
    )
    captured_launch: list[dict[str, JsonValue]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/runs":
            captured_launch.append(json.loads(request.content))
            return httpx.Response(202, json=_snapshot(objectives=[oeq, deo_unsampled]))
        if request.url.path == f"/v1/runs/{RUN_ID}":
            return httpx.Response(200, json=_snapshot(objectives=[oeq, deo_unsampled]))
        if request.url.path == f"/v1/runs/{RUN_ID}/objectives":
            return httpx.Response(
                200,
                json={
                    "run_id": RUN_ID,
                    "objectives_read": "ok",
                    "objectives": [oeq, deo_unsampled],
                    "guidance_coverage": [
                        {
                            "guidance_id": "g-q1",
                            "priority": "must",
                            "state": "covered",
                            "objective_ids": ["q-root-cause"],
                        }
                    ],
                },
            )
        if request.url.path == f"/v1/runs/{RUN_ID}/objectives/q-root-cause":
            return httpx.Response(200, json={"objective": oeq})
        if request.url.path == f"/v1/runs/{RUN_ID}/events":
            return httpx.Response(
                200,
                json={
                    "has_more": False,
                    "next_cursor": None,
                    "resume_cursor": None,
                    "items": [
                        {
                            "event_id": "evt_AAAAAAAAAAAAAAAAAAAAAA",
                            "run_id": RUN_ID,
                            "sequence": 1,
                            "kind": "objective.progress",
                            "original_kind": "observation",
                            "usage": None,
                            "observed_at": "2026-11-30T00:01:00Z",
                            "approval_id": None,
                            "payload": {
                                "objective_id": "m-score",
                                "name": "heldout_score",
                                "current": None,
                                "best": None,
                                "target": 0.75,
                                "direction": "maximize",
                                "met": False,
                                "percent": 0,
                                "samples": 0,
                                "rollout_id": "",
                                "receipt_digest": "",
                            },
                        },
                        {
                            "event_id": "evt_BBBBBBBBBBBBBBBBBBBBBB",
                            "run_id": RUN_ID,
                            "sequence": 2,
                            "kind": "objective.revised",
                            "original_kind": "objective.revised",
                            "usage": None,
                            "observed_at": "2026-11-30T00:02:00Z",
                            "approval_id": None,
                            "payload": None,
                        },
                    ],
                },
            )
        return httpx.Response(404, json=_problem(404, "route_not_found", "missing"))

    http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    code = cli.main(
        [
            "--base-url",
            "http://127.0.0.1:9",
            "run",
            "Investigate and optimize",
            "--budget",
            "2.00",
            "--guidance",
            str(guidance_file),
            "--json",
        ],
        http_client=http,
    )
    assert code == 0
    assert len(captured_launch) == 1
    launched_guidance = captured_launch[0]["guidance"]
    assert isinstance(launched_guidance, list) and len(launched_guidance) == 2
    capsys.readouterr()

    assert (
        cli.main(["--base-url", "http://127.0.0.1:9", "objectives", RUN_ID], http_client=http) == 0
    )
    human_list = capsys.readouterr().out
    assert "q-root-cause" in human_list
    assert "unsampled" in human_list
    assert "g-q1" in human_list

    assert (
        cli.main(
            ["--base-url", "http://127.0.0.1:9", "objectives", RUN_ID, "--json"], http_client=http
        )
        == 0
    )
    json_list = json.loads(capsys.readouterr().out)
    assert json_list["read_status"] == "ok"
    assert len(json_list["objectives"]) == 2
    assert json_list["objectives"][1]["metric_measurement"]["current"] is None

    assert (
        cli.main(
            [
                "--base-url",
                "http://127.0.0.1:9",
                "objectives",
                RUN_ID,
                "q-root-cause",
                "--answer",
                "--json",
            ],
            http_client=http,
        )
        == 0
    )
    json_answer = json.loads(capsys.readouterr().out)
    assert json_answer["state"] == "pending"
    assert json_answer["reason"] == "export_in_progress"

    assert cli.main(["--base-url", "http://127.0.0.1:9", "status", RUN_ID], http_client=http) == 0
    status_out = capsys.readouterr().out
    assert "OBJECTIVE" in status_out
    assert "unsampled" in status_out

    assert (
        cli.main(["--base-url", "http://127.0.0.1:9", "watch", RUN_ID, "--once"], http_client=http)
        == 0
    )
    watch_out = capsys.readouterr().out
    assert "[progress] heldout_score unsampled (target=0.75, samples=0)" in watch_out
    assert "[objective] objective.revised" in watch_out

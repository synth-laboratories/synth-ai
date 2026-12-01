"""Stdio MCP and SYN-6108 exact wire-shape tests for run objectives (SYN-6118, SYN-6121)."""

from __future__ import annotations

import json

import httpx
from pydantic import JsonValue

from synth_ai import (
    AsyncSynthClient,
    ObjectiveAnswerExportState,
    ObjectivesReadStatus,
)

RUN_ID = "run_AAAAAAAAAAAAAAAAAAAAAA"
DIGEST = "a" * 64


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


def _oeq_record() -> dict[str, JsonValue]:
    return {
        "id": "q-1",
        "kind": "oeq",
        "title": "Explain regression",
        "statement": "Identify root cause of timeout regression.",
        "required": True,
        "criteria": ["Cite trace digest"],
        "state": "verified",
        "definition_revision": 3,
        "evidence_requirements": ["rhodes_trace"],
        "deliverable_requirements": ["markdown_summary"],
        "derived_from": ["g-q1"],
        "coverage_guidance_ids": ["g-q1"],
        "not_applicable_reason": None,
        "metric": None,
        "metric_state": None,
        "claims": [],
        "verdict": {
            "id": "verd_1",
            "decision": "verified",
            "by": "reviewer-1",
            "score": 9800,
            "reason": "Verified against trace digest.",
            "definition_revision": 3,
            "claim_ids": ["c1"],
            "evidence": [
                {
                    "authority": "rhodes",
                    "kind": "evaluation_attestation",
                    "record_id": "eval_" + "a" * 40,
                    "revision": "1",
                    "digest_sha256": DIGEST,
                }
            ],
        },
        "answer": {
            "revision": 2,
            "definition_revision": 3,
            "text": "Regression stems from lock contention.",
            "by": "worker-1",
            "sources": [
                {
                    "authority": "rhodes",
                    "kind": "evaluation_attestation",
                    "record_id": "eval_" + "a" * 40,
                    "revision": "1",
                    "digest_sha256": DIGEST,
                }
            ],
            "export_state": "available",
            "export": {
                "artifact_id": "art_1",
                "output_id": "out_AAAAAAAAAAAAAAAAAAAAAA",
                "digest_sha256": DIGEST,
                "definition_revision": 3,
                "answer_revision": 2,
            },
        },
    }


async def test_stdio_mcp_exposes_and_executes_objective_tools() -> None:
    from mcp.shared.memory import create_connected_server_and_client_session
    from mcp.types import TextContent

    from synth_ai.mcp.server import build_server

    record = _oeq_record()

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/v1/runs/{RUN_ID}/objectives":
            return httpx.Response(
                200,
                json={
                    "run_id": RUN_ID,
                    "availability": "available",
                    "revision": 9,
                    "objectives": [record],
                    "guidance_coverage": [],
                },
            )
        if request.url.path == f"/v1/runs/{RUN_ID}/objectives/q-1":
            return httpx.Response(200, json={"run_id": RUN_ID, "revision": 9, "objective": record})
        if request.url.path == f"/v1/runs/{RUN_ID}/objectives/missing":
            return httpx.Response(404, json=_problem(404, "objective_not_found", "absent"))
        return httpx.Response(404, json=_problem(404, "route_not_found", "missing"))

    http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    async with AsyncSynthClient(
        "fixture", base_url="http://127.0.0.1:9", http_client=http
    ) as client:
        server = build_server(client, upload_descriptor=None)
        async with create_connected_server_and_client_session(server) as session:
            tool_names = {tool.name for tool in (await session.list_tools()).tools}
            assert {
                "swarms_run_objectives_list",
                "swarms_run_objective_get",
                "swarms_run_objective_answer",
            } <= tool_names

            listed = await session.call_tool("swarms_run_objectives_list", {"run_id": RUN_ID})
            assert not listed.isError
            first = listed.content[0]
            assert isinstance(first, TextContent)
            assert json.loads(first.text)["objectives"][0]["id"] == "q-1"

            detail = await session.call_tool(
                "swarms_run_objective_get", {"run_id": RUN_ID, "objective_id": "q-1"}
            )
            assert not detail.isError
            detail_content = detail.content[0]
            assert isinstance(detail_content, TextContent)
            assert json.loads(detail_content.text)["verdict"]["decision"] == "verified"

            answer = await session.call_tool(
                "swarms_run_objective_answer", {"run_id": RUN_ID, "objective_id": "q-1"}
            )
            assert not answer.isError
            ans_content = answer.content[0]
            assert isinstance(ans_content, TextContent)
            assert (
                json.loads(ans_content.text)["answer_text"]
                == "Regression stems from lock contention."
            )

            refused = await session.call_tool(
                "swarms_run_objective_get", {"run_id": RUN_ID, "objective_id": "missing"}
            )
            assert refused.isError
            refused_content = refused.content[0]
            assert isinstance(refused_content, TextContent)
            assert json.loads(refused_content.text)["code"] == "objective_not_found"

            bad_args = await session.call_tool("swarms_run_objectives_list", {"run_id": ""})
            assert bad_args.isError
            bad_content = bad_args.content[0]
            assert isinstance(bad_content, TextContent)
            assert json.loads(bad_content.text)["code"] == "tool_arguments_invalid"


async def test_syn6108_exact_core_wire_shape_round_trips() -> None:
    """Verify exact SYN-6108 wire shapes (availability, review, waiver_status, answer.export, history)."""
    record = _oeq_record()

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/v1/runs/{RUN_ID}/objectives":
            return httpx.Response(
                200,
                json={
                    "run_id": RUN_ID,
                    "availability": "available",
                    "revision": 9,
                    "review": {
                        "accepted": True,
                        "reason": "Full coverage verified.",
                        "revision": 9,
                        "by": "reviewer-1",
                    },
                    "guidance_coverage": [
                        {
                            "guidance_id": "g-q1",
                            "state": "covered",
                            "objective_ids": ["q-1"],
                            "by": "planner-1",
                            "priority": "must",
                            "waiver_status": None,
                            "waiver_approved_by": None,
                            "waiver_reason": None,
                        },
                        {
                            "guidance_id": "g-waived",
                            "state": "declined",
                            "objective_ids": [],
                            "reason": "redundant",
                            "by": "planner-1",
                            "priority": "must",
                            "waiver_status": "approved",
                            "waiver_approved_by": "reviewer-1",
                            "waiver_reason": "Covered by g-q1",
                        },
                    ],
                    "objectives": [record],
                },
            )
        if request.url.path == f"/v1/runs/{RUN_ID}/objectives/q-1":
            return httpx.Response(
                200,
                json={
                    "run_id": RUN_ID,
                    "revision": 9,
                    "objective": record,
                    "verdict_history": [record["verdict"]],
                    "history": [
                        {
                            "revision": 9,
                            "event_kind": "objective.verdict_recorded",
                            "objective_id": "q-1",
                            "actor_id": "reviewer-1",
                            "observed_at": "2026-11-30T15:00:00Z",
                        }
                    ],
                    "history_availability": "available",
                    "history_truncated": False,
                },
            )
        return httpx.Response(404, json=_problem(404, "route_not_found", "missing"))

    http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    async with AsyncSynthClient(
        "fixture", base_url="http://127.0.0.1:9", http_client=http
    ) as client:
        listed = await client.swarms.list_objectives(RUN_ID)
        assert listed.read_status is ObjectivesReadStatus.OK
        assert listed.review is not None and listed.review.accepted is True
        assert listed.guidance_coverage[1].waiver_status == "approved"
        assert listed.guidance_coverage[1].waiver_approved is True
        assert listed.guidance_coverage[1].waiver_approved_by == "reviewer-1"

        detail = await client.swarms.get_objective(RUN_ID, "q-1")
        assert detail.evidence_requirements == ["rhodes_trace"]
        assert detail.deliverable_requirements == ["markdown_summary"]
        assert detail.coverage_guidance_ids == ["g-q1"]
        assert len(detail.verdict_history) == 1
        assert detail.history_availability == "available"
        assert detail.history_truncated is False
        assert detail.revisions[0].event_kind == "objective.verdict_recorded"

        answer = await client.swarms.get_objective_answer(RUN_ID, "q-1")
        assert answer.state is ObjectiveAnswerExportState.AVAILABLE
        assert answer.artifact_id == "art_1"
        assert answer.output_id == "out_AAAAAAAAAAAAAAAAAAAAAA"
        assert answer.answer_text == "Regression stems from lock contention."
        assert len(answer.sources) == 1


async def test_stdio_mcp_events_poll_objective_id_filter_and_lifecycle_kinds() -> None:
    from synth_ai.mcp import events

    ev_root = {
        "event_id": "evt_0000000000000000000020",
        "run_id": RUN_ID,
        "sequence": 1,
        "kind": "objective.created",
        "original_kind": "objective.created",
        "usage": None,
        "observed_at": "2026-11-30T15:00:00Z",
        "approval_id": None,
        "payload": {
            "objective_id": "root_cause",
            "objective_revision": 1,
            "kind": "oeq",
            "title": "Root cause",
            "required": True,
        },
    }
    ev_other = {
        "event_id": "evt_0000000000000000000021",
        "run_id": RUN_ID,
        "sequence": 1,
        "kind": "objective.created",
        "original_kind": "objective.created",
        "usage": None,
        "observed_at": "2026-11-30T15:00:00Z",
        "approval_id": None,
        "payload": {
            "objective_id": "score_target",
            "objective_revision": 1,
            "kind": "deo",
            "title": "Score target",
            "required": True,
        },
    }
    ev_verified = {
        "event_id": "evt_0000000000000000000022",
        "run_id": RUN_ID,
        "sequence": 2,
        "kind": "objective.verified",
        "original_kind": "objective.verified",
        "usage": None,
        "observed_at": "2026-11-30T15:00:05Z",
        "approval_id": None,
        "payload": {
            "objective_id": "root_cause",
            "objective_revision": 1,
            "decision": "verified",
            "by": "reviewer-1",
            "reason": "verified",
        },
    }

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/v1/runs/{RUN_ID}/events":
            return httpx.Response(
                200,
                json={
                    "items": [ev_root, ev_other, ev_verified],
                    "has_more": False,
                    "resume_cursor": "cur-2",
                },
            )
        return httpx.Response(404, json=_problem(404, "route_not_found", "missing"))

    http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    async with AsyncSynthClient(
        "fixture", base_url="http://127.0.0.1:9", http_client=http
    ) as client:
        polled = await events.poll_events(
            client,
            {
                "event": "swarms.run.progress",
                "input": {"run_id": RUN_ID, "objective_id": "root_cause"},
            },
        )
        matched = polled["events"]
        assert isinstance(matched, list)
        kinds: list[JsonValue] = []
        for item in matched:
            assert isinstance(item, dict)
            payload = item.get("payload")
            assert isinstance(payload, dict)
            kinds.append(payload["kind"])
        assert kinds == ["objective.created", "objective.verified"]

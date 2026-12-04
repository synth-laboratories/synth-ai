"""Deterministic loopback Core HTTP+SSE server for built-wheel stdio MCP objective tests."""

from __future__ import annotations

import hashlib
import json
import socket
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import uvicorn
from pydantic import JsonValue
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from starlette.requests import Request


def json_records(value: JsonValue) -> list[dict[str, JsonValue]]:
    assert isinstance(value, list)
    out: list[dict[str, JsonValue]] = []
    for item in value:
        assert isinstance(item, dict)
        out.append(item)
    return out


VALID_KEY = "sk_wheel_mcp_read_key"
NO_SWARMS_READ_KEY = "sk_wheel_mcp_account_only"
FOREIGN_ORG_KEY = "sk_wheel_mcp_foreign_org"

RUN_ID_MIXED = "run_MMMMMMMMMMMMMMMMMMMMMM"
RUN_ID_EMPTY = "run_EEEEEEEEEEEEEEEEEEEEEE"
RUN_ID_UNAVAILABLE = "run_UUUUUUUUUUUUUUUUUUUUUU"

OUT_ID_VERIFIED = "out_AAAAAAAAAAAAAAAAAAAAAA"
OUT_ID_TAMPERED = "out_BBBBBBBBBBBBBBBBBBBBBB"
REV_ID_VERIFIED = "rev_AAAAAAAAAAAAAAAAAAAAAA"
REV_ID_TAMPERED = "rev_BBBBBBBBBBBBBBBBBBBBBB"

EVT_10 = "evt_0000000000000000000010"
EVT_11 = "evt_0000000000000000000011"
EVT_12 = "evt_0000000000000000000012"
EVT_13 = "evt_0000000000000000000013"
EVT_14 = "evt_0000000000000000000014"
EVT_15 = "evt_0000000000000000000015"


def _problem(
    status: int, code: str, detail: str, *, retryable: bool | None = None
) -> dict[str, JsonValue]:
    body: dict[str, JsonValue] = {
        "type": f"https://docs.usesynth.ai/errors/{code}",
        "title": code,
        "status": status,
        "instance": "urn:request:wheel-mcp-e2e",
        "outcome": "not_accepted",
        "code": code,
        "service": "synth-backend",
        "stage": "objectives",
        "detail": detail,
    }
    if retryable is not None:
        body["retryable"] = retryable
    return body


@dataclass
class _WheelObjectivesServerState:
    sse_last_event_ids: list[str | None] = field(default_factory=list)
    sse_connections: int = 0
    answer_doc: dict[str, JsonValue] = field(init=False)
    answer_bytes: bytes = field(init=False)
    answer_digest: str = field(init=False)

    def __post_init__(self) -> None:
        self.answer_doc = {
            "schema_version": "synth.objective-answer.v1",
            "objective_id": "root_cause",
            "definition_revision": 2,
            "answer": {
                "text": "Seed 0 stalled due to reward clipping.",
                "by": "worker-1",
                "revision": 1,
                "sources": [{"authority": "rhodes", "record_id": "eval_1"}],
            },
        }
        self.answer_bytes = json.dumps(self.answer_doc).encode("utf-8")
        self.answer_digest = hashlib.sha256(self.answer_bytes).hexdigest()


class LocalObjectivesCoreServer:
    """Deterministic loopback Core HTTP+SSE server exercising SYN-6108/6113/6114/6121 paths."""

    def __init__(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(64)
        self.port = int(self._sock.getsockname()[1])
        self._ready = threading.Event()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.state = _WheelObjectivesServerState()
        self._app = self._build_app()
        self._config = uvicorn.Config(
            self._app, host="127.0.0.1", port=self.port, log_level="error"
        )
        self._server = uvicorn.Server(self._config)
        self._thread = threading.Thread(
            target=self._server.run,
            kwargs={"sockets": [self._sock]},
            name="wheel-mcp-objectives",
            daemon=True,
        )

    def _oeq_record(self) -> dict[str, JsonValue]:
        return {
            "id": "root_cause",
            "kind": "oeq",
            "title": "Root cause of seed 0 plateau",
            "statement": "Explain why starter policy stalls on seed 0.",
            "required": True,
            "criteria": ["Cite exact rollout receipt digests"],
            "state": "verified",
            "definition_revision": 2,
            "evidence_requirements": ["rhodes_rollout_receipt"],
            "deliverable_requirements": ["objective_answer_json"],
            "derived_from": ["root_cause"],
            "coverage_guidance_ids": ["root_cause"],
            "not_applicable_reason": None,
            "metric": None,
            "metric_state": None,
            "claims": [
                {
                    "id": "clm_1",
                    "kind": "achievement",
                    "percent_complete": 100,
                    "summary": "Identified reward clipping root cause.",
                    "by": "worker-1",
                    "observed_at": "2026-11-30T14:01:00Z",
                }
            ],
            "verdict": {
                "id": "verd_1",
                "decision": "verified",
                "by": "reviewer-1",
                "score": 9700,
                "reason": "Supported by signed rollout receipt.",
                "definition_revision": 2,
                "claim_ids": ["clm_1"],
                "evidence": [
                    {
                        "authority": "rhodes",
                        "kind": "evaluation_attestation",
                        "record_id": "eval_" + "a" * 40,
                        "revision": "1",
                        "digest_sha256": self.state.answer_digest,
                    }
                ],
            },
            "answer": {
                "revision": 1,
                "definition_revision": 2,
                "text": "Seed 0 stalled due to reward clipping.",
                "by": "worker-1",
                "sources": [
                    {
                        "authority": "rhodes",
                        "kind": "evaluation_attestation",
                        "record_id": "eval_" + "a" * 40,
                        "revision": "1",
                        "digest_sha256": self.state.answer_digest,
                    }
                ],
                "export_state": "available",
                "export": {
                    "artifact_id": "art_1",
                    "output_id": OUT_ID_VERIFIED,
                    "digest_sha256": self.state.answer_digest,
                    "definition_revision": 2,
                    "answer_revision": 1,
                },
            },
        }

    def _deo_unsampled_record(self) -> dict[str, JsonValue]:
        return {
            "id": "score_target",
            "kind": "deo",
            "title": "Reach rollout_score >= 0.85",
            "statement": "Achieve mean rollout_score >= 0.85 on pinned seeds.",
            "required": True,
            "criteria": ["rollout_score >= 0.85"],
            "state": "open",
            "definition_revision": 1,
            "evidence_requirements": [],
            "deliverable_requirements": [],
            "derived_from": ["score_target"],
            "coverage_guidance_ids": ["score_target"],
            "not_applicable_reason": None,
            "metric": {
                "name": "rollout_score",
                "direction": "maximize",
                "target": 0.85,
                "source": "rollout_score",
            },
            "metric_state": {
                "current": None,
                "best": None,
                "best_rollout_id": None,
                "best_policy_sha256": None,
                "best_receipt": None,
                "samples": 0,
                "met": False,
                "percent": 0,
            },
            "claims": [],
            "verdict": None,
            "answer": None,
        }

    def _poll_events_pages(self) -> tuple[list[dict[str, JsonValue]], list[dict[str, JsonValue]]]:
        ev_10: dict[str, JsonValue] = {
            "event_id": EVT_10,
            "run_id": RUN_ID_MIXED,
            "sequence": 1,
            "kind": "objective.created",
            "original_kind": "objective.created",
            "usage": None,
            "observed_at": "2026-11-30T14:00:00Z",
            "approval_id": None,
            "payload": {
                "objective_id": "root_cause",
                "objective_revision": 1,
                "kind": "oeq",
                "title": "Root cause",
                "required": True,
            },
        }
        ev_11: dict[str, JsonValue] = {
            "event_id": EVT_11,
            "run_id": RUN_ID_MIXED,
            "sequence": 1,
            "kind": "objective.created",
            "original_kind": "objective.created",
            "usage": None,
            "observed_at": "2026-11-30T14:00:00Z",
            "approval_id": None,
            "payload": {
                "objective_id": "score_target",
                "objective_revision": 1,
                "kind": "deo",
                "title": "Score target",
                "required": True,
            },
        }
        ev_12: dict[str, JsonValue] = {
            "event_id": EVT_12,
            "run_id": RUN_ID_MIXED,
            "sequence": 2,
            "kind": "objective.revision_approved",
            "original_kind": "objective.revision_approved",
            "usage": None,
            "observed_at": "2026-11-30T14:00:05Z",
            "approval_id": None,
            "payload": {
                "objective_id": "root_cause",
                "objective_revision": 2,
                "approved": True,
                "by": "reviewer-1",
            },
        }
        ev_13: dict[str, JsonValue] = {
            "event_id": EVT_13,
            "run_id": RUN_ID_MIXED,
            "sequence": 3,
            "kind": "objective.answered",
            "original_kind": "objective.answered",
            "usage": None,
            "observed_at": "2026-11-30T14:00:10Z",
            "approval_id": None,
            "payload": {
                "objective_id": "root_cause",
                "objective_revision": 2,
                "answer_revision": 1,
                "export_state": "pending",
                "by": "worker-1",
            },
        }
        ev_14: dict[str, JsonValue] = {
            "event_id": EVT_14,
            "run_id": RUN_ID_MIXED,
            "sequence": 3,
            "kind": "objective.answer_exported",
            "original_kind": "objective.answer_exported",
            "usage": None,
            "observed_at": "2026-11-30T14:00:10Z",
            "approval_id": None,
            "payload": {
                "objective_id": "root_cause",
                "objective_revision": 2,
                "answer_revision": 1,
                "export_state": "available",
                "output_id": OUT_ID_VERIFIED,
                "digest_sha256": self.state.answer_digest,
            },
        }
        ev_15: dict[str, JsonValue] = {
            "event_id": EVT_15,
            "run_id": RUN_ID_MIXED,
            "sequence": 4,
            "kind": "objective.verified",
            "original_kind": "objective.verified",
            "usage": None,
            "observed_at": "2026-11-30T14:00:15Z",
            "approval_id": None,
            "payload": {
                "objective_id": "root_cause",
                "objective_revision": 2,
                "decision": "verified",
                "by": "reviewer-1",
                "reason": "Verified against signed rollout receipts.",
            },
        }
        # Include an intentional duplicate of ev_10 on page 0 to test same-page dedup.
        return ([ev_10, ev_10, ev_11, ev_12], [ev_13, ev_14, ev_15])

    def _build_app(self) -> Starlette:
        server = self

        def authorize(request: Request) -> JSONResponse | None:
            header = request.headers.get("authorization", "")
            token = header.removeprefix("Bearer ").strip() if header.startswith("Bearer ") else ""
            if token == NO_SWARMS_READ_KEY:
                return JSONResponse(
                    _problem(
                        403,
                        "insufficient_scope",
                        "Credential requires swarms:read scope for objective reads.",
                    ),
                    status_code=403,
                )
            if token == FOREIGN_ORG_KEY:
                return JSONResponse(
                    _problem(404, "run_not_found", "Run not found in caller organization."),
                    status_code=404,
                )
            if token != VALID_KEY:
                return JSONResponse(
                    _problem(401, "api_key_invalid", "Invalid API key."),
                    status_code=401,
                )
            return None

        async def list_objectives(request: Request) -> Response:
            if denied := authorize(request):
                return denied
            run_id = request.path_params["run_id"]
            if run_id == RUN_ID_UNAVAILABLE:
                return JSONResponse(
                    _problem(
                        503,
                        "objectives_unavailable",
                        "Orchestra objective store temporarily unreachable.",
                        retryable=True,
                    ),
                    status_code=503,
                )
            if run_id == RUN_ID_EMPTY:
                return JSONResponse(
                    {
                        "run_id": run_id,
                        "availability": "empty",
                        "revision": 0,
                        "objectives": [],
                        "guidance_coverage": [],
                    }
                )
            if run_id != RUN_ID_MIXED:
                return JSONResponse(_problem(404, "run_not_found", "unknown run"), status_code=404)
            return JSONResponse(
                {
                    "run_id": run_id,
                    "availability": "available",
                    "revision": 9,
                    "review": {
                        "accepted": True,
                        "reason": "All required guidance covered or approved.",
                        "revision": 9,
                        "by": "reviewer-1",
                    },
                    "guidance_coverage": [
                        {
                            "guidance_id": "root_cause",
                            "state": "covered",
                            "objective_ids": ["root_cause"],
                            "by": "planner-1",
                            "priority": "must",
                        },
                        {
                            "guidance_id": "opt_hint",
                            "state": "declined",
                            "objective_ids": [],
                            "reason": "redundant with root_cause",
                            "by": "planner-1",
                            "priority": "must",
                            "waiver_status": "approved",
                            "waiver_approved_by": "reviewer-1",
                            "waiver_reason": "Covered by root_cause analysis.",
                        },
                    ],
                    "objectives": [server._oeq_record(), server._deo_unsampled_record()],
                }
            )

        async def get_objective(request: Request) -> Response:
            if denied := authorize(request):
                return denied
            run_id = request.path_params["run_id"]
            oid = request.path_params["objective_id"]
            if run_id != RUN_ID_MIXED:
                return JSONResponse(_problem(404, "run_not_found", "unknown run"), status_code=404)
            if oid == "root_cause":
                rec = server._oeq_record()
                return JSONResponse(
                    {
                        "run_id": run_id,
                        "revision": 9,
                        "objective": rec,
                        "verdict_history": [rec["verdict"]],
                        "history": [
                            {
                                "revision": 1,
                                "event_kind": "objective.created",
                                "objective_id": "root_cause",
                                "actor_id": "planner-1",
                                "observed_at": "2026-11-30T14:00:00Z",
                            },
                            {
                                "revision": 9,
                                "event_kind": "objective.verified",
                                "objective_id": "root_cause",
                                "actor_id": "reviewer-1",
                                "observed_at": "2026-11-30T14:00:15Z",
                            },
                        ],
                        "history_availability": "available",
                        "history_truncated": False,
                    }
                )
            if oid == "score_target":
                return JSONResponse(
                    {
                        "run_id": run_id,
                        "revision": 9,
                        "objective": server._deo_unsampled_record(),
                        "verdict_history": [],
                        "history": [],
                        "history_availability": "empty",
                        "history_truncated": False,
                    }
                )
            if oid == "pending_q":
                rec = server._oeq_record()
                rec["id"] = "pending_q"
                rec["answer"] = {
                    "revision": 1,
                    "definition_revision": 2,
                    "text": "Draft answer awaiting export.",
                    "by": "worker-1",
                    "sources": [],
                    "export_state": "pending",
                    "export": None,
                }
                return JSONResponse({"run_id": run_id, "revision": 9, "objective": rec})
            if oid == "superseded_q":
                rec = server._oeq_record()
                rec["id"] = "superseded_q"
                rec["definition_revision"] = 3
                rec["answer"] = {
                    "revision": 1,
                    "definition_revision": 2,
                    "text": "Stale answer for revision 2.",
                    "by": "worker-1",
                    "sources": [],
                    "export_state": "available",
                    "export": None,
                }
                return JSONResponse({"run_id": run_id, "revision": 9, "objective": rec})
            if oid == "tampered_q":
                rec = server._oeq_record()
                rec["id"] = "tampered_q"
                rec["answer"] = {
                    "revision": 1,
                    "definition_revision": 2,
                    "text": "",
                    "by": "worker-1",
                    "sources": [],
                    "export_state": "available",
                    "export": {
                        "artifact_id": "art_bad",
                        "output_id": OUT_ID_TAMPERED,
                        "digest_sha256": "f" * 64,
                        "definition_revision": 2,
                        "answer_revision": 1,
                    },
                }
                return JSONResponse({"run_id": run_id, "revision": 9, "objective": rec})
            return JSONResponse(
                _problem(404, "objective_not_found", f"objective {oid} not found"),
                status_code=404,
            )

        async def get_output(request: Request) -> Response:
            if denied := authorize(request):
                return denied
            run_id = request.path_params["run_id"]
            output_id = request.path_params["output_id"]
            if output_id == OUT_ID_VERIFIED:
                return JSONResponse(
                    {
                        "run_id": run_id,
                        "output_id": OUT_ID_VERIFIED,
                        "state": "available",
                        "filename": "objective-root_cause.json",
                        "reference": {
                            "revision_id": REV_ID_VERIFIED,
                            "digest_sha256": server.state.answer_digest,
                            "byte_size": str(len(server.state.answer_bytes)),
                            "media_type": "application/json",
                        },
                    }
                )
            if output_id == OUT_ID_TAMPERED:
                return JSONResponse(
                    {
                        "run_id": run_id,
                        "output_id": OUT_ID_TAMPERED,
                        "state": "available",
                        "filename": "objective-tampered_q.json",
                        "reference": {
                            "revision_id": REV_ID_TAMPERED,
                            "digest_sha256": "f" * 64,
                            "byte_size": "17",
                            "media_type": "application/json",
                        },
                    }
                )
            return JSONResponse(_problem(404, "output_not_found", "missing"), status_code=404)

        async def get_output_content(request: Request) -> Response:
            if denied := authorize(request):
                return denied
            output_id = request.path_params["output_id"]
            if output_id == OUT_ID_VERIFIED:
                return Response(
                    content=server.state.answer_bytes,
                    status_code=200,
                    media_type="application/json",
                    headers={
                        "X-Synth-Revision-Id": REV_ID_VERIFIED,
                        "X-Synth-Digest-Sha256": server.state.answer_digest,
                    },
                )
            if output_id == OUT_ID_TAMPERED:
                return Response(
                    content=b'{"tampered":true}',
                    status_code=200,
                    media_type="application/json",
                    headers={
                        "X-Synth-Revision-Id": REV_ID_TAMPERED,
                        "X-Synth-Digest-Sha256": "f" * 64,
                    },
                )
            return JSONResponse(_problem(404, "output_not_found", "missing"), status_code=404)

        async def list_events(request: Request) -> Response:
            if denied := authorize(request):
                return denied
            run_id = request.path_params["run_id"]
            if run_id != RUN_ID_MIXED:
                return JSONResponse(_problem(404, "run_not_found", "unknown run"), status_code=404)

            page0, page1 = server._poll_events_pages()
            if "text/event-stream" not in request.headers.get("accept", ""):
                cursor = request.query_params.get("cursor")
                if cursor == "expired":
                    return JSONResponse(
                        _problem(410, "cursor_expired", "event cursor expired"),
                        status_code=410,
                    )
                if cursor is None:
                    return JSONResponse(
                        {
                            "items": page0,
                            "has_more": True,
                            "next_cursor": "page-1",
                            "resume_cursor": "page-1",
                        }
                    )
                if cursor == "page-1":
                    return JSONResponse(
                        {
                            "items": page1,
                            "has_more": False,
                            "resume_cursor": "page-end",
                        }
                    )
                if cursor == "page-end":
                    return JSONResponse(
                        {
                            "items": [],
                            "has_more": False,
                            "resume_cursor": "page-end",
                        }
                    )
                return JSONResponse(
                    _problem(422, "invalid_cursor", "unknown cursor"),
                    status_code=422,
                )

            last_event_id = request.headers.get("last-event-id")
            server.state.sse_connections += 1
            conn_num = server.state.sse_connections
            server.state.sse_last_event_ids.append(last_event_id)
            ev_10 = page0[0]
            ev_11 = page0[2]
            ev_15 = page1[2]

            async def sse() -> AsyncGenerator[bytes, None]:
                if conn_num == 1:
                    # Emit sibling 1 without `id:` (uncommitted same-sequence boundary),
                    # then trigger retryable handoff error so client reconnects mid-sequence.
                    yield f"event: event\ndata: {json.dumps(ev_10)}\n\n".encode()
                    err = _problem(
                        503,
                        "event_owner_unavailable",
                        "owner handoff mid-sequence",
                        retryable=True,
                    )
                    yield f"event: error\ndata: {json.dumps(err)}\n\n".encode()
                    return
                # Reconnect replays sibling 1 (no `id:`), then commits atomic boundary on sibling 2 (`id: 1`).
                yield f"event: event\ndata: {json.dumps(ev_10)}\n\n".encode()
                yield f"id: 1\nevent: event\ndata: {json.dumps(ev_11)}\n\n".encode()
                yield f"id: 2\nevent: event\ndata: {json.dumps(ev_15)}\n\n".encode()
                milestone = {
                    "milestone": "cleanup_complete",
                    "run_id": RUN_ID_MIXED,
                    "state": "completed",
                    "execution_closed": True,
                    "accounting_final": True,
                    "cleanup_complete": True,
                    "result_available": True,
                    "failure": None,
                    "final": True,
                }
                yield f"id: 2.3\nevent: milestone\ndata: {json.dumps(milestone)}\n\n".encode()

            return StreamingResponse(sse(), media_type="text/event-stream")

        ready = self._ready

        @asynccontextmanager
        async def lifespan(_app: Starlette) -> AsyncGenerator[None, None]:
            ready.set()
            yield

        return Starlette(
            lifespan=lifespan,
            routes=[
                Route("/v1/runs/{run_id}/objectives", list_objectives, methods=["GET"]),
                Route(
                    "/v1/runs/{run_id}/objectives/{objective_id}", get_objective, methods=["GET"]
                ),
                Route("/v1/runs/{run_id}/outputs/{output_id}", get_output, methods=["GET"]),
                Route(
                    "/v1/runs/{run_id}/outputs/{output_id}/content",
                    get_output_content,
                    methods=["GET"],
                ),
                Route("/v1/runs/{run_id}/events", list_events, methods=["GET"]),
            ],
        )

    def start(self) -> None:
        # The socket is already bound and listening, so early connects queue in the backlog.
        self._thread.start()
        if not self._ready.wait(timeout=10.0):
            raise RuntimeError("LocalObjectivesCoreServer failed to start within 10s")

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10.0)
        self._sock.close()

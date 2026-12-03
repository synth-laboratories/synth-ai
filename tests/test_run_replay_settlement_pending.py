"""Core's 503 run_replay_settlement_pending on objective reads (SYN-6124, Core 54eef36c).

The refusal is typed, carries Core's delay (body `retry_after_ms` first, then the
`Retry-After` header), and the objective-read retry loops honour that delay within the
RetryPolicy's attempts and deadline.
"""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING

import httpx
import pytest
from pydantic import JsonValue

from synth_ai import (
    AsyncSynthClient,
    ObjectivesReadStatus,
    RetryPolicy,
    RunReplaySettlementPendingError,
    cli,
)
from synth_ai.diagnostics import DiagnosticPhase, OperationDiagnostic, RetrySuppressedReason
from synth_ai.errors import UpstreamUnavailableError

if TYPE_CHECKING:
    from pathlib import Path

RUN_ID = "run_AAAAAAAAAAAAAAAAAAAAAA"
OBJECTIVES = f"/v1/runs/{RUN_ID}/objectives"
BASE = "http://127.0.0.1:9"


def pending(retry_after_ms: int | None, header: str | None) -> httpx.Response:
    """The contract's RunReplaySettlementPending example, with the delay varied."""
    body: dict[str, JsonValue] = {
        "type": "https://docs.usesynth.ai/errors/run_replay_settlement_pending",
        "title": "Service Unavailable",
        "status": 503,
        "detail": "The run's history is being settled; read again after Retry-After.",
        "instance": "urn:request:example",
        "code": "run_replay_settlement_pending",
        "service": "synth-backend",
        "stage": "orchestra_objectives",
        "upstream_status": 503,
        "upstream_service": "orchestra",
        "upstream_code": "replay_epoch_settlement_pending",
        "cause": "replay_epoch_settlement_pending",
        "outcome": "not_accepted",
        "retryable": True,
    }
    if retry_after_ms is not None:
        body["retry_after_ms"] = retry_after_ms
    headers = {} if header is None else {"Retry-After": header}
    return httpx.Response(503, headers=headers, json=body)


OBJECTIVE = {
    "id": "q-root-cause",
    "kind": "oeq",
    "title": "Identify dominant failure mode",
    "statement": "Which failure mode causes most episode aborts?",
    "required": True,
    "criteria": ["Cite verified trace IDs"],
    "state": "open",
    "definition_revision": 1,
    "derived_from": [],
    "guidance_priority": "must",
    "answer_export": {
        "state": "pending",
        "objective_id": "q-root-cause",
        "definition_revision": 1,
        "reason": "export_in_progress",
    },
    "metric": None,
    "metric_state": None,
    "claims": [],
    "verdict": None,
}
LISTED_EMPTY = {
    "run_id": RUN_ID,
    "availability": "empty",
    "revision": 0,
    "review": None,
    "objectives": [],
    "guidance_coverage": [],
}


def scripted(*responses: httpx.Response) -> tuple[list[httpx.Request], httpx.AsyncClient]:
    """Answer each objective read with the next scripted response, repeating the last."""
    requests: list[httpx.Request] = []
    queue = list(responses)

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return requests, httpx.AsyncClient(transport=httpx.MockTransport(handle))


def no_jitter(*, attempts: int, deadline: float) -> RetryPolicy:
    return RetryPolicy(
        attempts=attempts, deadline_seconds=deadline, backoff_seconds=0, jitter_seconds=0
    )


@pytest.mark.parametrize(
    ("body_ms", "header", "delay", "advised_ms", "advised_seconds"),
    [
        (5000, "5", 5.0, 5000, 5),  # Core's normal answer: body and header agree
        (None, "7", 7.0, 7000, 7),  # header only
        (1500, None, 1.5, 1500, 2),  # body only: the precise delay, not backoff
    ],
)
async def test_pending_delay_beyond_deadline_raises_typed_without_sleeping(
    body_ms: int | None, header: str | None, delay: float, advised_ms: int, advised_seconds: int
) -> None:
    diagnostics: list[OperationDiagnostic] = []
    requests, http = scripted(pending(body_ms, header))
    started = time.monotonic()
    async with AsyncSynthClient(
        "fixture",
        base_url=BASE,
        http_client=http,
        retry_policy=no_jitter(attempts=3, deadline=1.0),
        diagnostic_hook=diagnostics.append,
    ) as client:
        with pytest.raises(RunReplaySettlementPendingError) as caught:
            await client.swarms.list_objectives(RUN_ID)
    assert time.monotonic() - started < 1.0
    assert len(requests) == 1
    error = caught.value
    assert isinstance(error, UpstreamUnavailableError)
    assert error.code == "run_replay_settlement_pending"
    assert error.status == 503
    assert error.outcome == "not_accepted"
    assert error.problem.retryable is True
    assert error.problem.upstream_code == "replay_epoch_settlement_pending"
    assert error.retry_after_ms == advised_ms
    assert error.retry_after_seconds == advised_seconds
    suppressed = [d.retry_suppressed for d in diagnostics if d.retry_suppressed is not None]
    assert len(suppressed) == 1
    assert suppressed[0].reason is RetrySuppressedReason.DEADLINE_EXCEEDED
    assert suppressed[0].delay_seconds == delay


async def test_pending_list_read_waits_body_delay_then_reads() -> None:
    diagnostics: list[OperationDiagnostic] = []
    # The header (2 s) would blow the 1.5 s deadline; the body's 50 ms is the advice used.
    requests, http = scripted(pending(50, "2"), httpx.Response(200, json=LISTED_EMPTY))
    started = time.monotonic()
    async with AsyncSynthClient(
        "fixture",
        base_url=BASE,
        http_client=http,
        retry_policy=no_jitter(attempts=3, deadline=1.5),
        diagnostic_hook=diagnostics.append,
    ) as client:
        listed = await client.swarms.list_objectives(RUN_ID)
    elapsed = time.monotonic() - started
    assert listed.read_status is ObjectivesReadStatus.OK
    assert not listed.objectives
    assert len(requests) == 2
    assert 0.05 <= elapsed < 1.0
    assert [d.phase for d in diagnostics].count(DiagnosticPhase.RETRY) == 1


async def test_pending_answer_read_honours_body_delay_and_attempt_bound() -> None:
    # get_objective_answer reads through the objective-route GET loop (_get_json).
    requests, http = scripted(
        pending(200, None), httpx.Response(200, json={"objective": OBJECTIVE})
    )
    started = time.monotonic()
    async with AsyncSynthClient(
        "fixture", base_url=BASE, http_client=http, retry_policy=no_jitter(attempts=3, deadline=5)
    ) as client:
        export = await client.swarms.get_objective_answer(RUN_ID, "q-root-cause")
    assert export.reason == "export_in_progress"
    assert len(requests) == 2
    assert time.monotonic() - started >= 0.2

    always, http = scripted(pending(10, "1"))
    async with AsyncSynthClient(
        "fixture", base_url=BASE, http_client=http, retry_policy=no_jitter(attempts=2, deadline=5)
    ) as client:
        with pytest.raises(RunReplaySettlementPendingError) as caught:
            await client.swarms.get_objective_answer(RUN_ID, "q-root-cause")
    assert len(always) == 2
    assert caught.value.retry_after_ms == 10


def test_cli_reports_pending_code_and_delay(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SYNTH_API_KEY", "fixture")
    monkeypatch.setenv("SYNTH_AUTH_FILE", str(tmp_path / "absent.json"))
    _, http = scripted(pending(5000, "5"))
    code = cli.main(
        ["--base-url", BASE, "objectives", RUN_ID, "--json"],
        http_client=http,
        retry_policy=no_jitter(attempts=2, deadline=1.0),
    )
    assert code == cli.EXIT_SERVER_REFUSAL
    document = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert document["code"] == "run_replay_settlement_pending"
    assert document["retryable"] is True
    assert document["outcome"] == "not_accepted"
    assert document["retry_after_ms"] == 5000
    assert document["retry_after_seconds"] == 5

"""Run read `objectives_read: pending` and events 503 settlement pending (SYN-6124, Core 93ce9818).

While Orchestra settles a run's replay history, `GET /v1/runs/{id}` succeeds with
`objectives_read: "pending"` plus `objectives_retry_after_ms`, and `GET /v1/runs/{id}/events`
answers the typed 503 `run_replay_settlement_pending`. Pending is never an authoritative
empty ledger and never "unavailable": readers wait Core's delay within the RetryPolicy.
"""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING

import httpx
import pytest
from pydantic import JsonValue
from test_objectives_surfaces import _oeq_objective, _snapshot
from test_run_replay_settlement_pending import BASE, RUN_ID, no_jitter, pending

from synth_ai import (
    AsyncSynthClient,
    ObjectivesReadStatus,
    RunReplaySettlementPendingError,
    cli,
)
from synth_ai._generated.models import RunSnapshot
from synth_ai.mcp import events as mcp_events
from synth_ai.mcp._events_catalog import EventError
from synth_ai.objectives import objectives_read_from_payload, objectives_read_from_snapshot

if TYPE_CHECKING:
    from pathlib import Path

RUN = f"/v1/runs/{RUN_ID}"
ROUTE_ABSENT: dict[str, JsonValue] = {
    "type": "about:blank",
    "title": "route_not_found",
    "status": 404,
    "detail": "older server",
    "instance": "urn:test",
    "code": "route_not_found",
    "service": "synth-backend",
    "stage": "route",
    "outcome": "not_accepted",
}
EVENT: dict[str, JsonValue] = {
    "event_id": "evt_AAAAAAAAAAAAAAAAAAAAAA",
    "run_id": RUN_ID,
    "sequence": 13,
    "kind": "progress",
    "original_kind": "progress",
    "usage": None,
    "observed_at": "2026-12-03T00:00:00Z",
    "approval_id": None,
}


def settling_snapshot(retry_after_ms: int) -> dict[str, JsonValue]:
    return _snapshot(objectives_read="pending", objectives_retry_after_ms=retry_after_ms)


def test_pending_run_read_projects_typed_pending_not_an_empty_ledger() -> None:
    read = objectives_read_from_snapshot(RunSnapshot.model_validate(settling_snapshot(1500)))
    assert read.read_status is ObjectivesReadStatus.PENDING
    assert read.retry_after_ms == 1500
    assert read.unavailable_reason == "run_replay_settlement_pending"
    assert read.objectives == []

    payload = objectives_read_from_payload(
        RUN_ID, {"objectives_read": "pending", "objectives_retry_after_ms": 250}
    )
    assert payload.read_status is ObjectivesReadStatus.PENDING
    assert payload.retry_after_ms == 250


def snapshot_server(
    *run_reads: dict[str, JsonValue],
) -> tuple[list[float], httpx.AsyncClient]:
    """Objective routes absent (older server); each run read answers the next scripted body."""
    reads: list[float] = []
    queue = list(run_reads)

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith(f"{RUN}/objectives"):
            return httpx.Response(404, json=ROUTE_ABSENT)
        assert request.url.path == RUN
        reads.append(time.monotonic())
        return httpx.Response(200, json=queue.pop(0) if len(queue) > 1 else queue[0])

    return reads, httpx.AsyncClient(transport=httpx.MockTransport(handle))


async def test_snapshot_objectives_wait_pending_delay_then_read() -> None:
    reads, http = snapshot_server(settling_snapshot(50), _snapshot(objectives=[_oeq_objective()]))
    async with AsyncSynthClient(
        "fixture", base_url=BASE, http_client=http, retry_policy=no_jitter(attempts=3, deadline=5)
    ) as client:
        listed = await client.swarms.list_objectives(RUN_ID)
    assert listed.read_status is ObjectivesReadStatus.OK
    assert [item.id for item in listed.objectives] == ["q-root-cause"]
    assert len(reads) == 2
    assert 0.05 <= reads[1] - reads[0] < 1.0


async def test_snapshot_objectives_pending_stays_typed_within_retry_bounds() -> None:
    # A delay past the deadline is not slept: one run read, typed PENDING with the delay.
    reads, http = snapshot_server(settling_snapshot(5000))
    started = time.monotonic()
    async with AsyncSynthClient(
        "fixture", base_url=BASE, http_client=http, retry_policy=no_jitter(attempts=3, deadline=1)
    ) as client:
        listed = await client.swarms.list_objectives(RUN_ID)
        assert listed.read_status is ObjectivesReadStatus.PENDING
        assert listed.retry_after_ms == 5000
        with pytest.raises(RunReplaySettlementPendingError) as caught:
            await client.swarms.get_objective(RUN_ID, "q-root-cause")
    assert len(reads) == 2  # one per call
    assert time.monotonic() - started < 1.0
    assert caught.value.status == 503
    assert caught.value.problem.retryable is True
    assert caught.value.retry_after_ms == 5000
    assert caught.value.retry_after_seconds == 5

    # Attempts spent: each attempt waited the advice, then the PENDING read is returned.
    spent, http = snapshot_server(settling_snapshot(10))
    async with AsyncSynthClient(
        "fixture", base_url=BASE, http_client=http, retry_policy=no_jitter(attempts=2, deadline=5)
    ) as client:
        listed = await client.swarms.list_objectives(RUN_ID)
    assert listed.read_status is ObjectivesReadStatus.PENDING
    assert len(spent) == 2


async def test_events_page_retries_settlement_pending() -> None:
    requests: list[float] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(time.monotonic())
        if len(requests) == 1:
            return pending(50, "2")
        page = {"has_more": False, "next_cursor": None, "items": [EVENT], "resume_cursor": None}
        return httpx.Response(200, json=page)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    async with AsyncSynthClient(
        "fixture", base_url=BASE, http_client=http, retry_policy=no_jitter(attempts=2, deadline=5)
    ) as client:
        page = await client.swarms.events(RUN_ID)
    assert [item.event_id for item in page.items] == [EVENT["event_id"]]
    assert 0.05 <= requests[1] - requests[0] < 1.0


def feed_server(refusals: int, body_ms: int, header: str) -> tuple[list[float], httpx.AsyncClient]:
    """The SSE open answers `refusals` settlement-pending 503s, then one event; the run closes."""
    opens: list[float] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.headers.get("accept") != "text/event-stream":
            return httpx.Response(200, json=_snapshot(execution_closed=True))
        opens.append(time.monotonic())
        if len(opens) <= refusals:
            return pending(body_ms, header)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            text="id: 13\ndata: " + json.dumps(EVENT) + "\n\n",
        )

    return opens, httpx.AsyncClient(transport=httpx.MockTransport(handle))


async def test_follow_reconnects_after_settlement_pending_delay() -> None:
    # Body 200 ms wins over the 1 s header; zero backoff proves the floor is Core's advice.
    opens, http = feed_server(1, 200, "1")
    async with AsyncSynthClient(
        "fixture", base_url=BASE, http_client=http, retry_policy=no_jitter(attempts=3, deadline=5)
    ) as client:
        received = [item.event_id async for item in client.swarms.follow(RUN_ID)]
    assert received == [EVENT["event_id"]]
    assert len(opens) == 2
    assert 0.2 <= opens[1] - opens[0] < 1.0


@pytest.mark.parametrize(
    ("attempts", "deadline", "body_ms", "opens_expected"),
    [
        (2, 5.0, 10, 2),  # attempts spent
        (3, 1.0, 5000, 1),  # advice past the deadline: not slept
    ],
)
async def test_follow_surfaces_typed_pending_when_bounds_are_spent(
    attempts: int, deadline: float, body_ms: int, opens_expected: int
) -> None:
    opens, http = feed_server(10, body_ms, "5")
    started = time.monotonic()
    async with AsyncSynthClient(
        "fixture",
        base_url=BASE,
        http_client=http,
        retry_policy=no_jitter(attempts=attempts, deadline=deadline),
    ) as client:
        with pytest.raises(RunReplaySettlementPendingError) as caught:
            _ = [item async for item in client.swarms.follow(RUN_ID)]
    assert len(opens) == opens_expected
    assert time.monotonic() - started < 1.0
    assert caught.value.retry_after_ms == body_ms
    assert caught.value.checkpoint is not None


async def test_mcp_event_poll_keeps_code_retryable_and_delay() -> None:
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: pending(1500, "2")))
    async with AsyncSynthClient(
        "fixture", base_url=BASE, http_client=http, retry_policy=no_jitter(attempts=1, deadline=5)
    ) as client:
        with pytest.raises(EventError) as caught:
            await mcp_events.poll_events(
                client, {"event": "swarms.run.progress", "input": {"run_id": RUN_ID}}
            )
    assert caught.value.data == {
        "code": "run_replay_settlement_pending",
        "retryable": True,
        "retry_after_ms": 1500,
    }


def test_cli_status_surfaces_pending_and_delay(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SYNTH_API_KEY", "fixture")
    monkeypatch.setenv("SYNTH_AUTH_FILE", str(tmp_path / "absent.json"))

    def run(*extra: str) -> str:
        http = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json=settling_snapshot(1500))
            )
        )
        assert cli.main(["--base-url", BASE, "status", RUN_ID, *extra], http_client=http) == 0
        return capsys.readouterr().out

    assert "objectives: pending (retry after 1500 ms)" in run()
    document = json.loads(run("--json"))
    assert document["objectives_read"] == "pending"
    assert document["objectives_retry_after_ms"] == 1500

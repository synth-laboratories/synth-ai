"""Core's final 422 run_replay_epoch_unsettled and `objectives_read: unsettled` (SYN-6124, Core 95f43e4f).

No replay epoch the current code knows reproduces the run's stored history. The refusal
is final (`retryable: false`): every SDK reader stops at once with the typed error and
its candidates, the run read projects UNSETTLED (never an OK empty ledger), and the CLI
and MCP surfaces name the candidates.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import httpx
import pytest
from pydantic import JsonValue
from test_objectives_read_pending import EVENT, ROUTE_ABSENT, RUN
from test_objectives_surfaces import _snapshot
from test_run_replay_settlement_pending import BASE, RUN_ID, no_jitter

from synth_ai import (
    AsyncSynthClient,
    ObjectivesReadStatus,
    RunReplayEpochUnsettledError,
    cli,
)
from synth_ai._generated.models import RunSnapshot
from synth_ai.errors import InvalidRequestError
from synth_ai.mcp import events as mcp_events
from synth_ai.mcp._events_catalog import EventError
from synth_ai.objectives import objectives_read_from_payload, objectives_read_from_snapshot

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

CANDIDATES = ["pre_syn6124", "syn6124_row1"]


def unsettled_body(candidates: list[str] | None) -> dict[str, JsonValue]:
    """The contract's RunReplayEpochUnsettled example; candidates absent when None."""
    body: dict[str, JsonValue] = {
        "type": "https://docs.usesynth.ai/errors/run_replay_epoch_unsettled",
        "title": "Unprocessable Entity",
        "status": 422,
        "detail": "No replay epoch the current code knows reproduces this run's stored history, "
        "so it cannot be replayed; rereading does not change this.",
        "instance": "urn:request:example",
        "code": "run_replay_epoch_unsettled",
        "service": "synth-backend",
        "stage": "orchestra_objectives",
        "upstream_status": 422,
        "upstream_service": "orchestra",
        "upstream_code": "replay_epoch_unsettled",
        "cause": "replay_epoch_unsettled",
        "outcome": "not_accepted",
        "retryable": False,
    }
    if candidates is not None:
        body["replay_epoch_candidates"] = list(candidates)
    return body


def unsettled(candidates: list[str] | None = CANDIDATES) -> httpx.Response:
    return httpx.Response(422, json=unsettled_body(candidates))


def counting(
    handler: Callable[[httpx.Request], httpx.Response],
) -> tuple[list[str], httpx.AsyncClient]:
    seen: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return handler(request)

    return seen, httpx.AsyncClient(transport=httpx.MockTransport(handle))


def test_unsettled_run_read_projects_typed_unsettled_not_an_empty_ledger() -> None:
    snapshot = RunSnapshot.model_validate(_snapshot(objectives_read="unsettled"))
    read = objectives_read_from_snapshot(snapshot)
    assert read.read_status is ObjectivesReadStatus.UNSETTLED
    assert read.unavailable_reason == "run_replay_epoch_unsettled"
    assert read.objectives == []
    payload = objectives_read_from_payload(RUN_ID, {"objectives_read": "unsettled"})
    assert payload.read_status is ObjectivesReadStatus.UNSETTLED


@pytest.mark.parametrize("candidates", [CANDIDATES, None])
@pytest.mark.parametrize(
    "read",
    [
        lambda client: client.swarms.list_objectives(RUN_ID),
        lambda client: client.swarms.get_objective(RUN_ID, "q-root-cause"),
        lambda client: client.swarms.events(RUN_ID),
    ],
    ids=["objectives", "objective", "events"],
)
async def test_unsettled_read_is_typed_final_and_never_retried(
    read: Callable[[AsyncSynthClient], Awaitable[object]], candidates: list[str] | None
) -> None:
    seen, http = counting(lambda _: unsettled(candidates))
    async with AsyncSynthClient(
        "fixture", base_url=BASE, http_client=http, retry_policy=no_jitter(attempts=3, deadline=5)
    ) as client:
        with pytest.raises(RunReplayEpochUnsettledError) as caught:
            await read(client)
    assert len(seen) == 1
    error = caught.value
    assert isinstance(error, InvalidRequestError)
    assert (error.code, error.status, error.problem.retryable) == (
        "run_replay_epoch_unsettled",
        422,
        False,
    )
    assert error.replay_epoch_candidates == tuple(candidates or ())


async def test_snapshot_unsettled_lists_unsettled_and_refuses_one_objective() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith(f"{RUN}/objectives"):
            return httpx.Response(404, json=ROUTE_ABSENT)
        return httpx.Response(200, json=_snapshot(objectives_read="unsettled"))

    seen, http = counting(handle)
    async with AsyncSynthClient(
        "fixture", base_url=BASE, http_client=http, retry_policy=no_jitter(attempts=3, deadline=5)
    ) as client:
        listed = await client.swarms.list_objectives(RUN_ID)
        assert listed.read_status is ObjectivesReadStatus.UNSETTLED
        with pytest.raises(RunReplayEpochUnsettledError) as caught:
            await client.swarms.get_objective(RUN_ID, "q-root-cause")
    assert seen.count(RUN) == 2  # one run read per call: unsettled is never re-read
    assert caught.value.status == 422
    assert caught.value.problem.retryable is False
    assert caught.value.replay_epoch_candidates == ()


def feed_server(refusal: Callable[[], httpx.Response]) -> tuple[list[str], httpx.AsyncClient]:
    """The SSE open answers `refusal`; the run read says the run is still running."""

    def handle(request: httpx.Request) -> httpx.Response:
        if request.headers.get("accept") == "text/event-stream":
            return refusal()
        return httpx.Response(200, json=_snapshot(objectives_read="unsettled"))

    return counting(handle)


def in_stream() -> httpx.Response:
    """One event, then the final refusal as an in-stream `event: error` frame."""
    problem = {**unsettled_body(CANDIDATES), "last_event_id": "13"}
    frames = f"id: 13\ndata: {json.dumps(EVENT)}\n\nevent: error\ndata: {json.dumps(problem)}\n\n"
    return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=frames)


async def observe(client: AsyncSynthClient, reader: str) -> None:
    if reader == "follow":
        _ = [item async for item in client.swarms.follow(RUN_ID)]
    else:
        await client.swarms.wait(RUN_ID, timeout=5, poll_interval=0.01)


@pytest.mark.parametrize("refusal", [unsettled, in_stream], ids=["open", "in_stream"])
@pytest.mark.parametrize("reader", ["follow", "wait"])
async def test_follow_and_wait_stop_at_once_on_unsettled(
    refusal: Callable[[], httpx.Response], reader: str
) -> None:
    seen, http = feed_server(refusal)
    async with AsyncSynthClient(
        "fixture", base_url=BASE, http_client=http, retry_policy=no_jitter(attempts=3, deadline=5)
    ) as client:
        with pytest.raises(RunReplayEpochUnsettledError) as caught:
            await observe(client, reader)
    assert seen.count(f"{RUN}/events") == 1
    assert caught.value.replay_epoch_candidates == tuple(CANDIDATES)
    assert caught.value.checkpoint is not None


async def test_mcp_event_poll_carries_candidates_and_final() -> None:
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: unsettled()))
    async with AsyncSynthClient(
        "fixture", base_url=BASE, http_client=http, retry_policy=no_jitter(attempts=3, deadline=5)
    ) as client:
        with pytest.raises(EventError) as caught:
            await mcp_events.poll_events(
                client, {"event": "swarms.run.progress", "input": {"run_id": RUN_ID}}
            )
    assert caught.value.data == {
        "code": "run_replay_epoch_unsettled",
        "retryable": False,
        "replay_epoch_candidates": CANDIDATES,
    }


@pytest.mark.parametrize(
    ("objectives_answer", "line"),
    [
        (unsettled(), "objectives: unsettled (replay epoch candidates: pre_syn6124, syn6124_row1)"),
        (unsettled(None), "objectives: unsettled\n"),
        (httpx.Response(404, json=ROUTE_ABSENT), "objectives: unsettled\n"),
    ],
    ids=["candidates", "no_candidates", "no_objectives_route"],
)
def test_cli_status_names_unsettled_candidates(
    objectives_answer: httpx.Response,
    line: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SYNTH_API_KEY", "fixture")
    monkeypatch.setenv("SYNTH_AUTH_FILE", str(tmp_path / "absent.json"))

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"{RUN}/objectives":
            return objectives_answer
        return httpx.Response(200, json=_snapshot(objectives_read="unsettled"))

    def run(*extra: str) -> tuple[int, str, list[str]]:
        seen, http = counting(handle)
        code = cli.main(["--base-url", BASE, *extra, RUN_ID], http_client=http)
        return code, capsys.readouterr().out, seen

    code, out, seen = run("status")
    assert code == 0
    assert line in out + "\n"
    code, out, seen = run("status", "--json")
    assert (code, json.loads(out)["objectives_read"], seen) == (0, "unsettled", [RUN])


def test_cli_objectives_refusal_names_candidates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SYNTH_API_KEY", "fixture")
    monkeypatch.setenv("SYNTH_AUTH_FILE", str(tmp_path / "absent.json"))
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: unsettled()))
    assert cli.main(["--base-url", BASE, "objectives", RUN_ID], http_client=http) == 4
    err = capsys.readouterr().err
    assert err.startswith("run_replay_epoch_unsettled: ")
    assert "objectives: unsettled (replay epoch candidates: pre_syn6124, syn6124_row1)" in err

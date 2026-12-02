import json

import httpx
import pytest
from test_observer import Feed, client, response
from test_routing_lifecycle import event, snapshot

from synth_ai import AsyncSynthClient
from synth_ai._limits import CHECKPOINT_MAX_EVENTS
from synth_ai._stream import StreamCheckpoint
from synth_ai.errors import ResponseContractError


def frame(item, cursor=None):
    return (
        ("id: " + cursor + "\n" if cursor is not None else "")
        + "data: "
        + json.dumps(item)
        + "\n\n"
    ).encode()


@pytest.mark.parametrize("final_frame", [False, True])
async def test_checkpoint_at_yield_means_received_and_close_releases_connection(
    contract, final_frame
):
    state = snapshot(contract)
    item = event(state["run_id"], "A")
    feed = Feed()
    feed.queue.put_nowait(frame(item, "8" if final_frame else None))
    checkpoint = StreamCheckpoint(run_id=state["run_id"], last_event_id="7")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: response(feed))) as http:
        async with client(http) as api:
            stream = api.swarms.follow(state["run_id"], checkpoint=checkpoint)
            assert (await anext(stream)).event_id == item["event_id"]
            restored = StreamCheckpoint.from_data(checkpoint.to_data())
            assert restored.last_event_id == ("8" if final_frame else "7")
            assert restored.pending_event_ids == (set() if final_frame else {item["event_id"]})
            await stream.aclose()
    assert feed.closed


async def test_restart_partial_expansion_and_committed_duplicate(contract):
    state = snapshot(contract, execution_closed=True)
    one, two = event(state["run_id"], "A"), event(state["run_id"], "B")
    checkpoint = StreamCheckpoint.from_dict(
        {"run_id": state["run_id"], "last_event_id": "7", "pending_event_ids": [one["event_id"]]}
    )
    transcript = frame(one) + frame(two, "8") + frame(two, "8")

    def handle(request):
        if request.headers["accept"] == "text/event-stream":
            assert request.headers["last-event-id"] == "7"
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, content=transcript
            )
        return httpx.Response(200, json=state)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        async with client(http) as api:
            received = [
                item async for item in api.swarms.follow(state["run_id"], checkpoint=checkpoint)
            ]
    assert [item.event_id for item in received] == [two["event_id"]]
    assert checkpoint.last_event_id == "8" and not checkpoint.pending_event_ids


def test_checkpoint_copies_caller_and_serialized_collections():
    owned = {"event-one"}
    checkpoint = StreamCheckpoint(pending_event_ids=owned)
    owned.add("unreceived")
    assert checkpoint.pending_event_ids == {"event-one"}
    data = checkpoint.to_data()
    data.pending_event_ids.append("unsaved")
    assert checkpoint.pending_event_ids == {"event-one"}


async def test_checkpoint_overflow_leaves_recoverable_prior_state(contract):
    state = snapshot(contract)
    checkpoint = StreamCheckpoint(
        run_id=state["run_id"],
        last_event_id="7",
        pending_event_ids={f"received-{i}" for i in range(CHECKPOINT_MAX_EVENTS)},
    )
    prior = checkpoint.to_dict()
    async with (
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    content=frame(event(state["run_id"], "A")),
                )
            )
        ) as http,
        AsyncSynthClient("token", base_url="https://example.test", http_client=http) as api,
    ):
        with pytest.raises(ResponseContractError):
            await anext(api.swarms.follow(state["run_id"], checkpoint=checkpoint))
    assert checkpoint.to_dict() == prior


def _sse_frame(event_type: str, payload: object, cursor: str | None = None) -> bytes:
    lines = [f"event: {event_type}"]
    if cursor is not None:
        lines.append(f"id: {cursor}")
    lines.append("data: " + json.dumps(payload))
    return ("\n".join(lines) + "\n\n").encode()


async def test_state_frames_interspersed_with_events_and_milestones_preserve_cursor(contract):
    snap = snapshot(contract, execution_closed=True)
    run_id = snap["run_id"]
    ev1 = event(run_id, "A")
    ev2_sibling = event(run_id, "B")
    ev2_commit = event(run_id, "C")
    state_running = {
        "run_id": run_id,
        "state": "running",
        "pause": None,
        "pause_expires_at_ms": None,
        "limits_revision": 1,
        "execution_closed": False,
        "accounting_final": False,
        "cleanup_complete": False,
    }
    state_paused = {
        **state_running,
        "state": "paused",
        "pause": {"requested_at": "2026-12-01T00:00:00Z"},
        "limits_revision": 2,
    }
    milestone_closed = {
        "milestone": "execution_closed",
        "run_id": run_id,
        "state": "completed",
        "execution_closed": True,
        "accounting_final": False,
        "cleanup_complete": False,
        "result_available": True,
        "failure": None,
        "final": False,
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
        _sse_frame("state", state_running)
        + _sse_frame("event", ev1, "14+1")
        + _sse_frame("state", state_paused)
        + _sse_frame("event", ev2_sibling)
        + _sse_frame("state", state_running)
        + _sse_frame("event", ev2_commit, "14+2")
        + _sse_frame("milestone", milestone_closed, "14.1+2")
        + _sse_frame("milestone", milestone_final, "14.3+2")
    )

    def handle(request):
        if request.headers["accept"] == "text/event-stream":
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, content=transcript
            )
        return httpx.Response(200, json=snap)

    follow_checkpoint = StreamCheckpoint(run_id=run_id)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        async with client(http) as api:
            followed = [
                item async for item in api.swarms.follow(run_id, checkpoint=follow_checkpoint)
            ]
    assert [item.event_id for item in followed] == [
        ev1["event_id"],
        ev2_sibling["event_id"],
        ev2_commit["event_id"],
    ]
    assert follow_checkpoint.last_event_id == "14.3+2"
    assert not follow_checkpoint.pending_event_ids

    # Also verify a mid-stream state frame does not clobber last_event_id or pending_event_ids.
    mid_transcript = (
        _sse_frame("event", ev1, "14+1")
        + _sse_frame("event", ev2_sibling)
        + _sse_frame("state", state_paused)
    )
    mid_checkpoint = StreamCheckpoint(run_id=run_id)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda r: (
                httpx.Response(
                    200, headers={"Content-Type": "text/event-stream"}, content=mid_transcript
                )
                if r.headers["accept"] == "text/event-stream"
                else httpx.Response(200, json=snap)
            )
        )
    ) as http:
        async with client(http) as api:
            partial = [item async for item in api.swarms.follow(run_id, checkpoint=mid_checkpoint)]
    assert [item.event_id for item in partial] == [ev1["event_id"], ev2_sibling["event_id"]]
    assert mid_checkpoint.last_event_id == "14+1"
    assert mid_checkpoint.pending_event_ids == {ev2_sibling["event_id"]}

    watch_checkpoint = StreamCheckpoint(run_id=run_id)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        async with client(http) as api:
            watched = [item async for item in api.swarms.watch(run_id, checkpoint=watch_checkpoint)]
    assert len(watched) == 5
    assert watch_checkpoint.last_event_id == "14.3+2"


@pytest.mark.parametrize(
    ("raw_frame", "reason"),
    [
        (
            _sse_frame(
                "state",
                {"run_id": "run_wrong", "state": "running"},
            ),
            "wrong_run_id",
        ),
        (
            _sse_frame(
                "state",
                {"run_id": "__RUN_ID__", "state": "running"},
                cursor="14+1",
            ),
            "non_null_id",
        ),
        (
            _sse_frame(
                "state",
                {"run_id": "__RUN_ID__", "state": "   "},
            ),
            "empty_state",
        ),
        (
            _sse_frame("state", ["not", "an", "object"]),
            "non_object_payload",
        ),
    ],
)
async def test_invalid_state_frame_fails_closed(contract, raw_frame, reason):
    snap = snapshot(contract)
    run_id = snap["run_id"]
    payload_bytes = raw_frame.replace(b"__RUN_ID__", run_id.encode())
    checkpoint = StreamCheckpoint(run_id=run_id, last_event_id="14+0")
    prior = checkpoint.to_dict()
    async with (
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    content=payload_bytes,
                )
            )
        ) as http,
        client(http) as api,
    ):
        with pytest.raises(ResponseContractError, match=r".*") as caught:
            await anext(api.swarms.follow(run_id, checkpoint=checkpoint))
    assert caught.value.problem.code == "event_stream_invalid", reason
    assert checkpoint.to_dict() == prior

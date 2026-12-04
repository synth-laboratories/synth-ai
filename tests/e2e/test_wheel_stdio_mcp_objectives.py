"""Built-wheel stdio MCP E2E tests for objectives, skills, refusals, polling, and replay (SYN-6121)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from pydantic import AnyUrl, JsonValue

from synth_ai.mcp._events_catalog import PROGRESS_KINDS, EventCursor, encode_cursor

from .wheel_objectives_server import (
    EVT_10,
    EVT_11,
    EVT_12,
    EVT_13,
    EVT_14,
    EVT_15,
    FOREIGN_ORG_KEY,
    NO_SWARMS_READ_KEY,
    REV_ID_VERIFIED,
    RUN_ID_EMPTY,
    RUN_ID_MIXED,
    RUN_ID_UNAVAILABLE,
    VALID_KEY,
    LocalObjectivesCoreServer,
    json_records,
)

if TYPE_CHECKING:
    from collections.abc import Generator

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class _BuiltWheelMcpEnv:
    wheel_path: Path
    venv_dir: Path
    python_bin: Path
    mcp_bin: Path


@pytest.fixture(scope="module")
def objectives_core_server() -> Generator[LocalObjectivesCoreServer, None, None]:
    server = LocalObjectivesCoreServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture(scope="module")
def built_wheel_mcp_env(tmp_path_factory: pytest.TempPathFactory) -> _BuiltWheelMcpEnv:
    """Build synth-ai wheel and install synth-ai[mcp] into an isolated venv."""
    root_tmp = tmp_path_factory.mktemp("wheel-stdio-mcp-objectives")
    dist_dir = root_tmp / "dist"
    dist_dir.mkdir()
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(dist_dir)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = sorted(dist_dir.glob("synth_ai-*.whl"))
    assert len(wheels) == 1
    wheel_path = wheels[0]

    with zipfile.ZipFile(wheel_path) as archive:
        names = set(archive.namelist())
        assert "synth_ai/mcp/skills/swarms-launch/SKILL.md" in names
        assert "synth_ai/mcp/skills/swarms-supervise/SKILL.md" in names
        assert "synth_ai/mcp/tools.json.gz" in names

    venv_dir = root_tmp / "venv"
    subprocess.run(
        ["uv", "venv", "--python", sys.executable, str(venv_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    python_bin = venv_dir / "bin/python"
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python_bin),
            "--reinstall-package",
            "synth-ai",
            f"{wheel_path}[mcp]",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    probe = subprocess.run(
        [str(python_bin), "-I", "-c", "import synth_ai; print(synth_ai.__file__)"],
        cwd=root_tmp,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": "", "PYTHONNOUSERSITE": "1"},
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    imported_path = Path(probe.stdout.strip()).resolve()
    assert imported_path.is_relative_to(venv_dir.resolve()), (
        f"expected isolated wheel import inside {venv_dir}, got {imported_path}"
    )
    return _BuiltWheelMcpEnv(
        wheel_path=wheel_path,
        venv_dir=venv_dir,
        python_bin=python_bin,
        mcp_bin=venv_dir / "bin/synth-ai-mcp",
    )


def _stdio_params(
    env_info: _BuiltWheelMcpEnv,
    base_url: str,
    tmp_path: Path,
    *,
    api_key: str = VALID_KEY,
):
    from mcp import StdioServerParameters

    return StdioServerParameters(
        command=str(env_info.mcp_bin),
        args=["--env", "local"],
        cwd=tmp_path,
        env={
            "PATH": os.environ.get("PATH", ""),
            "SYNTH_API_KEY": api_key,
            "SYNTH_LOCAL_API_BASE_URL": base_url,
            "SYNTH_AUTH_FILE": str(tmp_path / "absent-auth.json"),
            "PYTHONPATH": "",
            "PYTHONNOUSERSITE": "1",
        },
    )


async def _raw_stdio_rpc(
    env_info: _BuiltWheelMcpEnv,
    base_url: str,
    tmp_path: Path,
    requests: list[dict[str, JsonValue]],
    *,
    api_key: str = VALID_KEY,
) -> list[dict[str, JsonValue]]:
    from mcp.client.stdio import stdio_client
    from mcp.shared.message import SessionMessage
    from mcp.types import JSONRPCMessage, JSONRPCRequest

    params = _stdio_params(env_info, base_url, tmp_path, api_key=api_key)
    collected: list[dict[str, JsonValue]] = []
    async with stdio_client(params) as (reader, writer):
        for req in requests:
            req_id = req["id"]
            await writer.send(
                SessionMessage(message=JSONRPCMessage(JSONRPCRequest.model_validate(req)))
            )
            while True:
                reply = await reader.receive()
                assert isinstance(reply, SessionMessage)
                dumped = cast(
                    "dict[str, JsonValue]",
                    reply.message.root.model_dump(mode="json", by_alias=True),
                )
                collected.append(dumped)
                if dumped.get("id") == req_id:
                    break
    return collected


async def test_built_wheel_stdio_mcp_discovers_updated_skills_tools_and_events(
    built_wheel_mcp_env: _BuiltWheelMcpEnv,
    objectives_core_server: LocalObjectivesCoreServer,
    tmp_path: Path,
) -> None:
    pytest.importorskip("mcp")
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client
    from mcp.types import TextResourceContents

    params = _stdio_params(built_wheel_mcp_env, objectives_core_server.base_url, tmp_path)
    async with (
        stdio_client(params) as (reader, writer),
        ClientSession(reader, writer) as session,
    ):
        init = await session.initialize()
        caps = init.capabilities.model_dump(by_alias=True, mode="json", exclude_none=True)
        assert caps["extensions"]["io.modelcontextprotocol/skills"] == {"directoryRead": True}
        assert caps["extensions"]["io.modelcontextprotocol/events"] == {"poll": True, "push": True}

        tools = (await session.list_tools()).tools
        tool_counts: dict[str, int] = {}
        tools_by_name = {}
        for tool in tools:
            tool_counts[tool.name] = tool_counts.get(tool.name, 0) + 1
            tools_by_name[tool.name] = tool
        for name in (
            "swarms_run_objectives_list",
            "swarms_run_objective_get",
            "swarms_run_objective_answer",
        ):
            assert tool_counts.get(name) == 1
            schema = tools_by_name[name].inputSchema
            assert schema["additionalProperties"] is False
            assert schema["properties"]["run_id"]["pattern"] == r"^run_[A-Za-z0-9_-]{22}$"
        assert (
            tools_by_name["swarms_run_objective_answer"].inputSchema["properties"]["objective_id"][
                "pattern"
            ]
            == r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"
        )

        # Read bundled launch & supervise skills from the installed wheel and check contents.
        launch_read = await session.read_resource(AnyUrl("skill://swarms-launch/SKILL.md"))
        launch_item = launch_read.contents[0]
        assert isinstance(launch_item, TextResourceContents)
        for expected in (
            "supports_guidance",
            '"kind": "question"',
            '"kind": "outcome"',
            '"rollout_score"',
            "swarms_run_objectives_list",
            "swarms_run_objective_get",
            "swarms_run_objective_answer",
            "verification trail",
        ):
            assert expected in launch_item.text

        supervise_read = await session.read_resource(AnyUrl("skill://swarms-supervise/SKILL.md"))
        supervise_item = supervise_read.contents[0]
        assert isinstance(supervise_item, TextResourceContents)
        for expected in (
            "guidance_coverage",
            "waiver_status",
            "Claim vs Independent Verdict",
            "unsampled",
            "swarms_run_objectives_list",
            "swarms_run_objective_get",
            "swarms_run_objective_answer",
            "objective_id",
            "objective.revision_approved",
            "objective.answered",
            "objective.verified",
            "verdict_history",
        ):
            assert expected in supervise_item.text

    # Verify SEP-2640 digests + SEP-3415 event catalog via raw stdio JSON-RPC.
    replies = await _raw_stdio_rpc(
        built_wheel_mcp_env,
        objectives_core_server.base_url,
        tmp_path,
        [
            {
                "jsonrpc": "2.0",
                "id": "init",
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "wheel-test", "version": "1.0"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": "skill-launch",
                "method": "skills/get",
                "params": {"uri": "skill://swarms-launch/SKILL.md"},
            },
            {"jsonrpc": "2.0", "id": "events-list", "method": "events/list", "params": {}},
        ],
    )
    by_id = {msg["id"]: msg for msg in replies if "id" in msg}
    skill_res = cast("dict[str, JsonValue]", by_id["skill-launch"]["result"])
    skill_resources = json_records(skill_res["resources"])
    launch_meta = next(
        item for item in skill_resources if item["uri"] == "skill://swarms-launch/SKILL.md"
    )
    assert (
        launch_meta["digest"]
        == "sha256:" + hashlib.sha256(launch_item.text.encode("utf-8")).hexdigest()
    )

    events_res = cast("dict[str, JsonValue]", by_id["events-list"]["result"])
    events_items = json_records(events_res["events"])
    progress_spec = next(item for item in events_items if item["name"] == "swarms.run.progress")
    input_schema = cast("dict[str, JsonValue]", progress_spec["inputSchema"])
    props = cast("dict[str, JsonValue]", input_schema["properties"])
    assert "objective_id" in props
    kinds_schema = cast("dict[str, JsonValue]", props["kinds"])
    items_schema = cast("dict[str, JsonValue]", kinds_schema["items"])
    assert items_schema["enum"] == list(PROGRESS_KINDS)


async def test_built_wheel_stdio_mcp_objective_reads_and_scoped_refusals(
    built_wheel_mcp_env: _BuiltWheelMcpEnv,
    objectives_core_server: LocalObjectivesCoreServer,
    tmp_path: Path,
) -> None:
    pytest.importorskip("mcp")
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client
    from mcp.types import TextContent

    # 1. Authorized reads: mixed list, empty vs 503 unavailable, detail, answer states, tampered fail-closed.
    params = _stdio_params(built_wheel_mcp_env, objectives_core_server.base_url, tmp_path)
    async with (
        stdio_client(params) as (reader, writer),
        ClientSession(reader, writer) as session,
    ):
        await session.initialize()

        listed = await session.call_tool("swarms_run_objectives_list", {"run_id": RUN_ID_MIXED})
        assert not listed.isError
        assert isinstance(listed.content[0], TextContent)
        listed_doc = json.loads(listed.content[0].text)
        assert listed_doc["read_status"] == "ok"
        assert listed_doc["review"]["accepted"] is True
        assert [obj["id"] for obj in listed_doc["objectives"]] == ["root_cause", "score_target"]
        assert listed_doc["objectives"][1]["metric_measurement"]["state"] == "unsampled"
        assert listed_doc["objectives"][1]["metric_measurement"]["current"] is None
        assert listed_doc["guidance_coverage"][1]["waiver_status"] == "approved"

        empty = await session.call_tool("swarms_run_objectives_list", {"run_id": RUN_ID_EMPTY})
        assert not empty.isError
        assert isinstance(empty.content[0], TextContent)
        empty_doc = json.loads(empty.content[0].text)
        assert empty_doc["read_status"] == "ok"
        assert empty_doc["objectives"] == []

        unavail = await session.call_tool(
            "swarms_run_objectives_list", {"run_id": RUN_ID_UNAVAILABLE}
        )
        assert unavail.isError
        assert isinstance(unavail.content[0], TextContent)
        assert json.loads(unavail.content[0].text)["code"] == "objectives_unavailable"

        detail = await session.call_tool(
            "swarms_run_objective_get", {"run_id": RUN_ID_MIXED, "objective_id": "root_cause"}
        )
        assert not detail.isError
        assert isinstance(detail.content[0], TextContent)
        detail_doc = json.loads(detail.content[0].text)
        assert detail_doc["verdict"]["decision"] == "verified"
        assert len(detail_doc["verdict_history"]) == 1
        assert detail_doc["history_availability"] == "available"
        assert [r["event_kind"] for r in detail_doc["revisions"]] == [
            "objective.created",
            "objective.verified",
        ]

        ans_avail = await session.call_tool(
            "swarms_run_objective_answer", {"run_id": RUN_ID_MIXED, "objective_id": "root_cause"}
        )
        assert not ans_avail.isError
        assert isinstance(ans_avail.content[0], TextContent)
        ans_doc = json.loads(ans_avail.content[0].text)
        assert ans_doc["state"] == "available"
        assert ans_doc["revision_id"] == REV_ID_VERIFIED
        assert ans_doc["filename"] == "objective-root_cause.json"
        assert ans_doc["digest_sha256"] == objectives_core_server.state.answer_digest
        assert ans_doc["answer_text"] == "Seed 0 stalled due to reward clipping."
        assert ans_doc["answer"]["objective_id"] == "root_cause"
        assert len(ans_doc["sources"]) == 1

        ans_absent = await session.call_tool(
            "swarms_run_objective_answer",
            {"run_id": RUN_ID_MIXED, "objective_id": "score_target"},
        )
        assert not ans_absent.isError
        assert isinstance(ans_absent.content[0], TextContent)
        assert json.loads(ans_absent.content[0].text)["state"] == "absent"

        ans_pending = await session.call_tool(
            "swarms_run_objective_answer", {"run_id": RUN_ID_MIXED, "objective_id": "pending_q"}
        )
        assert not ans_pending.isError
        assert isinstance(ans_pending.content[0], TextContent)
        assert json.loads(ans_pending.content[0].text)["state"] == "pending"

        ans_superseded = await session.call_tool(
            "swarms_run_objective_answer",
            {"run_id": RUN_ID_MIXED, "objective_id": "superseded_q"},
        )
        assert not ans_superseded.isError
        assert isinstance(ans_superseded.content[0], TextContent)
        assert json.loads(ans_superseded.content[0].text)["state"] == "superseded"

        ans_tampered = await session.call_tool(
            "swarms_run_objective_answer", {"run_id": RUN_ID_MIXED, "objective_id": "tampered_q"}
        )
        assert ans_tampered.isError
        assert isinstance(ans_tampered.content[0], TextContent)
        assert json.loads(ans_tampered.content[0].text)["code"] == "content_integrity_failed"

        bad_oid = await session.call_tool(
            "swarms_run_objective_answer", {"run_id": RUN_ID_MIXED, "objective_id": "../escape"}
        )
        assert bad_oid.isError
        assert isinstance(bad_oid.content[0], TextContent)
        assert json.loads(bad_oid.content[0].text)["code"] == "tool_arguments_invalid"

    # 2. Scoped refusals: missing swarms:read scope fails closed on tools AND events/poll.
    unscoped_params = _stdio_params(
        built_wheel_mcp_env,
        objectives_core_server.base_url,
        tmp_path,
        api_key=NO_SWARMS_READ_KEY,
    )
    async with (
        stdio_client(unscoped_params) as (reader, writer),
        ClientSession(reader, writer) as session,
    ):
        await session.initialize()
        for tool_name, tool_args in (
            ("swarms_run_objectives_list", {"run_id": RUN_ID_MIXED}),
            ("swarms_run_objective_get", {"run_id": RUN_ID_MIXED, "objective_id": "root_cause"}),
            (
                "swarms_run_objective_answer",
                {"run_id": RUN_ID_MIXED, "objective_id": "root_cause"},
            ),
        ):
            refused = await session.call_tool(tool_name, tool_args)
            assert refused.isError
            assert isinstance(refused.content[0], TextContent)
            assert json.loads(refused.content[0].text)["code"] == "insufficient_scope"

    unscoped_poll = await _raw_stdio_rpc(
        built_wheel_mcp_env,
        objectives_core_server.base_url,
        tmp_path,
        [
            {
                "jsonrpc": "2.0",
                "id": "init",
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "wheel-test", "version": "1.0"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": "poll-unscoped",
                "method": "events/poll",
                "params": {
                    "event": "swarms.run.progress",
                    "input": {"run_id": RUN_ID_MIXED},
                },
            },
        ],
        api_key=NO_SWARMS_READ_KEY,
    )
    unscoped_err = cast(
        "dict[str, JsonValue]",
        next(m for m in unscoped_poll if m.get("id") == "poll-unscoped")["error"],
    )
    assert unscoped_err["code"] == -32001
    assert cast("dict[str, JsonValue]", unscoped_err["data"])["code"] == "insufficient_scope"

    # 3. Cross-org refusal fails closed as run_not_found / -32002 without leaking existence.
    foreign_poll = await _raw_stdio_rpc(
        built_wheel_mcp_env,
        objectives_core_server.base_url,
        tmp_path,
        [
            {
                "jsonrpc": "2.0",
                "id": "init",
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "wheel-test", "version": "1.0"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": "poll-foreign",
                "method": "events/poll",
                "params": {
                    "event": "swarms.run.progress",
                    "input": {"run_id": RUN_ID_MIXED},
                },
            },
        ],
        api_key=FOREIGN_ORG_KEY,
    )
    foreign_err = cast(
        "dict[str, JsonValue]",
        next(m for m in foreign_poll if m.get("id") == "poll-foreign")["error"],
    )
    assert foreign_err["code"] == -32002


async def test_built_wheel_stdio_mcp_polling_filtering_and_same_sequence_replay(
    built_wheel_mcp_env: _BuiltWheelMcpEnv,
    objectives_core_server: LocalObjectivesCoreServer,
    tmp_path: Path,
) -> None:
    pytest.importorskip("mcp")

    # 1. Step through same-sequence sibling events (seq 1: EVT_10 + EVT_11, seq 3: EVT_13 + EVT_14)
    #    at limit=1 via events/poll over one built-wheel stdio session without drops or duplicates.
    from mcp.client.stdio import stdio_client
    from mcp.shared.message import SessionMessage
    from mcp.types import JSONRPCMessage, JSONRPCRequest

    params = _stdio_params(built_wheel_mcp_env, objectives_core_server.base_url, tmp_path)
    seen_ids: list[str] = []
    seen_seqs: list[int] = []
    cursor: str | None = None
    async with stdio_client(params) as (reader, writer):

        async def _send(req: dict[str, JsonValue]) -> dict[str, JsonValue]:
            req_id = req["id"]
            await writer.send(
                SessionMessage(message=JSONRPCMessage(JSONRPCRequest.model_validate(req)))
            )
            while True:
                reply = await reader.receive()
                assert isinstance(reply, SessionMessage)
                dumped = cast(
                    "dict[str, JsonValue]",
                    reply.message.root.model_dump(mode="json", by_alias=True),
                )
                if dumped.get("id") == req_id:
                    return dumped

        await _send(
            {
                "jsonrpc": "2.0",
                "id": "init",
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "wheel-test", "version": "1.0"},
                },
            }
        )
        for step in range(8):
            poll_params: dict[str, JsonValue] = {
                "event": "swarms.run.progress",
                "input": {"run_id": RUN_ID_MIXED},
                "limit": 1,
            }
            if cursor is not None:
                poll_params["cursor"] = cursor
            reply = await _send(
                {
                    "jsonrpc": "2.0",
                    "id": f"p-{step}",
                    "method": "events/poll",
                    "params": poll_params,
                }
            )
            res = cast("dict[str, JsonValue]", reply["result"])
            batch = json_records(res["events"])
            for env in batch:
                seen_ids.append(str(env["eventId"]))
                payload = cast("dict[str, JsonValue]", env["payload"])
                seq = payload["sequence"]
                assert isinstance(seq, int)
                seen_seqs.append(seq)
            cursor = str(res["cursor"])
            if res["hasMore"] is not True:
                break
    assert seen_ids == [EVT_10, EVT_11, EVT_12, EVT_13, EVT_14, EVT_15]
    assert seen_seqs == [1, 1, 2, 3, 3, 4]

    # 2. objective_id + kinds filtering + 410 truncation recovery + invalid filter rejection.
    expired_cursor = encode_cursor(
        EventCursor(event="swarms.run.progress", run_id=RUN_ID_MIXED, upstream="expired")
    )
    filtered_replies = await _raw_stdio_rpc(
        built_wheel_mcp_env,
        objectives_core_server.base_url,
        tmp_path,
        [
            {
                "jsonrpc": "2.0",
                "id": "init",
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "wheel-test", "version": "1.0"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": "by-obj",
                "method": "events/poll",
                "params": {
                    "event": "swarms.run.progress",
                    "input": {"run_id": RUN_ID_MIXED, "objective_id": "root_cause"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": "by-obj-and-kind",
                "method": "events/poll",
                "params": {
                    "event": "swarms.run.progress",
                    "input": {
                        "run_id": RUN_ID_MIXED,
                        "objective_id": "root_cause",
                        "kinds": ["objective.verified"],
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": "trunc-410",
                "method": "events/poll",
                "params": {
                    "event": "swarms.run.progress",
                    "input": {"run_id": RUN_ID_MIXED, "objective_id": "score_target"},
                    "cursor": expired_cursor,
                },
            },
            {
                "jsonrpc": "2.0",
                "id": "bad-obj-on-milestone",
                "method": "events/poll",
                "params": {
                    "event": "swarms.run.milestone",
                    "input": {"run_id": RUN_ID_MIXED, "objective_id": "root_cause"},
                },
            },
        ],
    )
    by_id = {m["id"]: m for m in filtered_replies if "id" in m}
    by_obj_events = json_records(
        cast("dict[str, JsonValue]", by_id["by-obj"]["result"])["events"],
    )
    assert [ev["eventId"] for ev in by_obj_events] == [EVT_10, EVT_12, EVT_13, EVT_14, EVT_15]

    verified_only = json_records(
        cast("dict[str, JsonValue]", by_id["by-obj-and-kind"]["result"])["events"],
    )
    assert [ev["eventId"] for ev in verified_only] == [EVT_15]

    trunc_res = cast("dict[str, JsonValue]", by_id["trunc-410"]["result"])
    assert trunc_res["truncated"] is True
    trunc_events = json_records(trunc_res["events"])
    assert [ev["eventId"] for ev in trunc_events] == [EVT_11]

    bad_err = cast("dict[str, JsonValue]", by_id["bad-obj-on-milestone"]["error"])
    assert bad_err["code"] == -32602

    # 3. Same-sequence SSE replay across interrupted atomic boundary over events/stream.
    objectives_core_server.state.sse_connections = 0
    objectives_core_server.state.sse_last_event_ids.clear()
    resume_cursor = encode_cursor(
        EventCursor(event="swarms.run.progress", run_id=RUN_ID_MIXED, stream_resume_id="0")
    )
    stream_msgs = await _raw_stdio_rpc(
        built_wheel_mcp_env,
        objectives_core_server.base_url,
        tmp_path,
        [
            {
                "jsonrpc": "2.0",
                "id": "init",
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "wheel-test", "version": "1.0"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": "stream-replay",
                "method": "events/stream",
                "params": {
                    "event": "swarms.run.progress",
                    "input": {"run_id": RUN_ID_MIXED},
                    "cursor": resume_cursor,
                    "timeoutSeconds": 10,
                },
            },
        ],
    )
    notifications = [m for m in stream_msgs if m.get("method") == "notifications/events/event"]
    delivered_ids = [cast("dict[str, JsonValue]", n["params"])["eventId"] for n in notifications]
    assert delivered_ids == [EVT_10, EVT_11, EVT_15]
    assert objectives_core_server.state.sse_connections == 2
    assert objectives_core_server.state.sse_last_event_ids == ["0", "0"]
    final_res = cast(
        "dict[str, JsonValue]",
        next(m for m in stream_msgs if m.get("id") == "stream-replay")["result"],
    )
    assert final_res["status"] == "completed"
    assert final_res["delivered"] == 3

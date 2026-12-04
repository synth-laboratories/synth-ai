"""`synth index` CLI and stdio MCP Index tools over a fake transport (SYN-6214)."""

from __future__ import annotations

import json

import httpx
import pytest

from synth_ai import AsyncSynthClient, RetryPolicy, cli
from tests.test_index import SEARCH_ID, golden


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("SYNTH_API_KEY", "fixture")
    monkeypatch.setenv("SYNTH_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("SYNTH_AUTH_FILE", str(tmp_path / "credentials.json"))
    monkeypatch.setenv("SYNTH_STATE_DIR", str(tmp_path / "state"))


def run_cli(capsys, handler, *argv):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    # One attempt: a retryable 429 must surface, not sleep through Retry-After.
    code = cli.main(list(argv), http_client=http, retry_policy=RetryPolicy(attempts=1))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_cli_search_prints_value_and_replayable_key(env, capsys):
    _, body = golden("fast_matched")
    seen: list[httpx.Request] = []

    def handle(request):
        seen.append(request)
        return httpx.Response(200, json=body)

    code, out, err = run_cli(
        capsys, handle, "index", "search", "hello", "--idempotency-key", "k-1", "--json"
    )
    assert code == cli.EXIT_OK, err
    printed = json.loads(out)
    assert printed["idempotency_key"] == "k-1"
    assert printed["value"]["result"]["outcome"] == "matched"
    assert seen[0].url.path == "/v1/index/search"
    assert seen[0].headers["Idempotency-Key"] == "k-1"


def test_cli_result_prints_null_answer_for_insufficient_evidence(env, capsys):
    _, body = golden("deep_no_answer_null_settled")
    code, out, _ = run_cli(
        capsys, lambda r: httpx.Response(200, json=body), "index", "result", SEARCH_ID
    )
    assert code == cli.EXIT_OK
    assert json.loads(out)["result"]["answer"] is None


def test_cli_quota_refusal_exits_with_retry_after(env, capsys):
    status, body = golden("fast_quota_429")
    code, out, err = run_cli(
        capsys,
        lambda r: httpx.Response(status, json=body, headers={"Retry-After": "5"}),
        "index",
        "search",
        "q",
        "--json",
    )
    assert code == cli.EXIT_SERVER_REFUSAL and out == "", err
    problem = json.loads(err)
    assert problem["code"] == "index_quota_exceeded"
    assert problem["retry_after_seconds"] == 5


def test_cli_gate_closed_is_the_server_refusal_not_a_local_stub(env, capsys):
    body = {
        "type": "https://docs.usesynth.ai/errors/index_not_available",
        "title": "index_not_available",
        "status": 404,
        "detail": "Index is not available",
        "instance": "urn:request:test",
        "code": "index_not_available",
        "service": "synth-backend",
        "stage": "public_index_search",
        "outcome": "not_accepted",
    }
    seen: list[httpx.Request] = []

    def handle(request):
        seen.append(request)
        return httpx.Response(404, json=body)

    code, _, err = run_cli(capsys, handle, "index", "capabilities")
    assert code == cli.EXIT_SERVER_REFUSAL
    assert err.startswith("index_not_available: ")
    assert [r.url.path for r in seen] == ["/v1/index/capabilities"]


async def test_mcp_lists_index_tools_and_round_trips_a_deep_start():
    pytest.importorskip("mcp")
    from mcp.shared.memory import create_connected_server_and_client_session
    from mcp.types import TextContent

    from synth_ai.mcp.server import build_server

    _, admitted = golden("deep_admitted_default_cap")
    seen: list[httpx.Request] = []

    def handle(request):
        seen.append(request)
        return httpx.Response(202, json=admitted)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    async with AsyncSynthClient(
        "fixture", base_url="http://127.0.0.1:9", http_client=http
    ) as client:
        server = build_server(client, upload_descriptor=None)
        async with create_connected_server_and_client_session(server) as session:
            tools = {tool.name for tool in (await session.list_tools()).tools}
            assert {
                "index_capabilities",
                "index_search",
                "index_search_start",
                "index_search_get",
                "index_search_result",
                "index_search_wait",
                "index_search_cancel",
                "index_contents",
            } <= tools
            result = await session.call_tool(
                "index_search_start", {"query": "q", "maximum_charge": "0.25"}
            )
            refused = await session.call_tool("index_search", {"query": "q", "extra": 1})
    content = result.content[0]
    assert isinstance(content, TextContent)
    assert not result.isError, content.text
    started = json.loads(content.text)
    assert started["value"]["receipt"]["maximum_charge"]["amount"] == "0.50"
    assert started["idempotency_key"] == seen[0].headers["Idempotency-Key"]
    assert json.loads(seen[0].content)["limits"] == {
        "maximum_charge": {"amount": "0.25", "currency": "USD"}
    }
    assert refused.isError and len(seen) == 1


def test_mcp_index_tool_names_are_the_contract_names():
    """Full cutover: every contract Index op is served under its x-synth-mcp-name, no aliases."""
    from pathlib import Path

    import yaml

    from synth_ai.mcp.index_tools import INDEX_TOOLS

    document = yaml.safe_load(
        (Path(__file__).parents[1] / "contracts/synth-v1.openapi.yaml").read_text()
    )
    contract = {
        operation["operationId"]: operation["x-synth-mcp-name"]
        for item in document["paths"].values()
        for operation in item.values()
        if isinstance(operation, dict) and "index" in operation.get("tags", [])
    }
    assert len(contract) == 9
    served = {tool["operationId"]: tool["name"] for tool in INDEX_TOOLS}
    # waitIndexSearch is the one client-side composite (polls getIndexSearchResult).
    assert served.pop("waitIndexSearch") == "index_search_wait"
    assert served == contract


def test_mcp_deep_deadline_bounds_are_the_vendored_contract_bounds():
    """Fail-before: the tool hard-coded minimum 30 after Core raised it to 150 (SYN-6214)."""
    from synth_ai.mcp.index_tools import find_index_tool

    tool = find_index_tool("index_search_start")
    assert tool is not None
    schema = tool["inputSchema"]["properties"]["deadline_seconds"]
    _, capabilities = golden("capabilities")
    limits = capabilities["request_limits"]
    assert isinstance(limits, dict)
    bounds = limits["deep_deadline_seconds"]
    assert isinstance(bounds, dict)
    assert schema == {"type": "integer", "minimum": bounds["min"], "maximum": bounds["max"]}


async def test_mcp_index_dispatch_refuses_an_unknown_operation():
    """Fail-before: an operation outside the Index set answered `null` silently."""
    from synth_ai.mcp.index_tools import dispatch_index_tool

    async with AsyncSynthClient("fixture", base_url="http://127.0.0.1:9") as client:
        with pytest.raises(ValueError, match="listRuns"):
            await dispatch_index_tool(client, "listRuns", {})

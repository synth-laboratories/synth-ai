"""Index customer lookups by receipt id and request id (SYN-6226).

`index.get_by_receipt` / `index.get_by_request` build the contract paths, return
the same `IndexSearchStatus` view as `index.get`, and map Core's 404
`index_search_not_found` and 409 `index_request_id_ambiguous` to typed errors on
the SDK (async and sync), the CLI and the stdio MCP tools.
"""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import JsonValue

from synth_ai import (
    AsyncSynthClient,
    IndexErrorCode,
    IndexRequestIdAmbiguousError,
    IndexSearchNotFoundError,
    RetryPolicy,
    SynthClient,
    cli,
)
from synth_ai._generated.models import IndexSearchStatus
from synth_ai.errors import ConflictError, NotFoundError
from tests.test_index import SEARCH_ID, golden, index

RECEIPT_ID = "irc_ISIjJCUmJygpKissLS4vMA"
REQUEST_ID = "req-7f3a9c2e-admit"


def _problem(status: int, code: str, detail: str) -> dict[str, JsonValue]:
    # Shape of Core's fault.Error Problem (lookup.go ErrRequestAmbiguous / ErrNotFound).
    return {
        "type": f"https://docs.usesynth.ai/errors/{code}",
        "title": "Conflict" if status == 409 else "Not Found",
        "status": status,
        "detail": detail,
        "instance": "urn:request:fixture",
        "code": code,
        "service": "synth-backend",
        "stage": "index_search",
        "outcome": "not_accepted",
    }


AMBIGUOUS = _problem(
    409,
    "index_request_id_ambiguous",
    "This request id admitted more than one search. Open it by search or receipt id.",
)
NOT_FOUND = _problem(404, "index_search_not_found", "Not Found")


def _routes(seen: list[httpx.Request], status: int, body: dict[str, JsonValue]):
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json=body)

    return handle


async def test_lookups_hit_the_contract_paths_and_return_the_status_view():
    _, queued = golden("deep_status_queued")
    seen: list[httpx.Request] = []
    client = index(_routes(seen, 200, queued))
    by_receipt = await client.get_by_receipt(RECEIPT_ID)
    by_request = await client.get_by_request(REQUEST_ID)
    assert isinstance(by_receipt, IndexSearchStatus)
    assert by_receipt == by_request == IndexSearchStatus.model_validate(queued)
    assert by_receipt.search_id == SEARCH_ID
    assert [(r.method, r.url.path) for r in seen] == [
        ("GET", f"/v1/index/receipts/{RECEIPT_ID}"),
        ("GET", f"/v1/index/requests/{REQUEST_ID}"),
    ]
    # Safe reads: no Idempotency-Key is minted.
    assert all("Idempotency-Key" not in r.headers for r in seen)


async def test_empty_ids_are_refused_before_any_request():
    seen: list[httpx.Request] = []
    client = index(_routes(seen, 200, {}))
    with pytest.raises(ValueError, match="receipt_id"):
        await client.get_by_receipt("")
    with pytest.raises(ValueError, match="request_id"):
        await client.get_by_request("")
    assert seen == []


@pytest.mark.parametrize("lookup", ["get_by_receipt", "get_by_request"])
async def test_unknown_or_foreign_id_is_typed_not_found(lookup):
    client = index(_routes([], 404, NOT_FOUND))
    with pytest.raises(IndexSearchNotFoundError) as caught:
        await getattr(client, lookup)(RECEIPT_ID if lookup == "get_by_receipt" else REQUEST_ID)
    assert isinstance(caught.value, NotFoundError)
    assert caught.value.code == IndexErrorCode.SEARCH_NOT_FOUND


async def test_reused_request_id_is_typed_ambiguous_conflict():
    client = index(_routes([], 409, AMBIGUOUS))
    with pytest.raises(IndexRequestIdAmbiguousError) as caught:
        await client.get_by_request(REQUEST_ID)
    error = caught.value
    assert isinstance(error, ConflictError)
    assert error.code == IndexErrorCode.REQUEST_ID_AMBIGUOUS == "index_request_id_ambiguous"
    assert error.status == 409
    assert error.problem.detail is not None and "receipt id" in error.problem.detail


def test_sync_client_mirrors_the_lookups():
    _, queued = golden("deep_status_queued")
    seen: list[httpx.Request] = []
    http = httpx.AsyncClient(transport=httpx.MockTransport(_routes(seen, 200, queued)))
    with SynthClient("fixture", base_url="https://api.example.test", http_client=http) as client:
        assert client.index.get_by_receipt(RECEIPT_ID).search_id == SEARCH_ID
    assert seen[0].url.path == f"/v1/index/receipts/{RECEIPT_ID}"
    http = httpx.AsyncClient(transport=httpx.MockTransport(_routes([], 409, AMBIGUOUS)))
    with (
        SynthClient("fixture", base_url="https://api.example.test", http_client=http) as client,
        pytest.raises(IndexRequestIdAmbiguousError),
    ):
        client.index.get_by_request(REQUEST_ID)


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("SYNTH_API_KEY", "fixture")
    monkeypatch.setenv("SYNTH_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("SYNTH_AUTH_FILE", str(tmp_path / "credentials.json"))
    monkeypatch.setenv("SYNTH_STATE_DIR", str(tmp_path / "state"))


def test_cli_lookups_print_status_and_type_the_conflict(env, capsys):
    _, queued = golden("deep_status_queued")
    seen: list[httpx.Request] = []
    http = httpx.AsyncClient(transport=httpx.MockTransport(_routes(seen, 200, queued)))
    code = cli.main(
        ["index", "get-by-receipt", RECEIPT_ID, "--json"],
        http_client=http,
        retry_policy=RetryPolicy(attempts=1),
    )
    out = capsys.readouterr().out
    assert code == cli.EXIT_OK
    assert json.loads(out)["search_id"] == SEARCH_ID
    assert seen[0].url.path == f"/v1/index/receipts/{RECEIPT_ID}"

    http = httpx.AsyncClient(transport=httpx.MockTransport(_routes([], 409, AMBIGUOUS)))
    code = cli.main(
        ["index", "get-by-request", REQUEST_ID],
        http_client=http,
        retry_policy=RetryPolicy(attempts=1),
    )
    captured = capsys.readouterr()
    assert code != cli.EXIT_OK
    assert captured.out == ""
    assert "index_request_id_ambiguous" in captured.err


async def test_mcp_tools_list_and_dispatch_the_lookups():
    pytest.importorskip("mcp")
    from mcp.shared.memory import create_connected_server_and_client_session
    from mcp.types import TextContent

    from synth_ai.mcp.server import build_server

    _, queued = golden("deep_status_queued")
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.startswith("/v1/index/requests/"):
            return httpx.Response(409, json=AMBIGUOUS)
        return httpx.Response(200, json=queued)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    async with AsyncSynthClient(
        "fixture", base_url="http://127.0.0.1:9", http_client=http
    ) as client:
        server = build_server(client, upload_descriptor=None)
        async with create_connected_server_and_client_session(server) as session:
            tools = {tool.name for tool in (await session.list_tools()).tools}
            assert {"index_search_get_by_receipt", "index_search_get_by_request"} <= tools
            found = await session.call_tool(
                "index_search_get_by_receipt", {"receipt_id": RECEIPT_ID}
            )
            ambiguous = await session.call_tool(
                "index_search_get_by_request", {"request_id": REQUEST_ID}
            )
            malformed = await session.call_tool(
                "index_search_get_by_receipt", {"receipt_id": "isr_not_a_receipt"}
            )
    content = found.content[0]
    assert isinstance(content, TextContent)
    assert not found.isError, content.text
    assert json.loads(content.text)["search_id"] == SEARCH_ID
    refused = ambiguous.content[0]
    assert isinstance(refused, TextContent)
    assert ambiguous.isError
    assert "index_request_id_ambiguous" in refused.text
    # The tool schema refuses a non-receipt id before any request.
    assert malformed.isError
    assert [r.url.path for r in seen] == [
        f"/v1/index/receipts/{RECEIPT_ID}",
        f"/v1/index/requests/{REQUEST_ID}",
    ]

"""An unknown Fast highlight extent through the MCP `index_search` tool fails typed (SYN-6219).

The SDK refuses an unknown `extent` with `ResponseContractError`; these prove the MCP
tool path carries that refusal as the typed `response_contract_invalid` tool error,
never a crash or a silently passed-through value. The `window` control answers the
identical payload successfully, so the refusal comes from the extent alone.
"""

from __future__ import annotations

import json

import httpx
import pytest

from synth_ai import AsyncSynthClient
from synth_ai.errors import ResponseContractError
from synth_ai.mcp.server import call_tool
from tests.test_index_extent import _fast_with_extent

CONTRACT_INVALID = "response_contract_invalid"


def _client(body) -> AsyncSynthClient:
    http = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    )
    return AsyncSynthClient("fixture", base_url="http://127.0.0.1:9", http_client=http)


async def test_mcp_dispatch_raises_the_typed_contract_error_for_an_unknown_extent():
    async with _client(_fast_with_extent("sentence")) as client:
        with pytest.raises(ResponseContractError) as raised:
            await call_tool(client, "index_search", {"query": "q"})
    assert raised.value.problem.code == CONTRACT_INVALID
    assert raised.value.problem.stage == "searchIndex"


@pytest.mark.parametrize(("extent", "refused"), [("sentence", True), ("window", False)])
async def test_mcp_index_search_tool_answers_unknown_extent_as_a_typed_tool_error(extent, refused):
    pytest.importorskip("mcp")
    from mcp.shared.memory import create_connected_server_and_client_session
    from mcp.types import TextContent

    from synth_ai.mcp.server import build_server

    async with _client(_fast_with_extent(extent)) as client:
        server = build_server(client, upload_descriptor=None)
        async with create_connected_server_and_client_session(server) as session:
            result = await session.call_tool("index_search", {"query": "q"})
    content = result.content[0]
    assert isinstance(content, TextContent)
    document = json.loads(content.text)
    if refused:
        assert result.isError, content.text
        assert document["code"] == CONTRACT_INVALID
        assert document["stage"] == "searchIndex"
    else:
        assert not result.isError, content.text
        highlight = document["value"]["result"]["hits"][0]["highlights"][0]
        assert highlight["extent"] == extent

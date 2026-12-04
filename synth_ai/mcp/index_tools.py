"""Stdio MCP tools for Index search (`synth-index-search-v1`, SYN-6214).

The seven Index operations are exposure-gated (`x-synth-status: planned`), so
the generated catalog does not list them. Each tool here carries exactly the
operation's contract `x-synth-mcp-name` (enforced by check_surface_parity.py);
`index_search_wait` is the one client-side composite over the result read.
These definitions mirror the closed request schemas of the pinned contract.
Keyed tools accept an optional `idempotency_key` and return it with the value.
"""

from __future__ import annotations

from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from synth_ai._generated.models import IndexDeepLimits
from synth_ai._generated.operations import OPERATIONS

from ._arguments import optional, required

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic import BaseModel, JsonValue

    from synth_ai.aclient import AsyncSynthClient

    from .tools import ToolDefinition

__all__ = [
    "INDEX_TOOLS",
    "INDEX_WAIT_TOOL_SECONDS_DEFAULT",
    "IndexOperation",
    "dispatch_index_tool",
    "find_index_tool",
]

INDEX_WAIT_TOOL_SECONDS_DEFAULT = 60.0

_SEARCH_ID: dict[str, JsonValue] = {"type": "string", "pattern": r"^isr_[A-Za-z0-9_-]{22}$"}
_KEY: dict[str, JsonValue] = {"type": "string", "minLength": 1, "maxLength": 255}
_QUERY: dict[str, JsonValue] = {
    "query": {"type": "string", "minLength": 1, "maxLength": 2048},
    "collections": {
        "type": "array",
        "maxItems": 8,
        "uniqueItems": True,
        "items": {"type": "string", "minLength": 1, "maxLength": 128},
    },
    "result_count": {"type": "integer", "minimum": 1, "maximum": 20},
    "idempotency_key": _KEY,
}


def _deep_deadline_schema() -> dict[str, JsonValue]:
    """The integer branch of the vendored contract's Deep `limits.deadline_seconds`.

    Bounds come from the generated model, so a Core change to the minimum or
    maximum (SYN-6214: minimum 150 s) reaches the tool schema on re-vendor.
    """
    field = IndexDeepLimits.model_json_schema()["properties"]["deadline_seconds"]
    for branch in field["anyOf"]:
        if branch.get("type") == "integer":
            return {"type": "integer", "minimum": branch["minimum"], "maximum": branch["maximum"]}
    raise AssertionError("contract IndexDeepLimits.deadline_seconds has no integer branch")


class IndexOperation(StrEnum):
    """The contract operation each Index tool runs (`waitIndexSearch` is client-side)."""

    CAPABILITIES = "getIndexCapabilities"
    SEARCH = "searchIndex"
    START = "createIndexSearch"
    GET = "getIndexSearch"
    GET_BY_RECEIPT = "getIndexSearchByReceipt"
    GET_BY_REQUEST = "getIndexSearchByRequest"
    RESULT = "getIndexSearchResult"
    WAIT = "waitIndexSearch"
    CANCEL = "cancelIndexSearch"
    CONTENTS = "readIndexContents"


# The client-side composite takes the scope of the read it polls.
_SCOPE_OPERATION: Final[Mapping[IndexOperation, IndexOperation]] = MappingProxyType(
    {IndexOperation.WAIT: IndexOperation.RESULT}
)


def _tool(
    name: str,
    operation_id: str,
    description: str,
    properties: dict[str, JsonValue],
    required_names: list[str],
) -> ToolDefinition:
    # Literal operation ids at the registrations and dispatch cases keep the
    # surface-parity detector's static proof; the enum validates each one.
    operation = IndexOperation(operation_id)
    return {
        "name": name,
        "description": description,
        "scope": OPERATIONS[_SCOPE_OPERATION.get(operation, operation).value]["scope"],
        "access": "scoped",
        "operationId": operation.value,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required_names,
            "additionalProperties": False,
        },
    }


INDEX_TOOLS: tuple[ToolDefinition, ...] = (
    _tool(
        "index_capabilities",
        "getIndexCapabilities",
        "Read Index contract version, tariff, limits and policy.",
        {},
        [],
    ),
    _tool(
        "index_search",
        "searchIndex",
        "Run a keyed ranked-only Fast search (exact references, no synthesized answer); "
        "each highlight names its extent: whole_chunk, window or unrecorded.",
        dict(_QUERY),
        ["query"],
    ),
    _tool(
        "index_search_start",
        "createIndexSearch",
        "Admit an asynchronous Deep search; maximum_charge is a decimal USD string.",
        {
            **_QUERY,
            "maximum_charge": {"type": "string", "pattern": r"^(0|[1-9][0-9]*)(\.[0-9]{1,12})?$"},
            "deadline_seconds": _deep_deadline_schema(),
        },
        ["query"],
    ),
    _tool(
        "index_search_get",
        "getIndexSearch",
        "Read a search observation (lifecycle, result availability, receipt).",
        {"search_id": _SEARCH_ID},
        ["search_id"],
    ),
    _tool(
        "index_search_get_by_receipt",
        "getIndexSearchByReceipt",
        "Open one of your searches by a receipt id on any of its operations (same view as "
        "index_search_get); a foreign or source-read receipt is index_search_not_found.",
        {"receipt_id": {"type": "string", "pattern": r"^irc_[A-Za-z0-9_-]{22}$"}},
        ["receipt_id"],
    ),
    _tool(
        "index_search_get_by_request",
        "getIndexSearchByRequest",
        "Open one of your searches by the X-Request-ID that admitted it (same view as "
        "index_search_get); a reused id refuses index_request_id_ambiguous.",
        {"request_id": {"type": "string", "pattern": r"^[A-Za-z0-9_-]{8,128}$"}},
        ["request_id"],
    ),
    _tool(
        "index_search_result",
        "getIndexSearchResult",
        "Read the immutable terminal result of a completed search; a Deep result under "
        "Monitor review refuses index_result_review_pending until its review_state decides.",
        {"search_id": _SEARCH_ID},
        ["search_id"],
    ),
    _tool(
        "index_search_wait",
        "waitIndexSearch",
        "Poll a search result, honoring Retry-After, until ready or timeout_seconds.",
        {
            "search_id": _SEARCH_ID,
            "timeout_seconds": {"type": "number", "exclusiveMinimum": 0, "maximum": 600},
        },
        ["search_id"],
    ),
    _tool(
        "index_search_cancel",
        "cancelIndexSearch",
        "Request cancellation; returns the authoritative observation.",
        {"search_id": _SEARCH_ID, "idempotency_key": _KEY},
        ["search_id"],
    ),
    _tool(
        "index_contents",
        "readIndexContents",
        "Read an exact byte window of a cited source revision.",
        {
            "contribution_id": {"type": "string", "pattern": r"^ctr_[0-9a-f]{32}$"},
            "revision_id": {"type": "string", "pattern": r"^rev_[0-9a-f]{32}$"},
            "asset_id": {"type": "string", "minLength": 1},
            "start_byte": {"type": "integer", "minimum": 0},
            "max_bytes": {"type": "integer", "minimum": 1, "maximum": 16384},
            "idempotency_key": _KEY,
        },
        ["contribution_id", "revision_id"],
    ),
)

_BY_NAME: dict[str, ToolDefinition] = {tool["name"]: tool for tool in INDEX_TOOLS}


def find_index_tool(name: str) -> ToolDefinition | None:
    """Return the Index tool definition for `name`, if registered."""
    return _BY_NAME.get(name)


async def dispatch_index_tool(
    client: AsyncSynthClient, operation_id: str, arguments: Mapping[str, JsonValue]
) -> BaseModel:
    """Execute one validated Index tool through the public SDK.

    `operation_id` comes from a resolved Index tool definition; any other value is
    a programming error and raises `ValueError` rather than answering `null`.
    """
    operation = IndexOperation(operation_id)
    key = optional(arguments, "idempotency_key", str)
    match operation:
        case "getIndexCapabilities":
            return await client.index.capabilities()
        case "searchIndex":
            return await client.index.search(
                required(arguments, "query", str),
                collections=optional(arguments, "collections", list[str]),
                result_count=optional(arguments, "result_count", int),
                idempotency_key=key,
            )
        case "createIndexSearch":
            return await client.index.start(
                required(arguments, "query", str),
                collections=optional(arguments, "collections", list[str]),
                result_count=optional(arguments, "result_count", int),
                maximum_charge=optional(arguments, "maximum_charge", str),
                deadline_seconds=optional(arguments, "deadline_seconds", int),
                idempotency_key=key,
            )
        case "getIndexSearch":
            return await client.index.get(required(arguments, "search_id", str))
        case "getIndexSearchByReceipt":
            return await client.index.get_by_receipt(required(arguments, "receipt_id", str))
        case "getIndexSearchByRequest":
            return await client.index.get_by_request(required(arguments, "request_id", str))
        case "getIndexSearchResult":
            return await client.index.result(required(arguments, "search_id", str))
        case "waitIndexSearch":
            timeout = optional(arguments, "timeout_seconds", float)
            return await client.index.wait(
                required(arguments, "search_id", str),
                timeout_seconds=INDEX_WAIT_TOOL_SECONDS_DEFAULT if timeout is None else timeout,
            )
        case "cancelIndexSearch":
            return await client.index.cancel(
                required(arguments, "search_id", str), idempotency_key=key
            )
        case "readIndexContents":
            return await client.index.contents(
                required(arguments, "contribution_id", str),
                required(arguments, "revision_id", str),
                asset_id=optional(arguments, "asset_id", str),
                start_byte=optional(arguments, "start_byte", int),
                max_bytes=optional(arguments, "max_bytes", int),
                idempotency_key=key,
            )

"""Stdio MCP tools for typed run objective reads and answer exports (SYN-6121)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._arguments import required

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic import BaseModel, JsonValue

    from synth_ai.aclient import AsyncSynthClient

    from .tools import ToolDefinition

__all__ = ["OBJECTIVE_TOOLS", "dispatch_objective_tool", "find_objective_tool"]

_RUN_ID_SCHEMA: dict[str, JsonValue] = {
    "type": "string",
    "minLength": 1,
    "maxLength": 128,
}
_OBJECTIVE_ID_SCHEMA: dict[str, JsonValue] = {
    "type": "string",
    "minLength": 1,
    "maxLength": 128,
}

OBJECTIVE_TOOLS: tuple[ToolDefinition, ...] = (
    {
        "name": "swarms_run_objectives_list",
        "description": (
            "Read a run's objectives (OEQ/DEO), guidance coverage, metric measurements, "
            "claims, verdicts, and answer export states."
        ),
        "scope": "swarms:read",
        "access": "scoped",
        "operationId": "listRunObjectives",
        "inputSchema": {
            "type": "object",
            "properties": {"run_id": _RUN_ID_SCHEMA},
            "required": ["run_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "swarms_run_objective_get",
        "description": (
            "Read one run objective with criteria, metric measurements, claims, verdict, "
            "answer export state, and bounded revision history."
        ),
        "scope": "swarms:read",
        "access": "scoped",
        "operationId": "getRunObjective",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": _RUN_ID_SCHEMA,
                "objective_id": _OBJECTIVE_ID_SCHEMA,
            },
            "required": ["run_id", "objective_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "swarms_run_objective_answer",
        "description": (
            "Read one objective's answer export state (pending, available, superseded, absent) "
            "and verified answer payload when available."
        ),
        "scope": "swarms:read",
        "access": "scoped",
        "operationId": "getRunObjectiveAnswer",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": _RUN_ID_SCHEMA,
                "objective_id": _OBJECTIVE_ID_SCHEMA,
            },
            "required": ["run_id", "objective_id"],
            "additionalProperties": False,
        },
    },
)

_BY_NAME: dict[str, ToolDefinition] = {tool["name"]: tool for tool in OBJECTIVE_TOOLS}


def find_objective_tool(name: str) -> ToolDefinition | None:
    """Return the stdio objective tool definition for `name`, if registered."""
    return _BY_NAME.get(name)


async def dispatch_objective_tool(
    client: AsyncSynthClient,
    operation_id: str,
    arguments: Mapping[str, JsonValue],
) -> BaseModel | None:
    """Execute one validated stdio objective tool against AsyncSynthClient."""
    match operation_id:
        case "listRunObjectives":
            return await client.swarms.list_objectives(required(arguments, "run_id", str))
        case "getRunObjective":
            return await client.swarms.get_objective(
                required(arguments, "run_id", str),
                required(arguments, "objective_id", str),
            )
        case "getRunObjectiveAnswer":
            return await client.swarms.get_objective_answer(
                required(arguments, "run_id", str),
                required(arguments, "objective_id", str),
            )
        case _:
            return None

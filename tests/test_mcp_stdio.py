from __future__ import annotations

import os
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from synth_ai.mcp.index_tools import INDEX_TOOLS
from synth_ai.mcp.objectives import OBJECTIVE_TOOLS
from synth_ai.mcp.tools import TOOLS

if TYPE_CHECKING:
    from pathlib import Path

_BLOCK_OPTIONAL_MCP_IMPORTS = """
import importlib.abc
import sys

blocked = set(sys.argv[1].split(","))

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in blocked:
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None

sys.meta_path.insert(0, _Blocker())
"""


def _run_without_optional_packages(
    blocked_packages: tuple[str, ...], body: str, extra_args: list[str]
) -> subprocess.CompletedProcess[str]:
    script = _BLOCK_OPTIONAL_MCP_IMPORTS + "\n" + body
    return subprocess.run(
        [sys.executable, "-c", script, ",".join(blocked_packages), *extra_args],
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_mcp_modules_import_and_help_succeeds_without_mcp_extra() -> None:
    body = """
import sys
import synth_ai.mcp.elicitation
import synth_ai.mcp.events
import synth_ai.mcp.objectives
import synth_ai.mcp.progress
import synth_ai.mcp.server
import synth_ai.mcp.tasks

assert "mcp" not in sys.modules
assert "jsonschema" not in sys.modules

sys.argv = ["synth-ai-mcp", "--help"]
synth_ai.mcp.server.main()
"""
    result = _run_without_optional_packages(("mcp", "jsonschema"), body, [])
    assert result.returncode == 0, result.stderr
    assert "usage: synth-ai-mcp" in result.stdout
    assert result.stderr == ""


@pytest.mark.parametrize("blocked", [("mcp", "jsonschema"), ("mcp",), ("jsonschema",)])
@pytest.mark.parametrize(
    "cli_args", [[], ["--env", "local"], ["--upload-root", "__MISSING_ROOT__"]]
)
def test_mcp_main_emits_install_guidance_when_mcp_extra_absent(
    tmp_path: Path, blocked: tuple[str, ...], cli_args: list[str]
) -> None:
    resolved_args = [
        str(tmp_path / "absent-root") if arg == "__MISSING_ROOT__" else arg for arg in cli_args
    ]
    body = """
import sys
from synth_ai.mcp.server import main

sys.argv = ["synth-ai-mcp", *sys.argv[2:]]
main()
"""
    result = _run_without_optional_packages(blocked, body, resolved_args)
    assert result.returncode == 1
    assert result.stdout == ""
    assert "Install synth-ai[mcp] to run the MCP server" in result.stderr
    assert "synth-ai[mcp]" in result.stderr
    assert "Traceback" not in result.stderr
    assert "ModuleNotFoundError" not in result.stderr


def test_mcp_serve_and_build_server_raise_install_guidance_when_mcp_absent() -> None:
    check_script = """
import asyncio
from synth_ai import AsyncSynthClient
from synth_ai.mcp.server import build_server, serve

async def run() -> None:
    try:
        await serve()
    except RuntimeError as error:
        assert "Install synth-ai[mcp]" in str(error), str(error)
    else:
        raise AssertionError("serve did not fail when mcp was absent")
    async with AsyncSynthClient("fixture", base_url="https://example.test") as client:
        try:
            build_server(client, upload_descriptor=None)
        except RuntimeError as error:
            assert "Install synth-ai[mcp]" in str(error), str(error)
        else:
            raise AssertionError("build_server did not fail when mcp was absent")

asyncio.run(run())
"""
    result = _run_without_optional_packages(("mcp", "jsonschema"), check_script, [])
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("grant", [False, True])
async def test_stdio_catalog_and_error_signal(tmp_path, grant):
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from mcp.types import TextContent

    env = dict(os.environ, SYNTH_API_KEY="fixture", SYNTH_AUTH_FILE=str(tmp_path / "absent.json"))
    args = ["-c", "from synth_ai.mcp.server import main; main()"]
    if grant:
        args += ["--upload-root", str(tmp_path)]
    params = StdioServerParameters(command=sys.executable, args=args, env=env)
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            catalog = await session.list_tools()
            expected: dict[str, Any] = {
                t["name"]: t["inputSchema"] for t in (*TOOLS, *OBJECTIVE_TOOLS, *INDEX_TOOLS)
            }
            if grant:
                from synth_ai.mcp.directory import NAME, SCHEMA

                expected[NAME] = SCHEMA
                refused = await session.call_tool(NAME, {"idempotency_key": ""})
                assert refused.isError
                content = refused.content[0]
                assert isinstance(content, TextContent)
                assert "tool_arguments_invalid" in content.text
            assert {t.name: t.inputSchema for t in catalog.tools} == expected
            result = await session.call_tool("unknown_tool", {})
            assert result.isError

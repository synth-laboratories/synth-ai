"""Contract tests for SYN-6136 artifact diff across async SDK, sync SDK, CLI, and MCP."""

from __future__ import annotations

import hashlib
import json

import httpx
import pytest
from pydantic import JsonValue

from synth_ai import (
    ArtifactDiff,
    ArtifactDiffEntry,
    AsyncSynthClient,
    SynthClient,
    cli,
)
from synth_ai._generated.models import HostedArtifactDiff, HostedArtifactDiffEntryStatus
from synth_ai.errors import ForbiddenError, InvalidRequestError, NotFoundError
from synth_ai.mcp.research_dispatch import dispatch_research
from synth_ai.mcp.server import call_tool

BASE_URL = "https://research.example.test"


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _problem(status: int, code: str, detail: str) -> httpx.Response:
    return httpx.Response(
        status,
        json={
            "type": f"https://docs.usesynth.ai/errors/{code}",
            "title": code,
            "status": status,
            "instance": "urn:request:artifact_diff_test",
            "code": code,
            "detail": detail,
            "service": "core",
            "stage": "research",
            "retryable": False,
            "outcome": "not_accepted",
        },
        headers={"X-Request-Id": "req_artifact_diff_test"},
    )


def _diff_transport(calls: list[tuple[str, dict[str, str]]]) -> httpx.MockTransport:
    revisions: dict[str, list[str]] = {
        "art_001": ["# Results\nv1\n", "# Results\nv2\n", "# Results\nv2\n"],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("authorization", "")
        if auth == "Bearer sk_other_org":
            return _problem(403, "insufficient_scope", "cross-org access denied")
        if request.method != "GET" or not request.url.path.startswith("/v1/artifacts/"):
            return _problem(404, "route_not_found", "route not found")
        if not request.url.path.endswith("/diff"):
            return _problem(404, "route_not_found", "route not found")

        artifact_id = request.url.path.split("/")[3]
        calls.append((request.url.path, dict(request.url.params)))
        bodies = revisions.get(artifact_id)
        if bodies is None:
            return _problem(404, "artifact_not_found", "artifact not found")

        raw_to = request.url.params.get("to_revision")
        raw_from = request.url.params.get("from_revision")
        try:
            to_rev = int(raw_to) if raw_to is not None else len(bodies)
            from_rev = int(raw_from) if raw_from is not None else max(1, to_rev - 1)
        except ValueError:
            return _problem(422, "artifact_revision_invalid", "invalid revision")

        if from_rev < 1 or to_rev < 1:
            return _problem(422, "artifact_revision_invalid", "revision must be >= 1")
        if from_rev > len(bodies) or to_rev > len(bodies):
            return _problem(404, "artifact_revision_not_found", "revision not found")

        before = bodies[from_rev - 1]
        after = bodies[to_rev - 1]
        changed = before != after
        entry: dict[str, JsonValue] = {
            "path": "content.md",
            "status": "modified" if changed else "unchanged",
            "media_type": "text/markdown; charset=utf-8",
            "from_digest": _digest(before),
            "to_digest": _digest(after),
            "from_bytes": len(before.encode("utf-8")),
            "to_bytes": len(after.encode("utf-8")),
        }
        if changed:
            entry["patch"] = f"--- a/content.md\n+++ b/content.md\n-{before}+{after}"

        return httpx.Response(
            200,
            json={
                "artifact_id": artifact_id,
                "from_revision": from_rev,
                "to_revision": to_rev,
                "added": 0,
                "modified": 1 if changed else 0,
                "removed": 0,
                "unchanged": 0 if changed else 1,
                "entries": [entry],
            },
        )

    return httpx.MockTransport(handler)


async def test_async_diff_artifact_defaults_revisions_and_refusals() -> None:
    assert ArtifactDiff is HostedArtifactDiff
    calls: list[tuple[str, dict[str, str]]] = []
    transport = _diff_transport(calls)

    async with httpx.AsyncClient(transport=transport) as http:
        async with AsyncSynthClient("sk_org_a", base_url=BASE_URL, http_client=http) as client:
            default_diff = await client.artifacts.diff_artifact("art_001")
            assert default_diff.artifact_id == "art_001"
            assert default_diff.from_revision == 2
            assert default_diff.to_revision == 3
            assert default_diff.unchanged == 1
            assert default_diff.entries[0].status == HostedArtifactDiffEntryStatus.UNCHANGED
            assert isinstance(default_diff.entries[0], ArtifactDiffEntry)

            explicit_diff = await client.artifacts.diff_artifact(
                "art_001", from_revision=1, to_revision=2
            )
            assert explicit_diff.modified == 1
            assert explicit_diff.entries[0].status == HostedArtifactDiffEntryStatus.MODIFIED
            assert explicit_diff.entries[0].patch is not None

            with pytest.raises(NotFoundError) as missing_rev:
                await client.artifacts.diff_artifact("art_001", from_revision=1, to_revision=99)
            assert missing_rev.value.code == "artifact_revision_not_found"

            with pytest.raises(InvalidRequestError) as bad_rev:
                await client.artifacts.diff_artifact("art_001", from_revision=0, to_revision=2)
            assert bad_rev.value.code == "artifact_revision_invalid"

            with pytest.raises(NotFoundError) as missing_art:
                await client.artifacts.diff_artifact("art_missing")
            assert missing_art.value.code == "artifact_not_found"

        async with AsyncSynthClient(
            "sk_other_org", base_url=BASE_URL, http_client=http
        ) as other_client:
            with pytest.raises(ForbiddenError) as forbidden:
                await other_client.artifacts.diff_artifact("art_001")
            assert forbidden.value.code == "insufficient_scope"

    assert calls[0] == ("/v1/artifacts/art_001/diff", {})
    assert calls[1] == ("/v1/artifacts/art_001/diff", {"from_revision": "1", "to_revision": "2"})


def test_sync_and_cli_diff_artifact(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, dict[str, str]]] = []
    transport = _diff_transport(calls)

    with SynthClient(
        "sk_org_a", base_url=BASE_URL, http_client=httpx.AsyncClient(transport=transport)
    ) as client:
        sync_diff = client.artifacts.diff_artifact("art_001", from_revision=1, to_revision=2)
        assert sync_diff.artifact_id == "art_001"
        assert sync_diff.modified == 1

    monkeypatch.setenv("SYNTH_API_KEY", "sk_org_a")
    code = cli.main(
        [
            "--base-url",
            BASE_URL,
            "artifacts",
            "diff",
            "art_001",
            "--from-revision",
            "1",
            "--to-revision",
            "2",
        ],
        http_client=httpx.AsyncClient(transport=transport),
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["artifact_id"] == "art_001"
    assert payload["from_revision"] == 1
    assert payload["to_revision"] == 2
    assert payload["modified"] == 1
    assert payload["entries"][0]["path"] == "content.md"


async def test_mcp_swarms_artifact_diff_and_dispatch() -> None:
    calls: list[tuple[str, dict[str, str]]] = []
    transport = _diff_transport(calls)

    async with httpx.AsyncClient(transport=transport) as http:
        async with AsyncSynthClient("sk_org_a", base_url=BASE_URL, http_client=http) as client:
            tool_payload = json.loads(
                await call_tool(
                    client,
                    "swarms_artifact_diff",
                    {"artifact_id": "art_001", "from_revision": 1, "to_revision": 2},
                )
            )
            assert tool_payload["artifact_id"] == "art_001"
            assert tool_payload["modified"] == 1

            model = await dispatch_research(
                client,
                "diffArtifact",
                {"artifact_id": "art_001", "from_revision": 2, "to_revision": 3},
            )
            assert isinstance(model, HostedArtifactDiff)
            assert model.unchanged == 1

            with pytest.raises(ValueError, match="missing required argument\\(s\\): artifact_id"):
                await call_tool(client, "swarms_artifact_diff", {"from_revision": 1})

            with pytest.raises(InvalidRequestError) as refused:
                await call_tool(client, "swarms_artifact_diff", {"artifact_id": 123})
            assert refused.value.code == "tool_arguments_invalid"

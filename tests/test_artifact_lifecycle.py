"""Contract tests for conditional artifact lifecycle across async/sync SDK, CLI, and MCP."""

from __future__ import annotations

import json

import httpx
import pytest

from synth_ai import ArtifactLifecycle, AsyncSynthClient, SynthClient, cli
from synth_ai._generated.models import HostedArtifactLifecycle
from synth_ai.errors import ConflictError, InvalidRequestError
from synth_ai.mcp.research_dispatch import dispatch_research
from synth_ai.mcp.server import call_tool

_BASE = "https://research.example.test"
_PATH = "/v1/artifacts/art_fixture/lifecycle"
_ACTIVE = {
    "artifact_id": "art_fixture",
    "revision_id": "rev_current",
    "digest_sha256": "e" * 64,
    "generation": 2,
    "archived": False,
}


async def test_lifecycle_wire_and_discovery_filter() -> None:
    assert ArtifactLifecycle is HostedArtifactLifecycle
    seen_keys: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == _PATH:
            return httpx.Response(200, json=_ACTIVE)
        if request.method == "PUT" and request.url.path == _PATH:
            key = request.headers.get("Idempotency-Key", "")
            assert key
            seen_keys.append(key)
            body = json.loads(request.content)
            if body["archived"]:
                assert body == {
                    "revision_id": "rev_current",
                    "expected_generation": 2,
                    "archived": True,
                }
                return httpx.Response(200, json={**_ACTIVE, "generation": 3, "archived": True})
            assert body == {
                "revision_id": "rev_current",
                "expected_generation": 3,
                "archived": False,
            }
            return httpx.Response(200, json={**_ACTIVE, "generation": 4, "archived": False})
        assert request.url.path == "/v1/notebooks/notebook/artifacts"
        assert request.url.params["include_archived"] == "true"
        return httpx.Response(200, json={"items": [], "has_more": False})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        async with AsyncSynthClient("fixture-only", base_url=_BASE, http_client=http) as client:
            active = await client.artifacts.get_artifact_lifecycle("art_fixture")
            archived = await client.artifacts.set_artifact_lifecycle(
                active.artifact_id,
                revision_id=active.revision_id,
                expected_generation=active.generation,
                archived=True,
                idempotency_key="idem-lifecycle-archive",
            )
            assert archived.generation == 3 and archived.archived
            assert archived.digest_sha256 == active.digest_sha256
            restored = await client.artifacts.set_artifact_lifecycle(
                archived.artifact_id,
                revision_id=archived.revision_id,
                expected_generation=archived.generation,
                archived=False,
            )
            assert restored.generation == 4 and not restored.archived
            assert (
                await client.artifacts.list_artifacts("notebook", include_archived=True)
            ).items == []

    assert seen_keys[0] == "idem-lifecycle-archive"
    assert len(seen_keys) == 2 and seen_keys[1] != seen_keys[0]


def test_sync_lifecycle_stale_is_typed() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "PUT" and request.url.path == _PATH
        assert request.headers["Idempotency-Key"] == "idem-sync-stale"
        return httpx.Response(
            409,
            headers={"Content-Type": "application/problem+json"},
            json={
                "type": "https://docs.usesynth.ai/errors/artifact_revision_stale",
                "title": "Stale artifact revision",
                "status": 409,
                "instance": "urn:request:fixture",
                "code": "artifact_revision_stale",
                "detail": "Current revision changed",
                "service": "core",
                "stage": "research",
                "retryable": False,
                "outcome": "not_accepted",
            },
        )

    http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with SynthClient("fixture-only", base_url=_BASE, http_client=http) as client:
        with pytest.raises(ConflictError, match="artifact_revision_stale") as refusal:
            client.artifacts.set_artifact_lifecycle(
                "art_fixture",
                revision_id="rev_old",
                expected_generation=2,
                archived=True,
                idempotency_key="idem-sync-stale",
            )
        assert refusal.value.code == "artifact_revision_stale"


def test_cli_artifact_lifecycle_and_include_archived(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: list[tuple[str, str, dict[str, str], str | None, dict[str, object] | None]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content) if request.content else None
        observed.append(
            (
                request.method,
                request.url.path,
                dict(request.url.params),
                request.headers.get("Idempotency-Key"),
                payload,
            )
        )
        if request.method == "GET" and request.url.path == _PATH:
            return httpx.Response(200, json=_ACTIVE)
        if request.method == "PUT" and request.url.path == _PATH:
            assert isinstance(payload, dict)
            next_gen = int(payload["expected_generation"]) + 1
            return httpx.Response(
                200, json={**_ACTIVE, "generation": next_gen, "archived": payload["archived"]}
            )
        return httpx.Response(200, json={"items": [], "has_more": False})

    transport = httpx.MockTransport(respond)
    monkeypatch.setenv("SYNTH_API_KEY", "fixture-only")

    code = cli.main(
        ["--base-url", _BASE, "artifacts", "lifecycle", "art_fixture"],
        http_client=httpx.AsyncClient(transport=transport),
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out) == _ACTIVE

    code = cli.main(
        [
            "--base-url",
            _BASE,
            "artifacts",
            "set-lifecycle",
            "art_fixture",
            "--revision-id",
            "rev_current",
            "--expected-generation",
            "2",
            "--archive",
            "--idempotency-key",
            "idem-cli-archive",
        ],
        http_client=httpx.AsyncClient(transport=transport),
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out) == {**_ACTIVE, "generation": 3, "archived": True}

    code = cli.main(
        [
            "--base-url",
            _BASE,
            "artifacts",
            "set-lifecycle",
            "art_fixture",
            "--revision-id",
            "rev_current",
            "--expected-generation",
            "3",
            "--restore",
            "--idempotency-key",
            "idem-cli-restore",
        ],
        http_client=httpx.AsyncClient(transport=transport),
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out) == {**_ACTIVE, "generation": 4, "archived": False}

    code = cli.main(
        [
            "--base-url",
            _BASE,
            "artifacts",
            "list",
            "--notebook-id",
            "nb_1",
            "--include-archived",
        ],
        http_client=httpx.AsyncClient(transport=transport),
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out) == {"items": [], "has_more": False}

    bad = cli.main(
        [
            "--base-url",
            _BASE,
            "artifacts",
            "set-lifecycle",
            "art_fixture",
            "--revision-id",
            "rev_current",
            "--expected-generation",
            "2",
        ],
        http_client=httpx.AsyncClient(transport=transport),
    )
    assert bad == 1
    assert "--archive" in capsys.readouterr().err

    assert observed[0][:3] == ("GET", _PATH, {})
    assert observed[1] == (
        "PUT",
        _PATH,
        {},
        "idem-cli-archive",
        {"revision_id": "rev_current", "expected_generation": 2, "archived": True},
    )
    assert observed[2] == (
        "PUT",
        _PATH,
        {},
        "idem-cli-restore",
        {"revision_id": "rev_current", "expected_generation": 3, "archived": False},
    )
    assert observed[3][:3] == ("GET", "/v1/notebooks/nb_1/artifacts", {"include_archived": "true"})


async def test_mcp_dispatch_artifact_lifecycle_and_include_archived() -> None:
    list_params: list[dict[str, str]] = []
    seen_key: list[str | None] = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == _PATH:
            return httpx.Response(200, json=_ACTIVE)
        if request.method == "PUT" and request.url.path == _PATH:
            seen_key.append(request.headers.get("Idempotency-Key"))
            body = json.loads(request.content)
            return httpx.Response(
                200, json={**_ACTIVE, "generation": 3, "archived": body["archived"]}
            )
        list_params.append(dict(request.url.params))
        return httpx.Response(200, json={"items": [], "has_more": False})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        async with AsyncSynthClient("fixture-only", base_url=_BASE, http_client=http) as client:
            got = await dispatch_research(
                client, "getArtifactLifecycle", {"artifact_id": "art_fixture"}
            )
            assert isinstance(got, HostedArtifactLifecycle)
            assert got.generation == 2 and not got.archived

            updated = await dispatch_research(
                client,
                "setArtifactLifecycle",
                {
                    "artifact_id": "art_fixture",
                    "body": {
                        "revision_id": "rev_current",
                        "expected_generation": 2,
                        "archived": True,
                    },
                    "idempotency_key": "idem-mcp-archive",
                },
            )
            assert isinstance(updated, HostedArtifactLifecycle)
            assert updated.generation == 3 and updated.archived
            assert seen_key == ["idem-mcp-archive"]

            await dispatch_research(client, "listNotebookArtifacts", {"notebook_id": "nb_1"})
            await dispatch_research(
                client,
                "listNotebookArtifacts",
                {"notebook_id": "nb_1", "include_archived": True},
            )
            assert list_params == [{}, {"include_archived": "true"}]

            with pytest.raises(InvalidRequestError) as refused:
                await dispatch_research(
                    client,
                    "listNotebookArtifacts",
                    {"notebook_id": "nb_1", "include_archived": "true"},
                )
            assert refused.value.code == "tool_arguments_invalid"

            tool_got = json.loads(
                await call_tool(
                    client, "swarms_artifact_lifecycle_get", {"artifact_id": "art_fixture"}
                )
            )
            assert tool_got == _ACTIVE

            tool_set = json.loads(
                await call_tool(
                    client,
                    "swarms_artifact_lifecycle_set",
                    {
                        "artifact_id": "art_fixture",
                        "body": {
                            "revision_id": "rev_current",
                            "expected_generation": 2,
                            "archived": True,
                        },
                        "idempotency_key": "idem-mcp-tool-archive",
                    },
                )
            )
            assert tool_set == {**_ACTIVE, "generation": 3, "archived": True}
            assert seen_key == ["idem-mcp-archive", "idem-mcp-tool-archive"]

            with pytest.raises(
                ValueError, match="missing required argument\\(s\\): idempotency_key"
            ):
                await call_tool(
                    client,
                    "swarms_artifact_lifecycle_set",
                    {
                        "artifact_id": "art_fixture",
                        "body": {
                            "revision_id": "rev_current",
                            "expected_generation": 2,
                            "archived": True,
                        },
                    },
                )

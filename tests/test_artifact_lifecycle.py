"""The SDK preserves lifecycle CAS inputs and the server's stale refusal."""

from __future__ import annotations

import json

import httpx
import pytest

from synth_ai import AsyncSynthClient, SynthClient
from synth_ai.errors import ConflictError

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
    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == _PATH:
            return httpx.Response(200, json=_ACTIVE)
        if request.method == "PUT" and request.url.path == _PATH:
            assert json.loads(request.content) == {
                "revision_id": "rev_current",
                "expected_generation": 2,
                "archived": True,
            }
            return httpx.Response(200, json={**_ACTIVE, "generation": 3, "archived": True})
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
            )
            assert archived.generation == 3 and archived.archived
            assert archived.digest_sha256 == active.digest_sha256
            assert (
                await client.artifacts.list_artifacts("notebook", include_archived=True)
            ).items == []


def test_sync_lifecycle_stale_is_typed() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "PUT" and request.url.path == _PATH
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
            )
        assert refusal.value.code == "artifact_revision_stale"

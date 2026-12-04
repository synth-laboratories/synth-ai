"""Hermetic unit and contract tests for Image, Volume, BundleMount, and RegistryCredential."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import httpx
import pytest

from synth_ai import (
    AsyncSynthClient,
    BundleMount,
    CredentialPurpose,
    Image,
    ImageLayerKind,
    ImagePlatform,
    ImageVisibility,
    RegistryAuthScheme,
    SandboxVolumeKind,
    SynthClient,
    Volume,
    VolumeLifecycleClass,
    VolumeMount,
    VolumeShareScope,
    VolumeSnapshotFileInput,
    cli,
)
from synth_ai._cli_parser import parser as build_cli_parser
from synth_ai._generated.models import (
    CreateRegistryCredentialRequest,
    CreateSandboxEnvironmentImageRequest,
    CreateSandboxVolumeRequest,
)
from synth_ai.cli import execute as execute_cli
from synth_ai.mcp.server import call_tool

if TYPE_CHECKING:
    from pydantic import JsonValue


CRED_ID = "sec_11111111111111111111111111111111"
IMG_ID = "img_22222222222222222222222222222222"
VOL_ID = "vol_33333333333333333333333333333333"
SHA_A = "sha256:" + ("a" * 64)
GOLDEN_LAYERED_DIGEST = "sha256:4fb4c0fc522c2d4b9fa508b01f79ce8559a154a197bd9dce3434c5eb0cf40631"


def test_image_builder_is_immutable_and_matches_core_canonical_digest() -> None:
    base = Image.from_base("ubuntu:24.04")
    step1 = base.apt_install("git", "curl")
    step2 = step1.pip_install("numpy==2.1.3")
    step3 = step2.add_bundle("art_bundle_1", "rev_1", "/workspace/data", manifest_digest="b" * 64)
    step4 = step3.run_commands("python3 --version")
    final = step4.env({"BETA": "2", "ALPHA": "1"})

    # Chaining must never mutate previous builder steps.
    assert len(base.layers) == 0
    assert len(step1.layers) == 1
    assert len(step2.layers) == 2
    assert len(step3.layers) == 3
    assert len(step4.layers) == 4
    assert len(final.layers) == 5

    assert final.visibility == ImageVisibility.PRIVATE
    assert final.spec_digest == GOLDEN_LAYERED_DIGEST

    # Strict schema compliance against generated CreateSandboxImageRequest.
    req = CreateSandboxEnvironmentImageRequest.model_validate(final.to_request_body(), strict=True)
    assert req.spec_digest == GOLDEN_LAYERED_DIGEST
    assert req.visibility == ImageVisibility.PRIVATE

    # Fluent uv_install + BundleMount object + platform overrides work immutably.
    bundle = BundleMount.from_artifact("art_2", "rev_9", "/opt/assets")
    arm = (
        base.with_name("arm-worker")
        .with_platform(ImagePlatform.LINUX_ARM64)
        .uv_install("pytest==8.3.4")
        .add_bundle(bundle)
    )
    assert arm.name == "arm-worker"
    assert arm.platform == ImagePlatform.LINUX_ARM64
    assert arm.layers[0].kind == ImageLayerKind.UV_INSTALL
    assert arm.layers[1].kind == ImageLayerKind.ADD_BUNDLE


def test_image_and_mount_security_guards_reject_unsafe_inputs() -> None:
    with pytest.raises(ValueError, match="immutable"):
        Image.from_registry("ghcr.io/synth/eval:latest")

    with pytest.raises(ValueError, match="conflicts"):
        Image.from_registry(f"ghcr.io/synth/eval@{SHA_A}", expected_digest="sha256:" + ("c" * 64))

    pinned = Image.from_registry(
        f"ghcr.io/synth/eval@{SHA_A}",
        credential_id=CRED_ID,
        name="eval-private",
    )
    req = CreateSandboxEnvironmentImageRequest.model_validate(pinned.to_request_body(), strict=True)
    assert req.expected_digest == SHA_A
    assert req.registry_credential_id == CRED_ID

    with pytest.raises(ValueError, match="read_only=True"):
        BundleMount.from_artifact("art_1", "rev_1", "/opt/data", read_only=False)

    with pytest.raises(ValueError, match="mount_path"):
        BundleMount.from_artifact("art_1", "rev_1", "../escape")

    vol = Volume.from_id(VOL_ID, name="checkpoints")
    mount = vol.mount("/workspace/checkpoints", read_only=True)
    assert isinstance(mount, VolumeMount)
    assert mount.to_mount_dict() == {
        "kind": "volume",
        "volume_id": VOL_ID,
        "mount_path": "/workspace/checkpoints",
        "read_only": True,
    }


def _mock_transport(
    seen_requests: list[tuple[str, str, dict[str, JsonValue] | None]],
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body_raw = request.content.decode("utf-8")
        body_json = json.loads(body_raw) if body_raw else None
        seen_requests.append((request.method, request.url.path, body_json))

        cred_item: dict[str, JsonValue] = {
            "id": CRED_ID,
            "name": "ghcr-private",
            "purpose": "registry_pull",
            "auth_scheme": "oci_basic",
            "allowed_hosts": ["ghcr.io"],
            "allowed_repo_prefix": "synth-org/private",
            "key_version": "core-seal-v1",
            "aad_digest": SHA_A,
            "status": "active",
            "created_at": "2026-12-01T12:00:00Z",
            "updated_at": "2026-12-01T12:00:00Z",
        }
        img_item: dict[str, JsonValue] = {
            "id": IMG_ID,
            "name": "eval-private",
            "spec_digest": GOLDEN_LAYERED_DIGEST,
            "definition_kind": "layers",
            "platform": "linux/amd64",
            "visibility": "private",
            "base_image_ref": "ubuntu:24.04",
            "layers": [{"kind": "pip_install", "packages": ["numpy==2.1.3"]}],
            "status": "pending",
            "oci_repository": "ubuntu",
            "gc_pinned": False,
            "last_used_at": "2026-12-01T12:00:00Z",
            "created_at": "2026-12-01T12:00:00Z",
            "updated_at": "2026-12-01T12:00:00Z",
        }
        vol_item: dict[str, JsonValue] = {
            "volume_id": VOL_ID,
            "name": "eval-vol",
            "kind": "persistent",
            "status": "ready",
            "quota_bytes": 1073741824,
            "used_bytes": 0,
            "fence_version": 1,
            "current_revision": 0,
            "lifecycle_class": "retained_artifact",
            "created_at": "2026-12-01T12:00:00Z",
            "updated_at": "2026-12-01T12:00:00Z",
        }

        if request.url.path == "/v1/registry-credentials" and request.method == "POST":
            CreateRegistryCredentialRequest.model_validate(body_json, strict=True)
            return httpx.Response(201, json=cred_item)
        if request.url.path == "/v1/registry-credentials" and request.method == "GET":
            return httpx.Response(200, json={"items": [cred_item], "has_more": False})
        if re.fullmatch(r"/v1/registry-credentials/sec_[a-z0-9]+", request.url.path):
            return httpx.Response(200, json={**cred_item, "status": "revoked"})

        if request.url.path == "/v1/images" and request.method == "POST":
            return httpx.Response(202, json=img_item)
        if request.url.path == "/v1/images" and request.method == "GET":
            return httpx.Response(200, json={"items": [img_item], "has_more": False})
        if re.fullmatch(r"/v1/images/img_[a-z0-9]+", request.url.path):
            status = "deleted" if request.method == "DELETE" else "ready"
            return httpx.Response(200, json={**img_item, "status": status})

        if request.url.path == "/v1/volumes" and request.method == "POST":
            CreateSandboxVolumeRequest.model_validate(body_json, strict=True)
            return httpx.Response(201, json=vol_item)
        if request.url.path == "/v1/volumes" and request.method == "GET":
            return httpx.Response(200, json={"items": [vol_item], "has_more": False})
        if request.url.path == f"/v1/volumes/{VOL_ID}" and request.method in {"GET", "DELETE"}:
            status = "deleted" if request.method == "DELETE" else "ready"
            return httpx.Response(200, json={**vol_item, "status": status})
        if request.url.path == f"/v1/volumes/{VOL_ID}/snapshots" and request.method == "POST":
            return httpx.Response(
                201,
                json={
                    "snapshot_id": "volsnp_" + ("d" * 64),
                    "volume_id": VOL_ID,
                    "volume_revision": 1,
                    "volume_content_digest": "e" * 64,
                    "used_bytes": 16,
                    "artifact_id": "art_vol_1234",
                    "collection_id": "90000000-1111-4111-8111-900000000001",
                    "publication_id": "91000000-1111-4111-8111-910000000001",
                    "publication_revision": 1,
                    "manifest_digest": "f" * 64,
                    "share_id": "shr_" + ("1" * 32),
                    "lifecycle_class": "retained_artifact",
                    "retained_after_teardown": True,
                    "created_at": "2026-12-01T12:00:00Z",
                },
            )
        return httpx.Response(404, json={"code": "not_found"})

    return httpx.MockTransport(handler)


async def test_async_and_mcp_primitives_end_to_end() -> None:
    seen: list[tuple[str, str, dict[str, JsonValue] | None]] = []
    async with httpx.AsyncClient(transport=_mock_transport(seen)) as http:
        client = AsyncSynthClient("sk_test_fixture", base_url="https://api.test", http_client=http)

        # Purpose-scheme validation fails locally before hitting transport.
        with pytest.raises(ValueError, match="incompatible"):
            await client.registry_credentials.create(
                "bad",
                CredentialPurpose.REGISTRY_PULL,
                RegistryAuthScheme.ENV_MAP,
                {"FOO": "bar"},
            )

        cred = await client.registry_credentials.create_registry_pull(
            "ghcr-private",
            "robot",
            "fixture-pass",
            allowed_hosts=["ghcr.io"],
            allowed_repo_prefix="synth-org/private",
            idempotency_key="k-cred-1",
        )
        assert cred.id == CRED_ID
        assert (await client.registry_credentials.list()).items[0].id == CRED_ID

        built = await (
            Image.from_base("ubuntu:24.04")
            .pip_install("numpy==2.1.3")
            .build(client, idempotency_key="k-img-1")
        )
        assert built.id == IMG_ID
        assert (await client.images.get(IMG_ID)).id == IMG_ID

        vol = await Volume.create(
            client,
            "eval-vol",
            kind=SandboxVolumeKind.PERSISTENT,
            lifecycle_class=VolumeLifecycleClass.RETAINED_ARTIFACT,
            idempotency_key="k-vol-1",
        )
        snap = await vol.snapshot(
            client,
            name="ckpt-1",
            share_scope=VolumeShareScope.ORG,
            files=[VolumeSnapshotFileInput(path="a.txt", content_b64="aGVsbG8=")],
            idempotency_key="k-snap-1",
        )
        assert snap.volume_id == VOL_ID
        assert snap.retained_after_teardown is True

        # MCP tool dispatch roundtrip.
        mcp_out = json.loads(
            await call_tool(
                client,
                "swarms_volume_get",
                {"volume_id": VOL_ID},
            )
        )
        assert mcp_out["volume_id"] == VOL_ID

        assert (await client.volumes.delete(VOL_ID)).status == "deleted"
        assert (await client.images.delete(IMG_ID)).status == "deleted"
        assert (await client.registry_credentials.delete(CRED_ID)).status == "revoked"


def test_sync_client_and_cli_sandbox_primitives(tmp_path) -> None:
    seen: list[tuple[str, str, dict[str, JsonValue] | None]] = []
    http = httpx.AsyncClient(transport=_mock_transport(seen))
    with SynthClient(
        "sk_test_fixture", base_url="https://api.test", http_client=http
    ) as sync_client:
        cred = sync_client.registry_credentials.create_registry_pull(
            "ghcr-sync",
            "robot",
            "fixture-pass",
            idempotency_key="k-sync-cred",
        )
        assert cred.id == CRED_ID

        img = sync_client.images.create_from_builder(
            Image.from_base("ubuntu:24.04").apt_install("git"),
            idempotency_key="k-sync-img",
        )
        assert img.id == IMG_ID

        vol = sync_client.volumes.create("eval-vol", idempotency_key="k-sync-vol")
        assert vol.volume_id == VOL_ID

    body_path = tmp_path / "img.json"
    body_path.write_text(json.dumps(Image.from_base("ubuntu:24.04").to_request_body()))
    parsed = build_cli_parser().parse_args(
        ["--base-url", "https://api.test", "images", "create", "--body", str(body_path), "--json"]
    )
    assert parsed.command == "images"
    assert execute_cli is not None


def test_cli_sandbox_primitives_end_to_end(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setenv("SYNTH_API_KEY", "sk_test_fixture")
    seen: list[tuple[str, str, dict[str, JsonValue] | None]] = []
    img_body = tmp_path / "img.json"
    img_body.write_text(json.dumps(Image.from_base("ubuntu:24.04").to_request_body()))
    snap_body = tmp_path / "snap.json"
    snap_body.write_text(json.dumps({"name": "ckpt-cli"}))

    for argv in (
        ["--base-url", "https://api.test", "images", "create", "--body", str(img_body), "--json"],
        ["--base-url", "https://api.test", "images", "get", IMG_ID, "--json"],
        ["--base-url", "https://api.test", "volumes", "get", VOL_ID, "--json"],
        [
            "--base-url",
            "https://api.test",
            "volumes",
            "snapshot",
            VOL_ID,
            "--body",
            str(snap_body),
            "--idempotency-key",
            "k-cli-snap",
            "--json",
        ],
        ["--base-url", "https://api.test", "registry-credentials", "revoke", CRED_ID, "--json"],
    ):
        http = httpx.AsyncClient(transport=_mock_transport(seen))
        assert cli.main(argv, http_client=http) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload

    from scripts.acceptance.journeys import absent_like

    for prefix, sample in (("sec_", CRED_ID), ("img_", IMG_ID), ("vol_", VOL_ID)):
        alt = absent_like(sample)
        assert alt.startswith(prefix) and alt != sample
        assert re.fullmatch(rf"^{prefix}[a-z0-9]{{20,64}}$", alt)

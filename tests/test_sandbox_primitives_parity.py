"""Contract parity tests for registry credentials, private images, and sandbox volumes."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING
from uuid import UUID

import httpx
import pytest
from pydantic import ValidationError

from synth_ai import (
    AsyncSynthClient,
    BundleMount,
    CredentialPurpose,
    Image,
    RegistryAuthScheme,
    SandboxVolumeKind,
    Volume,
    VolumeSnapshotFileInput,
    cli,
)
from synth_ai._generated.models import (
    CreateSandboxEnvironmentImageRequest,
    SandboxEnvironmentImage,
)
from synth_ai._generated.operations import OPERATIONS
from synth_ai._sync import VolumesClient
from synth_ai._validation import safe_validation_detail
from synth_ai.diagnostics import OperationDiagnostic
from synth_ai.errors import ConflictError, InvalidRequestError, raise_for_response
from synth_ai.mcp.tools import TOOLS
from synth_ai.sandbox_primitives import AsyncVolumes

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue


CRED_ID = "sec_11111111111111111111111111111111"
IMG_ID = "img_22222222222222222222222222222222"
VOL_ID = "vol_33333333333333333333333333333333"
SHA_A = "sha256:" + ("a" * 64)
GOLDEN_LAYERED_DIGEST = "sha256:4fb4c0fc522c2d4b9fa508b01f79ce8559a154a197bd9dce3434c5eb0cf40631"


async def test_registry_credentials_idempotency_filter_revoke_and_no_secret_leak(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_sentinel = "super-secret-registry-password-never-exposed"
    seen: list[tuple[str, str, dict[str, str], dict[str, JsonValue] | None]] = []
    diagnostics: list[OperationDiagnostic] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        seen.append((request.method, str(request.url), dict(request.headers), body))
        cred_record: dict[str, JsonValue] = {
            "id": CRED_ID,
            "name": "cred-name",
            "purpose": str(
                (body or {}).get("purpose") or request.url.params.get("purpose") or "registry_pull"
            ),
            "auth_scheme": str((body or {}).get("auth_scheme") or "oci_basic"),
            "allowed_hosts": ["ghcr.io"],
            "allowed_repo_prefix": "synth-org/private",
            "key_version": "core-seal-v1",
            "aad_digest": SHA_A,
            "status": "active",
            "created_at": "2026-12-01T12:00:00Z",
            "updated_at": "2026-12-01T12:00:00Z",
        }
        if request.url.path == "/v1/registry-credentials" and request.method == "POST":
            idem = request.headers.get("idempotency-key", "")
            if idem == "caller-replay-key":
                return httpx.Response(
                    200, headers={"Idempotent-Replayed": "true"}, json=cred_record
                )
            return httpx.Response(201, json=cred_record)
        if request.url.path == "/v1/registry-credentials" and request.method == "GET":
            assert request.url.params.get("purpose") == "bucket_mount"
            return httpx.Response(
                200,
                json={
                    "items": [
                        {**cred_record, "purpose": "bucket_mount", "auth_scheme": "s3_static"}
                    ],
                    "has_more": False,
                },
            )
        if request.url.path == f"/v1/registry-credentials/{CRED_ID}" and request.method == "DELETE":
            return httpx.Response(200, json={**cred_record, "status": "revoked"})
        return httpx.Response(404, json={"code": "not_found"})

    caplog.set_level("DEBUG")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = AsyncSynthClient(
            "sk_test_fixture",
            base_url="https://api.test",
            http_client=http,
            diagnostic_hook=diagnostics.append,
        )
        # Omitting idempotency_key auto-generates a valid UUIDv4 Idempotency-Key header.
        auto_cred = await client.registry_credentials.create(
            "auto-key-cred",
            CredentialPurpose.REGISTRY_PULL,
            RegistryAuthScheme.OCI_BASIC,
            {"REGISTRY_USERNAME": "robot", "REGISTRY_PASSWORD": secret_sentinel},
            allowed_hosts=["ghcr.io"],
        )
        auto_hdr = seen[0][2]["idempotency-key"]
        assert UUID(auto_hdr).version == 4

        # Caller-supplied Idempotency-Key + 200 replay handling.
        replayed = await client.registry_credentials.create_registry_pull(
            "caller-key-cred",
            "robot",
            secret_sentinel,
            idempotency_key="caller-replay-key",
        )
        assert replayed.id == CRED_ID
        assert seen[1][2]["idempotency-key"] == "caller-replay-key"

        # GET /v1/registry-credentials filters by purpose.
        filtered = await client.registry_credentials.list(purpose=CredentialPurpose.BUCKET_MOUNT)
        assert (
            len(filtered.items) == 1 and filtered.items[0].purpose == CredentialPurpose.BUCKET_MOUNT
        )

        # DELETE /v1/registry-credentials/{id} via delete() and revoke().
        revoked = await client.registry_credentials.revoke(CRED_ID)
        assert revoked.status == "revoked"
        assert (await client.registry_credentials.delete(CRED_ID)).status == "revoked"

        # Local Pydantic errors & safe_validation_detail must never expose secret_payload values.
        with pytest.raises(ValidationError) as exc_info:
            await client.registry_credentials.create(
                "",
                CredentialPurpose.REGISTRY_PULL,
                RegistryAuthScheme.OCI_BASIC,
                {"REGISTRY_USERNAME": "robot", "REGISTRY_PASSWORD": secret_sentinel},
            )
        assert secret_sentinel not in str(exc_info.value)
        assert secret_sentinel not in safe_validation_detail(exc_info.value)

    assert secret_sentinel not in auto_cred.model_dump_json()
    assert secret_sentinel not in caplog.text
    for diag in diagnostics:
        assert secret_sentinel not in repr(diag)


def test_cli_registry_credential_validation_refusal_hides_secret(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret_sentinel = "super-secret-registry-password-never-exposed"
    monkeypatch.setenv("SYNTH_API_KEY", "sk_test_fixture")
    bad_body = tmp_path / "bad_cred.json"
    bad_body.write_text(
        json.dumps(
            {
                "name": "",
                "purpose": "registry_pull",
                "auth_scheme": "oci_basic",
                "secret_payload": {
                    "REGISTRY_USERNAME": "robot",
                    "REGISTRY_PASSWORD": secret_sentinel,
                },
            }
        )
    )
    bad_http = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(500)))
    code = cli.main(
        [
            "--base-url",
            "https://api.test",
            "registry-credentials",
            "create",
            "--body",
            str(bad_body),
            "--json",
        ],
        http_client=bad_http,
    )
    assert code == cli.EXIT_CLIENT_ERROR
    captured = capsys.readouterr()
    assert secret_sentinel not in captured.out
    assert secret_sentinel not in captured.err


async def test_images_canonical_spec_digest_constructors_statuses_and_guards() -> None:
    # Mount path normalization aligns trailing/duplicate slashes before computing spec_digest.
    clean_bundle_img = (
        Image.from_base("ubuntu:24.04")
        .apt_install("git", "curl")
        .pip_install("numpy==2.1.3")
        .add_bundle("art_bundle_1", "rev_1", "/workspace/data", manifest_digest="b" * 64)
        .run_commands("python3 --version")
        .env({"BETA": "2", "ALPHA": "1"})
    )
    slash_bundle_img = (
        Image.from_base("ubuntu:24.04")
        .apt_install("git", "curl")
        .pip_install("numpy==2.1.3")
        .add_bundle("art_bundle_1", "rev_1", "/workspace//data/", manifest_digest="b" * 64)
        .run_commands("python3 --version")
        .env({"BETA": "2", "ALPHA": "1"})
    )
    assert slash_bundle_img.spec_digest == clean_bundle_img.spec_digest == GOLDEN_LAYERED_DIGEST
    parsed_slash_req = CreateSandboxEnvironmentImageRequest.model_validate(
        slash_bundle_img.to_request_body(), strict=True
    )
    assert parsed_slash_req.layers is not None
    assert parsed_slash_req.layers[2].mount_path == "/workspace/data"

    # Registry ref canonical JSON + digest parity.
    reg_img = Image.from_registry(f"ghcr.io/synth/eval@{SHA_A}")
    expected_reg_json = (
        f'{{"base_image_digest":"{SHA_A}","base_image_ref":"ghcr.io/synth/eval@{SHA_A}",'
        '"build_args":{},"definition_kind":"registry_ref","dockerfile_path":"",'
        '"layers":[],"platform":"linux/amd64","registry_credential_id":"",'
        '"schema_version":"synth.sandbox-image-spec.v1","source_manifest_digest":"",'
        '"source_publication_id":"","visibility":"private"}'
    )
    assert reg_img.canonical_json() == expected_reg_json
    assert reg_img.spec_digest == "sha256:" + hashlib.sha256(expected_reg_json.encode()).hexdigest()

    # Dockerfile artifact canonical JSON + digest parity.
    pub_id = "91000000-1111-4111-8111-910000000001"
    df_img = Image.from_dockerfile_artifact(
        pub_id,
        "b" * 64,
        dockerfile_path="docker/eval.Dockerfile",
        base_image_ref="python:3.12-slim",
        base_image_digest=SHA_A,
        build_args={"Z_ARG": "2", "A_ARG": "1"},
    )
    expected_df_json = (
        f'{{"base_image_digest":"{SHA_A}","base_image_ref":"python:3.12-slim",'
        '"build_args":{"A_ARG":"1","Z_ARG":"2"},"definition_kind":"dockerfile_artifact",'
        '"dockerfile_path":"docker/eval.Dockerfile","layers":[],"platform":"linux/amd64",'
        '"registry_credential_id":"","schema_version":"synth.sandbox-image-spec.v1",'
        f'"source_manifest_digest":"{"b" * 64}","source_publication_id":"{pub_id}","visibility":"private"}}'
    )
    assert df_img.canonical_json() == expected_df_json
    assert df_img.spec_digest == "sha256:" + hashlib.sha256(expected_df_json.encode()).hexdigest()
    CreateSandboxEnvironmentImageRequest.model_validate(df_img.to_request_body(), strict=True)

    # Local security & validation guards matching Go Core.
    with pytest.raises(ValueError, match="immutable"):
        Image.from_base("ubuntu:latest")
    with pytest.raises(ValueError, match="immutable"):
        Image.from_registry("ghcr.io/synth/eval", require_immutable_pin=False)
    with pytest.raises(ValueError, match="immutable"):
        Image.from_dockerfile_artifact(pub_id, "b" * 64, base_image_ref="python:latest")
    with pytest.raises(ValueError, match="forbidden container mount_path"):
        BundleMount.from_artifact("art_1", "rev_1", "/etc/passwd")
    with pytest.raises(ValueError, match="dockerfile_path"):
        Image.from_dockerfile_artifact(pub_id, "b" * 64, dockerfile_path="/abs/Dockerfile")
    with pytest.raises(ValueError, match="name"):
        Image.from_base("ubuntu:24.04").with_name("   ")

    # Rejects public visibility locally and on wire.
    with pytest.raises(ValidationError):
        CreateSandboxEnvironmentImageRequest.model_validate(
            {
                "definition_kind": "registry_ref",
                "image_ref": f"ghcr.io/synth/eval@{SHA_A}",
                "visibility": "public",
            }
        )

    assert "modal_image_id" not in SandboxEnvironmentImage.model_fields

    # Wire status coverage: 201 create (pinned registry_ref), 200 cache_hit=true, GET, DELETE, 422 public refusal.
    base_img: dict[str, JsonValue] = {
        "id": IMG_ID,
        "name": "eval-pinned",
        "spec_digest": reg_img.spec_digest,
        "definition_kind": "registry_ref",
        "platform": "linux/amd64",
        "visibility": "private",
        "base_image_ref": f"ghcr.io/synth/eval@{SHA_A}",
        "base_image_digest": SHA_A,
        "layers": [],
        "status": "ready",
        "oci_repository": "ghcr.io/synth/eval",
        "resolved_image_digest": SHA_A,
        "gc_pinned": False,
        "last_used_at": "2026-12-01T12:00:00Z",
        "created_at": "2026-12-01T12:00:00Z",
        "updated_at": "2026-12-01T12:00:00Z",
    }
    post_count = 0

    def img_handler(request: httpx.Request) -> httpx.Response:
        nonlocal post_count
        if request.url.path == "/v1/images" and request.method == "POST":
            post_count += 1
            if post_count == 1:
                return httpx.Response(201, json=base_img)
            return httpx.Response(200, json={**base_img, "cache_hit": True})
        if request.url.path == "/v1/images" and request.method == "GET":
            return httpx.Response(200, json={"items": [base_img], "has_more": False})
        if request.url.path == f"/v1/images/{IMG_ID}" and request.method == "GET":
            return httpx.Response(200, json=base_img)
        if request.url.path == f"/v1/images/{IMG_ID}" and request.method == "DELETE":
            return httpx.Response(200, json={**base_img, "status": "deleted"})
        return httpx.Response(404, json={"code": "not_found"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(img_handler)) as http:
        client = AsyncSynthClient("sk_test_fixture", base_url="https://api.test", http_client=http)
        created = await reg_img.build(client)
        assert created.id == IMG_ID and created.status == "ready"
        cached = await reg_img.build(client)
        assert cached.id == IMG_ID and cached.cache_hit is True
        with pytest.raises(ValidationError):
            await client.images.create_raw(
                {
                    "definition_kind": "registry_ref",
                    "image_ref": f"ghcr.io/synth/eval@{SHA_A}",
                    "visibility": "public",
                }
            )
        with pytest.raises(InvalidRequestError) as refusal:
            raise_for_response(
                httpx.Response(
                    422,
                    request=httpx.Request("POST", "https://api.test/v1/images"),
                    json={
                        "type": "about:blank",
                        "title": "Unprocessable Entity",
                        "status": 422,
                        "code": "image_visibility_private_only",
                        "detail": "images are strictly private-by-default and cannot be marked public or shared",
                        "instance": "/v1/images",
                        "service": "core",
                        "stage": "sandbox_primitives",
                        "outcome": "not_accepted",
                    },
                )
            )
        assert refusal.value.code == "image_visibility_private_only"
        assert (await client.images.list(status="ready")).items[0].id == IMG_ID
        assert (await client.images.get(IMG_ID)).resolved_image_digest == SHA_A
        assert (await client.images.delete(IMG_ID)).status == "deleted"


async def test_volumes_snapshots_and_absence_of_unregistered_get_snapshots_route() -> None:
    # Contract & SDK/CLI/MCP must never invent or expose GET /v1/volumes/{volume_id}/snapshots.
    assert not any(
        op["method"] == "GET" and "/snapshots" in op["path"] for op in OPERATIONS.values()
    )
    assert not any(
        tool["operationId"] in OPERATIONS
        and OPERATIONS[tool["operationId"]]["method"] == "GET"
        and "/snapshots" in OPERATIONS[tool["operationId"]]["path"]
        for tool in TOOLS
    )
    for cls in (AsyncVolumes, VolumesClient):
        assert not hasattr(cls, "snapshots")
        assert not hasattr(cls, "list_snapshots")
        assert not hasattr(cls, "get_snapshots")

    seen: list[tuple[str, str, dict[str, JsonValue] | None]] = []
    snap_id = "volsnp_" + ("d" * 64)
    snap_pub_id = "91000000-1111-4111-8111-910000000001"
    in_use_delete = False

    def vol_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        seen.append((request.method, request.url.path, body))
        base_vol: dict[str, JsonValue] = {
            "volume_id": VOL_ID,
            "name": "byo-weights",
            "kind": "byo_bucket",
            "status": "ready",
            "quota_bytes": 1073741824,
            "used_bytes": 128,
            "fence_version": 2,
            "current_revision": 1,
            "last_content_digest": "e" * 64,
            "last_snapshot_id": snap_id,
            "last_snapshot_publication_id": snap_pub_id,
            "last_snapshot_digest": "f" * 64,
            "lifecycle_class": "retained_artifact",
            "bucket_name": "weights-bucket",
            "bucket_key_prefix": "runs/",
            "bucket_credential_id": CRED_ID,
            "created_at": "2026-12-01T12:00:00Z",
            "updated_at": "2026-12-01T12:05:00Z",
        }
        if request.url.path == "/v1/volumes" and request.method == "POST":
            assert UUID(request.headers["idempotency-key"]).version == 4
            return httpx.Response(201, json=base_vol)
        if request.url.path == f"/v1/volumes/{VOL_ID}" and request.method == "GET":
            return httpx.Response(200, json=base_vol)
        if request.url.path == f"/v1/volumes/{VOL_ID}/snapshots" and request.method == "POST":
            # Optional media_type omitted when None (must never emit media_type: null).
            files = (body or {}).get("files", [])
            if files:
                assert "media_type" not in files[0]
            return httpx.Response(
                201,
                json={
                    "snapshot_id": snap_id,
                    "volume_id": VOL_ID,
                    "volume_revision": 1,
                    "volume_content_digest": "e" * 64,
                    "used_bytes": 16,
                    "artifact_id": "art_vol_1234",
                    "collection_id": "90000000-1111-4111-8111-900000000001",
                    "publication_id": snap_pub_id,
                    "publication_revision": 1,
                    "manifest_digest": "f" * 64,
                    "lifecycle_class": "retained_artifact",
                    "retained_after_teardown": True,
                    "created_at": "2026-12-01T12:05:00Z",
                },
            )
        if request.url.path == f"/v1/volumes/{VOL_ID}" and request.method == "DELETE":
            if in_use_delete:
                return httpx.Response(
                    409,
                    json={
                        "type": "about:blank",
                        "title": "Conflict",
                        "status": 409,
                        "code": "volume_in_use",
                        "detail": "cannot delete volume while mounted by a running sandbox",
                        "instance": f"/v1/volumes/{VOL_ID}",
                        "service": "core",
                        "stage": "sandbox_mounts",
                        "outcome": "not_accepted",
                    },
                )
            return httpx.Response(200, json={**base_vol, "status": "deleted"})
        return httpx.Response(404, json={"code": "not_found"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(vol_handler)) as http:
        client = AsyncSynthClient("sk_test_fixture", base_url="https://api.test", http_client=http)
        vol = await Volume.create(
            client,
            "byo-weights",
            kind=SandboxVolumeKind.BYO_BUCKET,
            bucket_name="weights-bucket",
            bucket_key_prefix="runs/",
            bucket_credential_id=CRED_ID,
        )
        assert vol.id == VOL_ID and vol.kind == SandboxVolumeKind.BYO_BUCKET
        fetched = await client.volumes.get(VOL_ID)
        assert fetched.last_snapshot_id == snap_id
        assert fetched.last_snapshot_publication_id == snap_pub_id
        assert fetched.last_snapshot_digest == "f" * 64

        snap = await vol.snapshot(
            client,
            files=[VolumeSnapshotFileInput(path="dir/a.txt", content_b64="aGVsbG8=")],
            operation_id="op-snap-files",
        )
        assert snap.snapshot_id == snap_id and snap.publication_id == snap_pub_id

        snap_empty = await client.volumes.snapshot(VOL_ID, name="metadata-only")
        assert snap_empty.snapshot_id == snap_id

        in_use_delete = True
        with pytest.raises(ConflictError) as conflict:
            await client.volumes.delete(VOL_ID)
        assert conflict.value.code == "volume_in_use"

        in_use_delete = False
        assert (await client.volumes.delete(VOL_ID)).status == "deleted"

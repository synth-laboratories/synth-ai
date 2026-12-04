"""Modal-style fluent builders and typed clients for Synth sandbox primitives.

Provides immutable value builders (`Image`, `BundleMount`, `Volume`, `VolumeMount`),
deterministic canonical `spec_digest` computation matching Core Postgres custody,
and purpose-typed credential helpers (`AsyncRegistryCredentials`, `AsyncImages`,
`AsyncVolumes`) with strict 1:1 async/sync parity.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._generated.models import (
    CredentialPurpose,
    CredentialStatus,
    ImageDefinitionKind,
    ImageLayer,
    ImageLayerKind,
    ImagePlatform,
    ImageVisibility,
    RegistryAuthScheme,
    RegistryCredential,
    RegistryCredentialPage,
    SandboxEnvironmentImage,
    SandboxEnvironmentImagePage,
    SandboxEnvironmentImageStatus,
    SandboxVolume,
    SandboxVolumeKind,
    SandboxVolumePage,
    SandboxVolumeSnapshot,
    SandboxVolumeStatus,
    VolumeLifecycleClass,
    VolumeShareScope,
    VolumeSnapshotFileInput,
)
from ._pagination import paginate
from ._sandbox_builders import BundleMount, Image, Volume, VolumeMount

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping, Sequence

    from pydantic import JsonValue

    from ._transport import Transport

__all__ = [
    "AsyncImages",
    "AsyncRegistryCredentials",
    "AsyncVolumes",
    "BundleMount",
    "CredentialPurpose",
    "CredentialStatus",
    "Image",
    "ImageDefinitionKind",
    "ImageLayer",
    "ImageLayerKind",
    "ImagePlatform",
    "ImageVisibility",
    "RegistryAuthScheme",
    "RegistryCredential",
    "RegistryCredentialPage",
    "SandboxEnvironmentImage",
    "SandboxEnvironmentImagePage",
    "SandboxEnvironmentImageStatus",
    "SandboxVolume",
    "SandboxVolumeKind",
    "SandboxVolumePage",
    "SandboxVolumeSnapshot",
    "SandboxVolumeStatus",
    "Volume",
    "VolumeLifecycleClass",
    "VolumeMount",
    "VolumeShareScope",
    "VolumeSnapshotFileInput",
]

_ALLOWED_SCHEMES: dict[CredentialPurpose, frozenset[RegistryAuthScheme]] = {
    CredentialPurpose.REGISTRY_PULL: frozenset(
        {
            RegistryAuthScheme.OCI_BASIC,
            RegistryAuthScheme.AWS_ECR_IAM,
            RegistryAuthScheme.AWS_ECR_OIDC,
            RegistryAuthScheme.GCP_ARTIFACT_SA,
        }
    ),
    CredentialPurpose.BUCKET_MOUNT: frozenset(
        {
            RegistryAuthScheme.S3_STATIC,
            RegistryAuthScheme.S3_OIDC,
            RegistryAuthScheme.GCS_HMAC,
        }
    ),
    CredentialPurpose.SANDBOX_ENV: frozenset({RegistryAuthScheme.ENV_MAP}),
    CredentialPurpose.OUTBOUND_HEADER: frozenset({RegistryAuthScheme.HTTP_HEADERS}),
}


def _validate_credential_purpose(
    purpose: CredentialPurpose | str,
    auth_scheme: RegistryAuthScheme | str,
) -> tuple[CredentialPurpose, RegistryAuthScheme]:
    p = CredentialPurpose(purpose)
    s = RegistryAuthScheme(auth_scheme)
    if s not in _ALLOWED_SCHEMES[p]:
        raise ValueError(f"auth_scheme {s.value!r} is incompatible with purpose {p.value!r}")
    return p, s


class AsyncRegistryCredentials:
    """Async client for purpose-typed, envelope-encrypted credentials (`/v1/registry-credentials`)."""

    def __init__(self, transport: Transport) -> None:
        self._transport = transport

    async def create(
        self,
        name: str,
        purpose: CredentialPurpose | str,
        auth_scheme: RegistryAuthScheme | str,
        secret_payload: Mapping[str, str],
        *,
        allowed_hosts: Sequence[str] | None = None,
        allowed_repo_prefix: str | None = None,
        operation_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> RegistryCredential:
        """Store a purpose-typed credential encrypted server-side without returning secrets."""
        parsed_purpose, parsed_scheme = _validate_credential_purpose(purpose, auth_scheme)
        body: dict[str, JsonValue] = {
            "name": name,
            "purpose": parsed_purpose.value,
            "auth_scheme": parsed_scheme.value,
            "secret_payload": dict(secret_payload),
        }
        if allowed_hosts is not None:
            body["allowed_hosts"] = list(allowed_hosts)
        if allowed_repo_prefix is not None:
            body["allowed_repo_prefix"] = allowed_repo_prefix
        if operation_id is not None:
            body["operation_id"] = operation_id
        return await self._transport.request(
            "createRegistryCredential",
            RegistryCredential,
            body=body,
            idempotency_key=idempotency_key,
        )

    async def create_registry_pull(
        self,
        name: str,
        username: str,
        password: str,
        *,
        allowed_hosts: Sequence[str] | None = None,
        allowed_repo_prefix: str | None = None,
        idempotency_key: str | None = None,
    ) -> RegistryCredential:
        """Create an `oci_basic` credential restricted strictly to `purpose='registry_pull'`."""
        return await self.create(
            name,
            CredentialPurpose.REGISTRY_PULL,
            RegistryAuthScheme.OCI_BASIC,
            {"REGISTRY_USERNAME": username, "REGISTRY_PASSWORD": password},
            allowed_hosts=allowed_hosts,
            allowed_repo_prefix=allowed_repo_prefix,
            idempotency_key=idempotency_key,
        )

    async def create_bucket_mount(
        self,
        name: str,
        access_key_id: str,
        secret_access_key: str,
        *,
        allowed_hosts: Sequence[str] | None = None,
        allowed_repo_prefix: str | None = None,
        idempotency_key: str | None = None,
    ) -> RegistryCredential:
        """Create an `s3_static` credential restricted strictly to `purpose='bucket_mount'`."""
        return await self.create(
            name,
            CredentialPurpose.BUCKET_MOUNT,
            RegistryAuthScheme.S3_STATIC,
            {
                "AWS_ACCESS_KEY_ID": access_key_id,
                "AWS_SECRET_ACCESS_KEY": secret_access_key,
            },
            allowed_hosts=allowed_hosts,
            allowed_repo_prefix=allowed_repo_prefix,
            idempotency_key=idempotency_key,
        )

    async def create_sandbox_env(
        self,
        name: str,
        env_vars: Mapping[str, str],
        *,
        idempotency_key: str | None = None,
    ) -> RegistryCredential:
        """Create an `env_map` credential restricted strictly to `purpose='sandbox_env'`."""
        return await self.create(
            name,
            CredentialPurpose.SANDBOX_ENV,
            RegistryAuthScheme.ENV_MAP,
            env_vars,
            idempotency_key=idempotency_key,
        )

    async def list(
        self,
        *,
        purpose: CredentialPurpose | str | None = None,
        limit: int = 20,
        cursor: str | None = None,
    ) -> RegistryCredentialPage:
        """List active credential metadata (never exposes encrypted secrets)."""
        return await self._transport.request(
            "listRegistryCredentials",
            RegistryCredentialPage,
            query={
                "purpose": CredentialPurpose(purpose).value if purpose is not None else None,
                "limit": limit,
                "cursor": cursor,
            },
        )

    async def iter(
        self,
        *,
        purpose: CredentialPurpose | str | None = None,
        limit: int = 20,
        cursor: str | None = None,
    ) -> AsyncGenerator[RegistryCredential, None]:
        """Yield every active credential metadata entry across cursor pages."""
        async for item in paginate(
            lambda next_cursor: self.list(purpose=purpose, limit=limit, cursor=next_cursor),
            cursor=cursor,
        ):
            yield item

    async def delete(self, credential_id: str) -> RegistryCredential:
        """Revoke a credential so it can no longer be resolved for new image pulls or mounts."""
        return await self._transport.request(
            "revokeRegistryCredential",
            RegistryCredential,
            path={"credential_id": credential_id},
        )

    async def revoke(self, credential_id: str) -> RegistryCredential:
        """Revoke a credential (alias for `delete`)."""
        return await self.delete(credential_id)


class AsyncImages:
    """Async client for private-by-default content-addressed sandbox images (`/v1/images`)."""

    def __init__(self, transport: Transport) -> None:
        self._transport = transport

    async def create_raw(
        self,
        body: Mapping[str, JsonValue],
        *,
        idempotency_key: str | None = None,
    ) -> SandboxEnvironmentImage:
        """Register an external pinned registry image or queue a private layered build."""
        return await self._transport.request(
            "createSandboxImage",
            SandboxEnvironmentImage,
            body=dict(body),
            idempotency_key=idempotency_key,
        )

    async def create_from_builder(
        self,
        image: Image,
        *,
        idempotency_key: str | None = None,
    ) -> SandboxEnvironmentImage:
        """Create or reuse a cached private image from a fluent `Image` builder."""
        return await self.create_raw(image.to_request_body(), idempotency_key=idempotency_key)

    async def list(
        self,
        *,
        status: SandboxEnvironmentImageStatus | str | None = None,
        limit: int = 20,
        cursor: str | None = None,
    ) -> SandboxEnvironmentImagePage:
        """List private sandbox images belonging to the caller's organization."""
        return await self._transport.request(
            "listSandboxImages",
            SandboxEnvironmentImagePage,
            query={
                "status": SandboxEnvironmentImageStatus(status).value
                if status is not None
                else None,
                "limit": limit,
                "cursor": cursor,
            },
        )

    async def iter(
        self,
        *,
        status: SandboxEnvironmentImageStatus | str | None = None,
        limit: int = 20,
        cursor: str | None = None,
    ) -> AsyncGenerator[SandboxEnvironmentImage, None]:
        """Yield every private sandbox image across cursor pages."""
        async for item in paginate(
            lambda next_cursor: self.list(status=status, limit=limit, cursor=next_cursor),
            cursor=cursor,
        ):
            yield item

    async def get(self, image_id: str) -> SandboxEnvironmentImage:
        """Read one private sandbox image by ID."""
        return await self._transport.request(
            "getSandboxImage",
            SandboxEnvironmentImage,
            path={"image_id": image_id},
        )

    async def delete(self, image_id: str) -> SandboxEnvironmentImage:
        """Soft-delete a private sandbox image when no running sandbox uses it."""
        return await self._transport.request(
            "deleteSandboxImage",
            SandboxEnvironmentImage,
            path={"image_id": image_id},
        )


class AsyncVolumes:
    """Async client for persistent and BYO-bucket sandbox volumes (`/v1/volumes`)."""

    def __init__(self, transport: Transport) -> None:
        self._transport = transport

    async def create(
        self,
        name: str,
        *,
        kind: SandboxVolumeKind | str = SandboxVolumeKind.PERSISTENT,
        run_id: str | None = None,
        quota_bytes: int | None = None,
        lifecycle_class: VolumeLifecycleClass | str | None = None,
        authorized_writers: Sequence[str] | None = None,
        bucket_name: str | None = None,
        bucket_endpoint_url: str | None = None,
        bucket_key_prefix: str | None = None,
        bucket_credential_id: str | None = None,
        oidc_auth_role_arn: str | None = None,
        expires_at: str | None = None,
        operation_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> SandboxVolume:
        """Provision a persistent or BYO-bucket sandbox volume."""
        body: dict[str, JsonValue] = {
            "name": name,
            "kind": SandboxVolumeKind(kind).value,
        }
        if operation_id is not None:
            body["operation_id"] = operation_id
        if run_id is not None:
            body["run_id"] = run_id
        if quota_bytes is not None:
            body["quota_bytes"] = quota_bytes
        if lifecycle_class is not None:
            body["lifecycle_class"] = VolumeLifecycleClass(lifecycle_class).value
        if authorized_writers is not None:
            body["authorized_writers"] = list(authorized_writers)
        if bucket_name is not None:
            body["bucket_name"] = bucket_name
        if bucket_endpoint_url is not None:
            body["bucket_endpoint_url"] = bucket_endpoint_url
        if bucket_key_prefix is not None:
            body["bucket_key_prefix"] = bucket_key_prefix
        if bucket_credential_id is not None:
            body["bucket_credential_id"] = bucket_credential_id
        if oidc_auth_role_arn is not None:
            body["oidc_auth_role_arn"] = oidc_auth_role_arn
        if expires_at is not None:
            body["expires_at"] = expires_at
        return await self._transport.request(
            "createSandboxVolume",
            SandboxVolume,
            body=body,
            idempotency_key=idempotency_key,
        )

    async def list(
        self,
        *,
        kind: SandboxVolumeKind | str | None = None,
        limit: int = 20,
        cursor: str | None = None,
    ) -> SandboxVolumePage:
        """List non-deleted sandbox volumes owned by the caller's organization."""
        return await self._transport.request(
            "listSandboxVolumes",
            SandboxVolumePage,
            query={
                "kind": SandboxVolumeKind(kind).value if kind is not None else None,
                "limit": limit,
                "cursor": cursor,
            },
        )

    async def iter(
        self,
        *,
        kind: SandboxVolumeKind | str | None = None,
        limit: int = 20,
        cursor: str | None = None,
    ) -> AsyncGenerator[SandboxVolume, None]:
        """Yield every sandbox volume belonging to the caller's organization."""
        async for item in paginate(
            lambda next_cursor: self.list(kind=kind, limit=limit, cursor=next_cursor),
            cursor=cursor,
        ):
            yield item

    async def get(self, volume_id: str) -> SandboxVolume:
        """Read one sandbox volume by ID."""
        return await self._transport.request(
            "getSandboxVolume",
            SandboxVolume,
            path={"volume_id": volume_id},
        )

    async def delete(self, volume_id: str) -> SandboxVolume:
        """Soft-delete a volume while refusing `409 volume_in_use` when mounted live."""
        return await self._transport.request(
            "deleteSandboxVolume",
            SandboxVolume,
            path={"volume_id": volume_id},
        )

    async def snapshot(
        self,
        volume_id: str,
        *,
        name: str | None = None,
        expected_revision: int | None = None,
        require_digest: bool | None = None,
        share_scope: VolumeShareScope | str | None = None,
        files: Sequence[VolumeSnapshotFileInput] | None = None,
        operation_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> SandboxVolumeSnapshot:
        """Capture an immutable Artifact Platform snapshot publication from a volume."""
        body: dict[str, JsonValue] = {}
        if operation_id is not None:
            body["operation_id"] = operation_id
        if name is not None:
            body["name"] = name
        if expected_revision is not None:
            body["expected_revision"] = expected_revision
        if require_digest is not None:
            body["require_digest"] = require_digest
        if share_scope is not None:
            body["share_scope"] = VolumeShareScope(share_scope).value
        if files is not None:
            body["files"] = [f.model_dump(mode="json", exclude_none=True) for f in files]
        return await self._transport.request(
            "createSandboxVolumeSnapshot",
            SandboxVolumeSnapshot,
            path={"volume_id": volume_id},
            body=body,
            idempotency_key=idempotency_key,
        )

"""MCP dispatch for registry credentials, private sandbox images, and volumes."""

from collections.abc import Mapping

from pydantic import BaseModel, JsonValue

from synth_ai._generated.models import (
    CreateRegistryCredentialRequest,
    CreateSandboxEnvironmentImageRequest,
    CreateSandboxVolumeRequest,
    CreateSandboxVolumeSnapshotRequest,
)
from synth_ai.aclient import AsyncSynthClient
from synth_ai.errors import ResponseContractError, local_problem

from ._arguments import optional, page_limit, required

__all__ = ["dispatch_sandbox"]


async def dispatch_sandbox(
    client: AsyncSynthClient, operation: str, arguments: Mapping[str, JsonValue]
) -> BaseModel | None:
    """Route sandbox data/environment primitive MCP tools to `AsyncSynthClient`."""
    match operation:
        case "createRegistryCredential":
            body = required(arguments, "body", CreateRegistryCredentialRequest)
            return await client.registry_credentials.create(
                body.name,
                body.purpose.value,
                body.auth_scheme.value,
                body.secret_payload,
                allowed_hosts=body.allowed_hosts,
                allowed_repo_prefix=body.allowed_repo_prefix,
                operation_id=body.operation_id,
                idempotency_key=optional(arguments, "idempotency_key", str),
            )
        case "listRegistryCredentials":
            return await client.registry_credentials.list(
                purpose=optional(arguments, "purpose", str),
                limit=page_limit(arguments),
                cursor=optional(arguments, "cursor", str),
            )
        case "revokeRegistryCredential":
            return await client.registry_credentials.delete(
                required(arguments, "credential_id", str)
            )
        case "createSandboxImage":
            body = required(arguments, "body", CreateSandboxEnvironmentImageRequest)
            return await client.images.create_raw(
                body.model_dump(mode="json", exclude_none=True),
                idempotency_key=optional(arguments, "idempotency_key", str),
            )
        case "listSandboxImages":
            return await client.images.list(
                status=optional(arguments, "status", str),
                limit=page_limit(arguments),
                cursor=optional(arguments, "cursor", str),
            )
        case "getSandboxImage":
            return await client.images.get(required(arguments, "image_id", str))
        case "deleteSandboxImage":
            return await client.images.delete(required(arguments, "image_id", str))
        case "createSandboxVolume":
            body = required(arguments, "body", CreateSandboxVolumeRequest)
            return await client.volumes.create(
                body.name,
                kind=body.kind.value if body.kind is not None else "persistent",
                run_id=body.run_id,
                quota_bytes=body.quota_bytes,
                lifecycle_class=body.lifecycle_class.value
                if body.lifecycle_class is not None
                else None,
                authorized_writers=body.authorized_writers,
                bucket_name=body.bucket_name,
                bucket_endpoint_url=body.bucket_endpoint_url,
                bucket_key_prefix=body.bucket_key_prefix,
                bucket_credential_id=body.bucket_credential_id,
                oidc_auth_role_arn=body.oidc_auth_role_arn,
                expires_at=body.expires_at,
                operation_id=body.operation_id,
                idempotency_key=optional(arguments, "idempotency_key", str),
            )
        case "listSandboxVolumes":
            return await client.volumes.list(
                kind=optional(arguments, "kind", str),
                limit=page_limit(arguments),
                cursor=optional(arguments, "cursor", str),
            )
        case "getSandboxVolume":
            return await client.volumes.get(required(arguments, "volume_id", str))
        case "deleteSandboxVolume":
            return await client.volumes.delete(required(arguments, "volume_id", str))
        case "createSandboxVolumeSnapshot":
            body = required(arguments, "body", CreateSandboxVolumeSnapshotRequest)
            return await client.volumes.snapshot(
                required(arguments, "volume_id", str),
                name=body.name,
                expected_revision=body.expected_revision,
                require_digest=body.require_digest,
                share_scope=body.share_scope.value if body.share_scope is not None else None,
                files=body.files,
                operation_id=body.operation_id,
                idempotency_key=optional(arguments, "idempotency_key", str),
            )
        case _:
            raise ResponseContractError(
                local_problem("mcp_operation_unbound", "mcp_dispatch", detail=operation)
            )

"""CLI subcommands for registry credentials, private images, and sandbox volumes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from pydantic import BaseModel, ValidationError

from ._generated.models import (
    CreateRegistryCredentialRequest,
    CreateSandboxEnvironmentImageRequest,
    CreateSandboxVolumeRequest,
    CreateSandboxVolumeSnapshotRequest,
    CredentialPurpose,
    SandboxEnvironmentImageStatus,
    SandboxVolumeKind,
)
from ._validation import safe_validation_detail

if TYPE_CHECKING:
    import argparse
    from collections.abc import Mapping

    from .aclient import AsyncSynthClient

__all__ = ["SANDBOX_COMMANDS", "configure_sandbox", "execute_sandbox"]

SANDBOX_COMMANDS = frozenset({"registry-credentials", "images", "volumes"})
M = TypeVar("M", bound=BaseModel)


def _read_body_bytes(path: str) -> bytes:
    try:
        return Path(path).read_bytes()
    except OSError as error:
        raise ValueError(f"--body unreadable: {path}: {type(error).__name__}") from error


async def _parse_body(model: type[M], path: str) -> M:
    raw = await asyncio.to_thread(_read_body_bytes, path)
    try:
        return model.model_validate_json(raw)
    except ValidationError as error:
        raise ValueError(
            f"--body invalid {model.__name__}: {safe_validation_detail(error)}"
        ) from None


def configure_sandbox(
    parsers: Mapping[str, argparse.ArgumentParser], common: argparse.ArgumentParser
) -> None:
    """Register CLI subcommands for `registry-credentials`, `images`, and `volumes`."""
    creds = parsers["registry-credentials"].add_subparsers(dest="resource_action", required=True)
    creds_create = creds.add_parser("create", parents=[common])
    creds_create.add_argument("--body", required=True, metavar="PATH")
    creds_create.add_argument("--idempotency-key")
    creds_list = creds.add_parser("list", parents=[common])
    creds_list.add_argument("--purpose", choices=[p.value for p in CredentialPurpose])
    creds_list.add_argument("--limit", type=int, default=20)
    creds_list.add_argument("--cursor")
    creds.add_parser("revoke", parents=[common]).add_argument("credential_id")

    imgs = parsers["images"].add_subparsers(dest="resource_action", required=True)
    imgs_create = imgs.add_parser("create", parents=[common])
    imgs_create.add_argument("--body", required=True, metavar="PATH")
    imgs_create.add_argument("--idempotency-key")
    imgs_list = imgs.add_parser("list", parents=[common])
    imgs_list.add_argument("--status", choices=[s.value for s in SandboxEnvironmentImageStatus])
    imgs_list.add_argument("--limit", type=int, default=20)
    imgs_list.add_argument("--cursor")
    imgs.add_parser("get", parents=[common]).add_argument("image_id")
    imgs.add_parser("delete", parents=[common]).add_argument("image_id")

    vols = parsers["volumes"].add_subparsers(dest="resource_action", required=True)
    vols_create = vols.add_parser("create", parents=[common])
    vols_create.add_argument("--body", required=True, metavar="PATH")
    vols_create.add_argument("--idempotency-key")
    vols_list = vols.add_parser("list", parents=[common])
    vols_list.add_argument("--kind", choices=[k.value for k in SandboxVolumeKind])
    vols_list.add_argument("--limit", type=int, default=20)
    vols_list.add_argument("--cursor")
    vols.add_parser("get", parents=[common]).add_argument("volume_id")
    vols.add_parser("delete", parents=[common]).add_argument("volume_id")
    vols_snap = vols.add_parser("snapshot", parents=[common])
    vols_snap.add_argument("volume_id")
    vols_snap.add_argument("--body", required=True, metavar="PATH")
    vols_snap.add_argument("--idempotency-key")


async def execute_sandbox(client: AsyncSynthClient, args: argparse.Namespace) -> BaseModel:
    """Execute one sandbox data/environment primitive CLI invocation."""
    if args.command == "registry-credentials":
        match args.resource_action:
            case "create":
                body = await _parse_body(CreateRegistryCredentialRequest, args.body)
                return await client.registry_credentials.create(
                    body.name,
                    body.purpose.value,
                    body.auth_scheme.value,
                    body.secret_payload,
                    allowed_hosts=body.allowed_hosts,
                    allowed_repo_prefix=body.allowed_repo_prefix,
                    operation_id=body.operation_id,
                    idempotency_key=args.idempotency_key,
                )
            case "list":
                return await client.registry_credentials.list(
                    purpose=args.purpose,
                    limit=args.limit,
                    cursor=args.cursor,
                )
            case "revoke":
                return await client.registry_credentials.delete(args.credential_id)
            case _:
                raise ValueError("unknown registry-credentials action")
    if args.command == "images":
        match args.resource_action:
            case "create":
                body = await _parse_body(CreateSandboxEnvironmentImageRequest, args.body)
                return await client.images.create_raw(
                    body.model_dump(mode="json", exclude_none=True),
                    idempotency_key=args.idempotency_key,
                )
            case "list":
                return await client.images.list(
                    status=args.status,
                    limit=args.limit,
                    cursor=args.cursor,
                )
            case "get":
                return await client.images.get(args.image_id)
            case "delete":
                return await client.images.delete(args.image_id)
            case _:
                raise ValueError("unknown images action")
    if args.command == "volumes":
        match args.resource_action:
            case "create":
                body = await _parse_body(CreateSandboxVolumeRequest, args.body)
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
                    idempotency_key=args.idempotency_key,
                )
            case "list":
                return await client.volumes.list(
                    kind=args.kind,
                    limit=args.limit,
                    cursor=args.cursor,
                )
            case "get":
                return await client.volumes.get(args.volume_id)
            case "delete":
                return await client.volumes.delete(args.volume_id)
            case "snapshot":
                body = await _parse_body(CreateSandboxVolumeSnapshotRequest, args.body)
                return await client.volumes.snapshot(
                    args.volume_id,
                    name=body.name,
                    expected_revision=body.expected_revision,
                    require_digest=body.require_digest,
                    share_scope=body.share_scope.value if body.share_scope is not None else None,
                    files=body.files,
                    operation_id=body.operation_id,
                    idempotency_key=args.idempotency_key,
                )
            case _:
                raise ValueError("unknown volumes action")
    raise ValueError(f"unknown sandbox primitive command: {args.command}")

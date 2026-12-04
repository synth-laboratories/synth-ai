"""Immutable Modal-style value builders for Image, Volume, VolumeMount, and BundleMount."""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ._generated.models import (
    ImageDefinitionKind,
    ImageLayer,
    ImageLayerKind,
    ImagePlatform,
    ImageVisibility,
    SandboxEnvironmentImage,
    SandboxVolume,
    SandboxVolumeKind,
    SandboxVolumeSnapshot,
    VolumeLifecycleClass,
    VolumeShareScope,
    VolumeSnapshotFileInput,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pydantic import JsonValue

    from .aclient import AsyncSynthClient

__all__ = ["BundleMount", "Image", "Volume", "VolumeMount"]

_SHA256_REF_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_VOL_ID_RE = re.compile(r"^vol_[a-z0-9]{20,64}$")
_MOUNT_PATH_RE = re.compile(r"^/[A-Za-z0-9._/@-]+(?:/[A-Za-z0-9._/@-]+)*$")
_FORBIDDEN_MOUNT_PREFIXES = (
    "/proc",
    "/sys",
    "/dev",
    "/etc",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/usr",
    "/var/run",
    "/tmp/synth-jobs",  # noqa: S108 -- denylisted container mount prefix matching Core
    "/var/lib/synth-workspaces",
)


def _split_image_digest(ref: str) -> tuple[str, str]:
    trimmed = ref.strip()
    if "@" not in trimmed:
        return trimmed, ""
    base, digest = trimmed.split("@", 1)
    if not _SHA256_REF_RE.fullmatch(digest):
        raise ValueError(f"invalid @sha256 image digest in reference: {ref!r}")
    return base, digest


def _ref_tag(base_no_digest: str) -> str:
    last_colon = base_no_digest.rfind(":")
    last_slash = base_no_digest.rfind("/")
    if last_colon <= last_slash:
        return ""
    return base_no_digest[last_colon + 1 :]


def _resolve_ref_and_digest(
    ref: str,
    digest_override: str | None,
    *,
    digest_label: str,
    require_pin: bool,
    reject_untagged: bool,
) -> str:
    base_no_digest, ref_digest = _split_image_digest(ref)
    resolved_digest = _opt_strip(digest_override)
    if resolved_digest and not _SHA256_REF_RE.fullmatch(resolved_digest):
        raise ValueError(f"{digest_label} must match sha256:<64 hex>")
    if ref_digest and resolved_digest and ref_digest != resolved_digest:
        raise ValueError(f"{digest_label} conflicts with @sha256 digest in ref")
    effective_digest = ref_digest or resolved_digest
    tag = _ref_tag(base_no_digest)
    if not effective_digest and (require_pin or tag == "latest" or (reject_untagged and tag == "")):
        if reject_untagged:
            raise ValueError("registry_ref requires immutable @sha256 digest or expected_digest")
        raise ValueError("immutable @sha256 digest required when pinning or using :latest")
    return effective_digest


def _validate_mount_path(path: str) -> str:
    trimmed = path.strip()
    if not trimmed or ".." in trimmed or "\x00" in trimmed or not trimmed.startswith("/"):
        raise ValueError(f"invalid container mount_path: {path!r}")
    cleaned = posixpath.normpath(re.sub(r"/+", "/", trimmed))
    if cleaned == "/" or len(cleaned) > 256 or not _MOUNT_PATH_RE.fullmatch(cleaned):
        raise ValueError(f"invalid container mount_path: {path!r}")
    if any(
        cleaned == reserved or cleaned.startswith(reserved + "/")
        for reserved in _FORBIDDEN_MOUNT_PREFIXES
    ):
        raise ValueError(f"forbidden container mount_path: {cleaned!r}")
    return cleaned


@dataclass(frozen=True, slots=True)
class BundleMount:
    """Immutable read-only Artifact Platform bundle mount attached to an image or sandbox."""

    mount_path: str
    read_only: bool = True
    artifact_id: str = ""
    revision_id: str = ""
    publication_id: str = ""
    manifest_digest: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "mount_path", _validate_mount_path(self.mount_path))
        if not self.read_only:
            raise ValueError("BundleMount is immutable and must have read_only=True")
        if self.manifest_digest and not _HEX64_RE.fullmatch(self.manifest_digest):
            raise ValueError("manifest_digest must be a 64-character lowercase hex SHA-256")
        has_art = bool(self.artifact_id and self.revision_id)
        has_pub = bool(self.publication_id)
        if not has_art and not has_pub:
            raise ValueError(
                "BundleMount requires either (artifact_id and revision_id) or publication_id"
            )

    @classmethod
    def from_artifact(
        cls,
        artifact_id: str,
        revision_id: str,
        mount_path: str,
        *,
        read_only: bool = True,
        publication_id: str = "",
        manifest_digest: str = "",
    ) -> BundleMount:
        """Bind a pinned artifact revision to a read-only container mount path."""
        return cls(
            mount_path=_validate_mount_path(mount_path),
            read_only=read_only,
            artifact_id=artifact_id.strip(),
            revision_id=revision_id.strip(),
            publication_id=publication_id.strip(),
            manifest_digest=manifest_digest.strip(),
        )

    @classmethod
    def from_publication(
        cls,
        publication_id: str,
        manifest_digest: str,
        mount_path: str,
        *,
        read_only: bool = True,
    ) -> BundleMount:
        """Bind a confirmed Artifact Platform publication digest to a read-only mount path."""
        return cls(
            mount_path=_validate_mount_path(mount_path),
            read_only=read_only,
            publication_id=publication_id.strip(),
            manifest_digest=manifest_digest.strip(),
        )

    def to_layer(self) -> ImageLayer:
        """Convert this bundle mount into a canonical `add_bundle` image layer."""
        return ImageLayer(
            kind=ImageLayerKind.ADD_BUNDLE,
            artifact_id=self.artifact_id or None,
            revision_id=self.revision_id or None,
            publication_id=self.publication_id or None,
            manifest_digest=self.manifest_digest or None,
            mount_path=self.mount_path,
        )

    def to_mount_dict(self) -> dict[str, JsonValue]:
        """Serialize this mount for sandbox launch payloads."""
        out: dict[str, JsonValue] = {
            "kind": "bundle_mount",
            "mount_path": self.mount_path,
            "read_only": True,
        }
        if self.artifact_id:
            out["artifact_id"] = self.artifact_id
        if self.revision_id:
            out["revision_id"] = self.revision_id
        if self.publication_id:
            out["publication_id"] = self.publication_id
        if self.manifest_digest:
            out["manifest_digest"] = self.manifest_digest
        return out


@dataclass(frozen=True, slots=True)
class VolumeMount:
    """Immutable mount attachment binding a `Volume` into a sandbox path."""

    volume_id: str
    mount_path: str
    read_only: bool = False

    def __post_init__(self) -> None:
        if not _VOL_ID_RE.fullmatch(self.volume_id):
            raise ValueError(f"invalid volume_id: {self.volume_id!r}")
        object.__setattr__(self, "mount_path", _validate_mount_path(self.mount_path))

    def to_mount_dict(self) -> dict[str, JsonValue]:
        """Serialize this mount attachment for sandbox launch requests."""
        return {
            "kind": "volume",
            "volume_id": self.volume_id,
            "mount_path": self.mount_path,
            "read_only": self.read_only,
        }


@dataclass(frozen=True, slots=True)
class Volume:
    """Ergonomic handle to a durable or BYO-bucket sandbox volume (`vol_...`)."""

    id: str
    name: str | None = None
    kind: SandboxVolumeKind = SandboxVolumeKind.PERSISTENT

    def __post_init__(self) -> None:
        if not _VOL_ID_RE.fullmatch(self.id):
            raise ValueError(f"invalid volume_id: {self.id!r}")

    @classmethod
    def from_id(
        cls,
        volume_id: str,
        *,
        name: str | None = None,
        kind: SandboxVolumeKind | str = SandboxVolumeKind.PERSISTENT,
    ) -> Volume:
        """Wrap an existing `vol_...` identifier without network calls."""
        return cls(id=volume_id.strip(), name=name, kind=SandboxVolumeKind(kind))

    @classmethod
    def from_record(cls, record: SandboxVolume) -> Volume:
        """Construct a `Volume` handle from a wire `SandboxVolume` record."""
        return cls(id=record.volume_id, name=record.name, kind=record.kind)

    @classmethod
    async def create(
        cls,
        client: AsyncSynthClient,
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
    ) -> Volume:
        """Create or idempotently reuse a persistent or BYO-bucket sandbox volume."""
        record = await client.volumes.create(
            name,
            kind=kind,
            run_id=run_id,
            quota_bytes=quota_bytes,
            lifecycle_class=lifecycle_class,
            authorized_writers=authorized_writers,
            bucket_name=bucket_name,
            bucket_endpoint_url=bucket_endpoint_url,
            bucket_key_prefix=bucket_key_prefix,
            bucket_credential_id=bucket_credential_id,
            oidc_auth_role_arn=oidc_auth_role_arn,
            expires_at=expires_at,
            operation_id=operation_id,
            idempotency_key=idempotency_key,
        )
        return cls.from_record(record)

    def mount(self, mount_path: str, *, read_only: bool = False) -> VolumeMount:
        """Return an immutable `VolumeMount` attaching this volume at `mount_path`."""
        return VolumeMount(
            volume_id=self.id,
            mount_path=_validate_mount_path(mount_path),
            read_only=read_only,
        )

    async def snapshot(
        self,
        client: AsyncSynthClient,
        *,
        name: str | None = None,
        expected_revision: int | None = None,
        require_digest: bool | None = None,
        share_scope: VolumeShareScope | str | None = None,
        files: Sequence[VolumeSnapshotFileInput] | None = None,
        operation_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> SandboxVolumeSnapshot:
        """Persist an immutable Artifact Platform snapshot of this volume."""
        return await client.volumes.snapshot(
            self.id,
            name=name,
            expected_revision=expected_revision,
            require_digest=require_digest,
            share_scope=share_scope,
            files=files,
            operation_id=operation_id,
            idempotency_key=idempotency_key,
        )


def _opt_strip(value: str | None) -> str:
    return value.strip() if value is not None else ""


@dataclass(frozen=True, slots=True)
class Image:
    """Immutable Modal-style fluent builder for private-by-default sandbox images (`img_...`)."""

    definition_kind: ImageDefinitionKind
    platform: ImagePlatform = ImagePlatform.LINUX_AMD64
    visibility: ImageVisibility = ImageVisibility.PRIVATE
    name: str | None = None
    base_image_ref: str = ""
    base_image_digest: str = ""
    registry_credential_id: str = ""
    source_publication_id: str = ""
    source_manifest_digest: str = ""
    dockerfile_path: str = ""
    build_args: tuple[tuple[str, str], ...] = ()
    layers: tuple[ImageLayer, ...] = ()
    require_immutable_pin: bool | None = None

    @classmethod
    def from_base(
        cls,
        ref: str,
        *,
        base_image_digest: str | None = None,
        platform: ImagePlatform | str = ImagePlatform.LINUX_AMD64,
        name: str | None = None,
        credential_id: str | None = None,
        require_immutable_pin: bool = False,
    ) -> Image:
        """Start a private layered image build from a base OCI image reference."""
        trimmed = ref.strip()
        if not trimmed:
            raise ValueError("base image ref must not be empty")
        effective_digest = _resolve_ref_and_digest(
            trimmed,
            base_image_digest,
            digest_label="base_image_digest",
            require_pin=require_immutable_pin,
            reject_untagged=False,
        )
        clean_name = _opt_strip(name) or None
        return cls(
            definition_kind=ImageDefinitionKind.LAYERS,
            platform=ImagePlatform(platform),
            visibility=ImageVisibility.PRIVATE,
            name=clean_name,
            base_image_ref=trimmed,
            base_image_digest=effective_digest,
            registry_credential_id=_opt_strip(credential_id),
            require_immutable_pin=require_immutable_pin,
        )

    @classmethod
    def from_registry(
        cls,
        ref: str,
        *,
        credential_id: str | None = None,
        expected_digest: str | None = None,
        require_immutable_pin: bool = True,
        platform: ImagePlatform | str = ImagePlatform.LINUX_AMD64,
        name: str | None = None,
    ) -> Image:
        """Reference an existing private or public OCI image by immutable digest."""
        trimmed = ref.strip()
        if not trimmed:
            raise ValueError("registry image ref must not be empty")
        effective_digest = _resolve_ref_and_digest(
            trimmed,
            expected_digest,
            digest_label="expected_digest",
            require_pin=require_immutable_pin,
            reject_untagged=True,
        )
        clean_name = _opt_strip(name) or None
        return cls(
            definition_kind=ImageDefinitionKind.REGISTRY_REF,
            platform=ImagePlatform(platform),
            visibility=ImageVisibility.PRIVATE,
            name=clean_name,
            base_image_ref=trimmed,
            base_image_digest=effective_digest,
            registry_credential_id=_opt_strip(credential_id),
            require_immutable_pin=require_immutable_pin,
        )

    @classmethod
    def from_dockerfile_artifact(
        cls,
        publication_id: str,
        manifest_digest: str,
        *,
        dockerfile_path: str = "Dockerfile",
        base_image_ref: str | None = None,
        base_image_digest: str | None = None,
        credential_id: str | None = None,
        build_args: Mapping[str, str] | None = None,
        platform: ImagePlatform | str = ImagePlatform.LINUX_AMD64,
        name: str | None = None,
        require_immutable_pin: bool = False,
    ) -> Image:
        """Build a private image from an Artifact Platform Dockerfile source publication."""
        clean_pub = publication_id.strip()
        if not clean_pub:
            raise ValueError("source publication_id must not be empty")
        clean_digest = manifest_digest.strip()
        if not _HEX64_RE.fullmatch(clean_digest):
            raise ValueError("source manifest_digest must be a 64-character hex digest")
        clean_df = dockerfile_path.strip() or "Dockerfile"
        if clean_df.startswith("/") or ".." in clean_df or len(clean_df) > 256:
            raise ValueError(f"invalid dockerfile_path: {dockerfile_path!r}")
        clean_base = _opt_strip(base_image_ref)
        resolved_digest = _opt_strip(base_image_digest)
        if clean_base:
            effective_digest = _resolve_ref_and_digest(
                clean_base,
                resolved_digest or None,
                digest_label="base_image_digest",
                require_pin=require_immutable_pin,
                reject_untagged=False,
            )
        else:
            if resolved_digest and not _SHA256_REF_RE.fullmatch(resolved_digest):
                raise ValueError("base_image_digest must match sha256:<64 hex>")
            effective_digest = resolved_digest
        args_tuple = tuple(sorted((str(k), str(v)) for k, v in (build_args or {}).items()))
        clean_name = _opt_strip(name) or None
        return cls(
            definition_kind=ImageDefinitionKind.DOCKERFILE_ARTIFACT,
            platform=ImagePlatform(platform),
            visibility=ImageVisibility.PRIVATE,
            name=clean_name,
            base_image_ref=clean_base,
            base_image_digest=effective_digest,
            registry_credential_id=_opt_strip(credential_id),
            source_publication_id=clean_pub,
            source_manifest_digest=clean_digest,
            dockerfile_path=clean_df,
            build_args=args_tuple,
            require_immutable_pin=True if require_immutable_pin else None,
        )

    def _append_layer(self, layer: ImageLayer) -> Image:
        if self.definition_kind != ImageDefinitionKind.LAYERS:
            raise ValueError("layers can only be appended to Image.from_base(...) specifications")
        return replace(self, layers=(*self.layers, layer))

    def apt_install(self, *packages: str) -> Image:
        """Return a new `Image` appending an `apt_install` layer."""
        cleaned = [pkg.strip() for pkg in packages if pkg.strip()]
        if not cleaned:
            raise ValueError("apt_install requires at least one package name")
        return self._append_layer(ImageLayer(kind=ImageLayerKind.APT_INSTALL, packages=cleaned))

    def pip_install(self, *packages: str) -> Image:
        """Return a new `Image` appending a `pip_install` layer."""
        cleaned = [pkg.strip() for pkg in packages if pkg.strip()]
        if not cleaned:
            raise ValueError("pip_install requires at least one package specifier")
        return self._append_layer(ImageLayer(kind=ImageLayerKind.PIP_INSTALL, packages=cleaned))

    def uv_install(self, *packages: str) -> Image:
        """Return a new `Image` appending a `uv_install` layer."""
        cleaned = [pkg.strip() for pkg in packages if pkg.strip()]
        if not cleaned:
            raise ValueError("uv_install requires at least one package specifier")
        return self._append_layer(ImageLayer(kind=ImageLayerKind.UV_INSTALL, packages=cleaned))

    def add_bundle(
        self,
        artifact_id_or_mount: str | BundleMount,
        revision_id: str | None = None,
        mount_path: str | None = None,
        *,
        publication_id: str = "",
        manifest_digest: str = "",
    ) -> Image:
        """Return a new `Image` baking an immutable Artifact Platform bundle into `mount_path`."""
        if isinstance(artifact_id_or_mount, BundleMount):
            mount = artifact_id_or_mount
        else:
            if revision_id is None or mount_path is None:
                raise ValueError(
                    "add_bundle(artifact_id, revision_id, mount_path) requires revision_id and mount_path"
                )
            mount = BundleMount.from_artifact(
                artifact_id_or_mount,
                revision_id,
                mount_path,
                publication_id=publication_id,
                manifest_digest=manifest_digest,
            )
        return self._append_layer(mount.to_layer())

    def run_commands(self, *commands: str) -> Image:
        """Return a new `Image` appending a `run_commands` build step."""
        cleaned = [cmd for cmd in commands if cmd.strip()]
        if not cleaned:
            raise ValueError("run_commands requires at least one non-empty command")
        return self._append_layer(ImageLayer(kind=ImageLayerKind.RUN_COMMANDS, commands=cleaned))

    def env(self, variables: Mapping[str, str]) -> Image:
        """Return a new `Image` setting non-secret environment variables."""
        if not variables:
            raise ValueError("env requires at least one variable")
        return self._append_layer(
            ImageLayer(kind=ImageLayerKind.ENV, vars=dict(sorted(variables.items())))
        )

    def with_name(self, name: str) -> Image:
        """Return a new `Image` assigned `name`."""
        cleaned = name.strip()
        if not cleaned:
            raise ValueError("image name must not be empty")
        return replace(self, name=cleaned)

    def with_platform(self, platform: ImagePlatform | str) -> Image:
        """Return a new `Image` targeting `platform` (`linux/amd64` or `linux/arm64`)."""
        return replace(self, platform=ImagePlatform(platform))

    def to_spec(self) -> dict[str, JsonValue]:
        """Return the canonical sorted JSON specification dict matching Core's `spec_digest`."""
        canonical_layers: list[JsonValue] = []
        for layer in self.layers:
            if layer.kind in {
                ImageLayerKind.APT_INSTALL,
                ImageLayerKind.PIP_INSTALL,
                ImageLayerKind.UV_INSTALL,
            }:
                canonical_layers.append(
                    {"kind": layer.kind.value, "packages": list(layer.packages or ())}
                )
            elif layer.kind == ImageLayerKind.ADD_BUNDLE:
                canonical_layers.append(
                    {
                        "artifact_id": layer.artifact_id or "",
                        "kind": layer.kind.value,
                        "manifest_digest": layer.manifest_digest or "",
                        "mount_path": layer.mount_path or "",
                        "publication_id": layer.publication_id or "",
                        "revision_id": layer.revision_id or "",
                    }
                )
            elif layer.kind == ImageLayerKind.RUN_COMMANDS:
                canonical_layers.append(
                    {"commands": list(layer.commands or ()), "kind": layer.kind.value}
                )
            else:
                assert layer.kind == ImageLayerKind.ENV
                vars_map: dict[str, JsonValue] = {}
                for k, v in sorted((layer.vars or {}).items()):
                    vars_map[k] = v
                canonical_layers.append({"kind": layer.kind.value, "vars": vars_map})
        args_map: dict[str, JsonValue] = {}
        for k, v in sorted(self.build_args):
            args_map[k] = v
        return {
            "base_image_digest": self.base_image_digest,
            "base_image_ref": self.base_image_ref,
            "build_args": args_map,
            "definition_kind": self.definition_kind.value,
            "dockerfile_path": self.dockerfile_path,
            "layers": canonical_layers,
            "platform": self.platform.value,
            "registry_credential_id": self.registry_credential_id,
            "schema_version": "synth.sandbox-image-spec.v1",
            "source_manifest_digest": self.source_manifest_digest,
            "source_publication_id": self.source_publication_id,
            "visibility": ImageVisibility.PRIVATE.value,
        }

    def canonical_json(self) -> str:
        """Encode `to_spec()` with deterministic key ordering and zero whitespace variance."""
        return json.dumps(self.to_spec(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    @property
    def spec_digest(self) -> str:
        """Return `sha256:<hex>` matching Core's `ComputeCanonicalSpecJSON` byte-for-byte."""
        return "sha256:" + hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def to_request_body(self) -> dict[str, JsonValue]:
        """Serialize this builder into a `POST /v1/images` JSON request body."""
        body: dict[str, JsonValue] = {
            "definition_kind": self.definition_kind.value,
            "platform": self.platform.value,
            "visibility": self.visibility.value,
            "spec_digest": self.spec_digest,
        }
        if self.name is not None:
            body["name"] = self.name
        if self.definition_kind == ImageDefinitionKind.REGISTRY_REF:
            body["image_ref"] = self.base_image_ref
            if self.base_image_digest:
                body["expected_digest"] = self.base_image_digest
        else:
            if self.base_image_ref:
                body["base_image_ref"] = self.base_image_ref
            if self.base_image_digest:
                body["base_image_digest"] = self.base_image_digest
        if self.require_immutable_pin is not None:
            body["require_immutable_pin"] = self.require_immutable_pin
        if self.registry_credential_id:
            body["registry_credential_id"] = self.registry_credential_id
        if self.source_publication_id:
            body["source_publication_id"] = self.source_publication_id
        if self.source_manifest_digest:
            body["source_manifest_digest"] = self.source_manifest_digest
        if self.dockerfile_path:
            body["dockerfile_path"] = self.dockerfile_path
        if self.build_args:
            args_payload: dict[str, JsonValue] = {}
            for k, v in self.build_args:
                args_payload[k] = v
            body["build_args"] = args_payload
        if self.layers:
            body["layers"] = [
                layer.model_dump(mode="json", exclude_none=True) for layer in self.layers
            ]
        return body

    async def build(
        self,
        client: AsyncSynthClient,
        *,
        idempotency_key: str | None = None,
    ) -> SandboxEnvironmentImage:
        """Submit this image spec to `POST /v1/images`, hitting org cache when ready."""
        return await client.images.create_from_builder(self, idempotency_key=idempotency_key)

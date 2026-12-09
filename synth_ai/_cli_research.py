"""CLI configuration and execution for artifacts, experiments, and research logs."""

from __future__ import annotations

import asyncio
import base64
from mimetypes import guess_type
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, RootModel

from .research import (
    ArtifactBundleFile,
    ArtifactKind,
    ArtifactOrigin,
    ArtifactShareScope,
    AuthorKind,
    LogCategory,
    LogOrder,
)

if TYPE_CHECKING:
    import argparse
    from collections.abc import Mapping

    from .aclient import AsyncSynthClient

__all__ = ["configure_research", "execute_research"]


def read_utf8_file(path: str) -> str:
    """Read a UTF-8 input file with clear, bounded error reporting."""
    try:
        return Path(path).read_bytes().decode("utf-8", errors="strict")
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError(f"--file unreadable: {path}: {type(error).__name__}") from error


def write_output_bytes(path: str, content: bytes) -> str:
    """Write output bytes to a local file path and return its string path."""
    destination = Path(path)
    destination.write_bytes(content)
    return str(destination)


def read_bundle_files(paths: list[str] | None) -> list[ArtifactBundleFile] | None:
    if paths is None:
        return None
    if len(paths) > 62:
        raise ValueError("at most 62 --attach files are supported")
    remaining = 2 * 1024 * 1024
    files: list[ArtifactBundleFile] = []
    for name in paths:
        path = Path(name)
        with path.open("rb") as stream:
            content = stream.read(remaining + 1)
        if len(content) > remaining:
            raise ValueError("--attach files exceed 2 MiB")
        remaining -= len(content)
        files.append(
            ArtifactBundleFile(
                path=path.name,
                media_type=guess_type(path.name)[0] or "application/octet-stream",
                content_b64=base64.b64encode(content).decode("ascii"),
            )
        )
    return files


def add_page_arguments(parser: argparse.ArgumentParser) -> None:
    """Register `--limit` (1-100; server default 20) and `--cursor` on a list subcommand."""
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cursor")


def configure_research(
    parsers: Mapping[str, argparse.ArgumentParser], common: argparse.ArgumentParser
) -> None:
    """Register CLI subcommands for artifacts, experiments, and research-log."""
    art = parsers["artifacts"].add_subparsers(dest="resource_action", required=True)
    art_list = art.add_parser("list", parents=[common])
    art_list.add_argument("--notebook-id", required=True)
    art_list.add_argument("--run-id")
    art_list.add_argument("--kind", choices=[k.value for k in ArtifactKind])
    art_list.add_argument("--origin", choices=[o.value for o in ArtifactOrigin])
    art_list.add_argument("--q", metavar="TEXT")
    art_list.add_argument("--include-archived", action="store_true")
    add_page_arguments(art_list)
    art.add_parser("get", parents=[common]).add_argument("artifact_id")
    art.add_parser("lifecycle", parents=[common]).add_argument("artifact_id")
    art_lifecycle = art.add_parser("set-lifecycle", parents=[common])
    art_lifecycle.add_argument("artifact_id")
    art_lifecycle.add_argument("--revision-id", required=True)
    art_lifecycle.add_argument("--expected-generation", type=int, required=True)
    art_lifecycle_mode = art_lifecycle.add_mutually_exclusive_group(required=True)
    art_lifecycle_mode.add_argument("--archive", dest="archived", action="store_true")
    art_lifecycle_mode.add_argument("--restore", dest="archived", action="store_false")
    art_lifecycle.add_argument("--idempotency-key")
    art_diff = art.add_parser("diff", parents=[common])
    art_diff.add_argument("artifact_id")
    art_diff.add_argument("--from-revision", type=int)
    art_diff.add_argument("--to-revision", type=int)
    art_content = art.add_parser("content", parents=[common])
    art_content.add_argument("artifact_id")
    art_content.add_argument("--revision")
    art_content.add_argument("--sha256")
    art_content.add_argument("--asset", metavar="LOGICAL_PATH")
    art_content.add_argument("--out")
    art_create = art.add_parser("create", parents=[common])
    art_create.add_argument("--notebook-id", required=True)
    art_create.add_argument("--run-id")
    art_create.add_argument("--title", required=True)
    art_create.add_argument("--kind", choices=[k.value for k in ArtifactKind], required=True)
    art_create.add_argument("--origin", choices=[o.value for o in ArtifactOrigin], default="human")
    art_create.add_argument("--summary", required=True)
    art_create.add_argument("--file", required=True, metavar="PATH")
    art_create.add_argument("--attach", action="append", metavar="PATH")
    art_create.add_argument("--idempotency-key")
    art_update = art.add_parser("update", parents=[common])
    art_update.add_argument("artifact_id")
    art_update.add_argument("--summary", required=True)
    art_update.add_argument("--file", required=True, metavar="PATH")
    art_update.add_argument("--attach", action="append", metavar="PATH")
    art_update.add_argument("--idempotency-key")
    art_share = art.add_parser("share", parents=[common])
    art_share.add_argument("artifact_id")
    art_share.add_argument("--scope", choices=[s.value for s in ArtifactShareScope], default="org")
    art_share.add_argument("--idempotency-key")
    art_revoke = art.add_parser("revoke-share", parents=[common])
    art_revoke.add_argument("artifact_id")
    art_revoke.add_argument("--share-id")
    art_resolve = art.add_parser("resolve-share", parents=[common])
    art_resolve.add_argument("share_id")
    art_resolve.add_argument("--asset", metavar="LOGICAL_PATH")

    exp = parsers["experiments"].add_subparsers(dest="resource_action", required=True)
    exp_list = exp.add_parser("list", parents=[common])
    exp_list.add_argument("--notebook-id", required=True)
    exp_list.add_argument("--run-id")
    exp_list.add_argument("--q", metavar="TEXT")
    add_page_arguments(exp_list)
    exp.add_parser("get", parents=[common]).add_argument("experiment_id")
    exp_create = exp.add_parser("create", parents=[common])
    exp_create.add_argument("--notebook-id", required=True)
    exp_create.add_argument("--run-id", required=True)
    exp_create.add_argument("--title", required=True)
    exp_create.add_argument("--specification", required=True)
    exp_create.add_argument("--hypothesis")
    exp_create.add_argument("--arm", action="append", required=True)
    exp_create.add_argument("--idempotency-key")
    exp_revise = exp.add_parser("revise", parents=[common])
    exp_revise.add_argument("experiment_id")
    exp_revise.add_argument("--title")
    exp_revise.add_argument("--specification")
    exp_revise.add_argument("--hypothesis")
    exp_revise.add_argument("--arm", action="append")
    exp_revise.add_argument("--stopping-criteria")
    exp_revise.add_argument("--idempotency-key")

    log = parsers["research-log"].add_subparsers(dest="resource_action", required=True)
    log_init = log.add_parser("init", parents=[common])
    log_init.add_argument("--notebook-id", required=True)
    log_init.add_argument("--title", required=True)
    log_init.add_argument("--summary")
    log_init.add_argument("--idempotency-key")
    log_append = log.add_parser("append", parents=[common])
    log_append.add_argument("--notebook-id", required=True)
    log_append.add_argument("--run-id")
    log_append.add_argument("--category", choices=[c.value for c in LogCategory], required=True)
    log_append.add_argument("--text", required=True)
    log_append.add_argument(
        "--author-kind", choices=[a.value for a in AuthorKind], default="local_agent"
    )
    log_append.add_argument("--author-label")
    log_append.add_argument("--idempotency-key")
    log_correct = log.add_parser("correct", parents=[common])
    log_correct.add_argument("entry_id")
    log_correct.add_argument("--notebook-id", required=True)
    log_correct.add_argument("--run-id")
    log_correct.add_argument("--text", required=True)
    log_correct.add_argument("--idempotency-key")
    log_search = log.add_parser("search", parents=[common])
    log_search.add_argument("--notebook-id", required=True)
    log_search.add_argument("--query")
    log_search.add_argument("--q", metavar="TEXT")
    log_search.add_argument("--category", choices=[c.value for c in LogCategory])
    log_search.add_argument("--run-id")
    log_search.add_argument("--author-kind", choices=[a.value for a in AuthorKind])
    log_search.add_argument("--order", choices=[o.value for o in LogOrder])
    add_page_arguments(log_search)
    log_export = log.add_parser("export", parents=[common])
    log_export.add_argument("--notebook-id", required=True)
    log_export.add_argument("--run-id")
    log_export.add_argument("--format", choices=("markdown", "json"), default="markdown")


async def _execute_artifacts(client: AsyncSynthClient, args: argparse.Namespace) -> BaseModel:
    match args.resource_action:
        case "list":
            return await client.artifacts.list_artifacts(
                args.notebook_id,
                run_id=args.run_id,
                kind=args.kind,
                origin=args.origin,
                q=args.q,
                include_archived=args.include_archived,
                limit=args.limit,
                cursor=args.cursor,
            )
        case "get":
            return await client.artifacts.get_artifact(args.artifact_id)
        case "lifecycle":
            return await client.artifacts.get_artifact_lifecycle(args.artifact_id)
        case "set-lifecycle":
            return await client.artifacts.set_artifact_lifecycle(
                args.artifact_id,
                revision_id=args.revision_id,
                expected_generation=args.expected_generation,
                archived=args.archived,
                idempotency_key=args.idempotency_key,
            )
        case "diff":
            return await client.artifacts.diff_artifact(
                args.artifact_id,
                from_revision=args.from_revision,
                to_revision=args.to_revision,
            )
        case "content":
            if args.out is not None:
                raw = await client.artifacts.get_artifact_bytes(
                    args.artifact_id,
                    revision_id=args.revision,
                    digest_sha256=args.sha256,
                    asset_path=args.asset,
                )
                written = await asyncio.to_thread(write_output_bytes, args.out, raw)
                return RootModel[str](written)
            body = await client.artifacts.get_artifact_content(
                args.artifact_id,
                revision_id=args.revision,
                digest_sha256=args.sha256,
                asset_path=args.asset,
            )
            return RootModel[str](body)
        case "create":
            content = await asyncio.to_thread(read_utf8_file, args.file)
            return await client.artifacts.create_artifact(
                args.notebook_id,
                args.title,
                args.kind,
                content,
                args.summary,
                origin=args.origin,
                run_id=args.run_id,
                files=await asyncio.to_thread(read_bundle_files, args.attach),
                idempotency_key=args.idempotency_key,
            )
        case "update":
            content = await asyncio.to_thread(read_utf8_file, args.file)
            return await client.artifacts.update_artifact(
                args.artifact_id,
                content,
                args.summary,
                files=await asyncio.to_thread(read_bundle_files, args.attach),
                idempotency_key=args.idempotency_key,
            )
        case "share":
            return await client.artifacts.share_artifact(
                args.artifact_id, scope=args.scope, idempotency_key=args.idempotency_key
            )
        case "revoke-share":
            return await client.artifacts.revoke_artifact_share(
                args.artifact_id, share_id=args.share_id
            )
        case "resolve-share":
            return await client.artifacts.resolve_artifact_share(
                args.share_id, asset_path=args.asset
            )
        case _:
            raise ValueError("unknown artifacts action")


async def _execute_experiments(client: AsyncSynthClient, args: argparse.Namespace) -> BaseModel:
    match args.resource_action:
        case "list":
            return await client.experiments.list_experiments(
                args.notebook_id,
                run_id=args.run_id,
                q=args.q,
                limit=args.limit,
                cursor=args.cursor,
            )
        case "get":
            return await client.experiments.get_experiment(args.experiment_id)
        case "create":
            return await client.experiments.create_experiment(
                args.notebook_id,
                args.run_id,
                args.title,
                args.specification,
                args.arm,
                hypothesis=args.hypothesis,
                idempotency_key=args.idempotency_key,
            )
        case "revise":
            return await client.experiments.revise_experiment(
                args.experiment_id,
                title=args.title,
                specification=args.specification,
                hypothesis=args.hypothesis,
                arms=args.arm,
                stopping_criteria=args.stopping_criteria,
                idempotency_key=args.idempotency_key,
            )
        case _:
            raise ValueError("unknown experiments action")


async def _execute_research_log(client: AsyncSynthClient, args: argparse.Namespace) -> BaseModel:
    match args.resource_action:
        case "init":
            return await client.research_logs.create_log(
                args.notebook_id,
                title=args.title,
                summary=args.summary,
                idempotency_key=args.idempotency_key,
            )
        case "append":
            return await client.research_logs.append_entry(
                args.notebook_id,
                args.category,
                args.text,
                run_id=args.run_id,
                author_kind=args.author_kind,
                author_label=args.author_label,
                idempotency_key=args.idempotency_key,
            )
        case "correct":
            return await client.research_logs.correct_entry(
                args.notebook_id,
                args.entry_id,
                args.text,
                run_id=args.run_id,
                idempotency_key=args.idempotency_key,
            )
        case "search":
            return await client.research_logs.search_entries(
                args.notebook_id,
                query=args.query,
                category=args.category,
                run_id=args.run_id,
                author_kind=args.author_kind,
                q=args.q,
                limit=args.limit,
                cursor=args.cursor,
                order=args.order,
            )
        case "export":
            return await client.research_logs.export_log(
                args.notebook_id, run_id=args.run_id, fmt=args.format
            )
        case _:
            raise ValueError("unknown research-log action")


async def execute_research(client: AsyncSynthClient, args: argparse.Namespace) -> BaseModel:
    """Execute one artifacts, experiments, or research-log CLI subcommand."""
    match args.command:
        case "artifacts":
            return await _execute_artifacts(client, args)
        case "experiments":
            return await _execute_experiments(client, args)
        case "research-log":
            return await _execute_research_log(client, args)
        case _:
            raise ValueError("unknown research command")

"""CLI configuration and execution for `synth index` (SYN-6214).

Keyed commands print `{"value": ..., "idempotency_key": ...}`; rerun with
`--idempotency-key KEY` to replay a reply that was lost in transit.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

from .index import INDEX_POLL_SECONDS_DEFAULT, INDEX_WAIT_SECONDS_DEFAULT

if TYPE_CHECKING:
    import argparse
    from collections.abc import Mapping

    from pydantic import BaseModel

    from .aclient import AsyncSynthClient

__all__ = ["INDEX_COMMANDS", "IndexAction", "configure_index", "execute_index"]

INDEX_COMMANDS = frozenset({"index"})


class IndexAction(StrEnum):
    """`synth index` subcommands."""

    CAPABILITIES = "capabilities"
    SEARCH = "search"
    START = "start"
    GET = "get"
    GET_BY_RECEIPT = "get-by-receipt"
    GET_BY_REQUEST = "get-by-request"
    RESULT = "result"
    WAIT = "wait"
    CANCEL = "cancel"
    CONTENTS = "contents"


def configure_index(
    parsers: Mapping[str, argparse.ArgumentParser], common: argparse.ArgumentParser
) -> None:
    """Register `synth index` subcommands."""
    actions = parsers["index"].add_subparsers(dest="index_action", required=True)
    actions.add_parser(IndexAction.CAPABILITIES, parents=[common], help="tariff, limits and policy")
    for name, helptext in (
        (IndexAction.SEARCH, "ranked-only Fast search"),
        (IndexAction.START, "admit a Deep search"),
    ):
        child = actions.add_parser(name, parents=[common], help=helptext)
        child.add_argument("query")
        child.add_argument("--collection", action="append", dest="collections")
        child.add_argument("--result-count", type=int)
        child.add_argument("--idempotency-key")
        if name is IndexAction.START:
            child.add_argument("--maximum-charge", metavar="USD", help="decimal, e.g. 0.50")
            child.add_argument("--deadline-seconds", type=int)
    for name in (IndexAction.GET, IndexAction.RESULT):
        actions.add_parser(name, parents=[common]).add_argument("search_id")
    actions.add_parser(
        IndexAction.GET_BY_RECEIPT, parents=[common], help="open a search by a receipt id"
    ).add_argument("receipt_id")
    actions.add_parser(
        IndexAction.GET_BY_REQUEST,
        parents=[common],
        help="open a search by the X-Request-ID that admitted it",
    ).add_argument("request_id")
    wait = actions.add_parser(
        IndexAction.WAIT, parents=[common], help="poll until the result is ready"
    )
    wait.add_argument("search_id")
    wait.add_argument("--timeout-seconds", type=float, default=INDEX_WAIT_SECONDS_DEFAULT)
    wait.add_argument("--poll-seconds", type=float, default=INDEX_POLL_SECONDS_DEFAULT)
    cancel = actions.add_parser(IndexAction.CANCEL, parents=[common])
    cancel.add_argument("search_id")
    cancel.add_argument("--idempotency-key")
    contents = actions.add_parser(
        IndexAction.CONTENTS, parents=[common], help="exact source window"
    )
    contents.add_argument("contribution_id")
    contents.add_argument("revision_id")
    contents.add_argument("--asset-id")
    contents.add_argument("--start-byte", type=int)
    contents.add_argument("--max-bytes", type=int)
    contents.add_argument("--idempotency-key")


async def execute_index(client: AsyncSynthClient, args: argparse.Namespace) -> BaseModel:
    """Execute one `synth index` subcommand against the public SDK."""
    index = client.index
    match IndexAction(args.index_action):
        case IndexAction.CAPABILITIES:
            return await index.capabilities()
        case IndexAction.SEARCH:
            return await index.search(
                args.query,
                collections=args.collections,
                result_count=args.result_count,
                idempotency_key=args.idempotency_key,
            )
        case IndexAction.START:
            return await index.start(
                args.query,
                collections=args.collections,
                result_count=args.result_count,
                maximum_charge=args.maximum_charge,
                deadline_seconds=args.deadline_seconds,
                idempotency_key=args.idempotency_key,
            )
        case IndexAction.GET:
            return await index.get(args.search_id)
        case IndexAction.GET_BY_RECEIPT:
            return await index.get_by_receipt(args.receipt_id)
        case IndexAction.GET_BY_REQUEST:
            return await index.get_by_request(args.request_id)
        case IndexAction.RESULT:
            return await index.result(args.search_id)
        case IndexAction.WAIT:
            return await index.wait(
                args.search_id,
                timeout_seconds=args.timeout_seconds,
                poll_seconds=args.poll_seconds,
            )
        case IndexAction.CANCEL:
            return await index.cancel(args.search_id, idempotency_key=args.idempotency_key)
        case IndexAction.CONTENTS:
            return await index.contents(
                args.contribution_id,
                args.revision_id,
                asset_id=args.asset_id,
                start_byte=args.start_byte,
                max_bytes=args.max_bytes,
                idempotency_key=args.idempotency_key,
            )

"""Typed client for Synth Index search (`synth-index-search-v1`, SYN-6214).

Fast search (`search`) is synchronous and ranked-only: hits carry exact
`ctr_`/`rev_` references and bounded byte-offset highlights, never a synthesized
answer. Each `IndexHighlight` names its `extent` (`IndexHighlightExtent`):
`whole_chunk` (the entire indexed chunk), `window` (a bounded window inside a
longer chunk; read the rest with `contents`) or `unrecorded` (stored before
extents were reported). A completed Deep result carries `review_state`
(`IndexSearchStatusReviewState`): `result` raises the typed
`IndexResultReviewPendingError` while the Monitor delivery review runs, then
answers, or raises `IndexResultWithheldError` / `IndexResultReviewUnavailableError`.
An unknown `extent` or `review_state` is a `ResponseContractError`, never dropped.
Deep search is asynchronous: `start` admits it, `get` observes it (or
`get_by_receipt` / `get_by_request` by a receipt id or admitting X-Request-ID), `result`
reads the immutable terminal result, `wait` polls the result honoring the
server's Retry-After, and `cancel` requests cancellation. `contents` reads an
exact window of a cited source.

Every POST carries an Idempotency-Key. When the caller omits one, the SDK mints
a UUID and returns it on `IndexKeyed.idempotency_key`; resend the same call with
that key to replay a reply that was lost in transit. Money stays a decimal
string. A Deep `insufficient_evidence` result has `answer` None, never coerced.
"""

from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal
from typing import TYPE_CHECKING, Generic, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from ._generated.models import (
    IndexAnswer,
    IndexCapabilities,
    IndexContents,
    IndexContentsRequest,
    IndexDeepAnswered,
    IndexDeepInsufficientEvidence,
    IndexDeepLimits,
    IndexDeepSearchRequest,
    IndexExcerpt,
    IndexFastMatched,
    IndexFastNoMatch,
    IndexFastSearchResult,
    IndexHighlight,
    IndexHighlightExtent,
    IndexHit,
    IndexReceipt,
    IndexReference,
    IndexSearchRequest,
    IndexSearchResult,
    IndexSearchResultReviewState,
    IndexSearchStatus,
    IndexSearchStatusReviewState,
    Money,
    Scope,
)
from ._validation import require_non_empty
from .errors import SwarmsAPIError
from .index_errors import IndexResultNotReadyError, IndexWaitTimeoutError, index_error

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from ._transport import Transport

__all__ = [
    "INDEX_POLL_SECONDS_DEFAULT",
    "INDEX_POLL_SECONDS_MAX",
    "INDEX_SCOPES",
    "INDEX_WAIT_SECONDS_DEFAULT",
    "AsyncIndex",
    "IndexAnswer",
    "IndexCapabilities",
    "IndexContents",
    "IndexDeepAnswered",
    "IndexDeepInsufficientEvidence",
    "IndexExcerpt",
    "IndexFastMatched",
    "IndexFastNoMatch",
    "IndexFastSearchResult",
    "IndexHighlight",
    "IndexHighlightExtent",
    "IndexHit",
    "IndexKeyed",
    "IndexReceipt",
    "IndexReference",
    "IndexSearchResult",
    "IndexSearchResultReviewState",
    "IndexSearchStatus",
    "IndexSearchStatusReviewState",
]

INDEX_SCOPES: tuple[Scope, ...] = (Scope.INDEX_READ, Scope.INDEX_SEARCH)
"""Scopes a key needs for every Index call. `index:read` gates capabilities, status
and result; `index:search` gates Fast, Deep, cancel and contents. Neither implies
the other, and default-minted keys carry neither: pass these to
`account.api_keys.mint(scopes=[..., *INDEX_SCOPES])`."""

INDEX_WAIT_SECONDS_DEFAULT = 600.0
"""Default `wait` bound: the contract's maximum Deep deadline (600 s)."""
INDEX_POLL_SECONDS_DEFAULT = 2.0
"""Poll interval when a not-ready refusal carries no Retry-After."""
INDEX_POLL_SECONDS_MAX = 30.0
"""Upper clamp on any single poll sleep, whatever Retry-After says."""

T = TypeVar("T", bound=BaseModel)


class IndexKeyed(BaseModel, Generic[T]):
    """A keyed Index reply: the typed value plus the Idempotency-Key that produced it."""

    model_config = ConfigDict(frozen=True, strict=True)

    value: T
    idempotency_key: str


def _key(idempotency_key: str | None) -> str:
    return str(uuid4()) if idempotency_key is None else idempotency_key


def _money(amount: str | Decimal) -> Money:
    if isinstance(amount, bool) or not isinstance(amount, (str, Decimal)):
        raise TypeError("maximum_charge must be a decimal string or Decimal, never a float")
    return Money(
        amount=format(amount, "f") if isinstance(amount, Decimal) else amount, currency="USD"
    )


@contextmanager
def _typed_refusals() -> Generator[None]:
    try:
        yield
    except SwarmsAPIError as error:
        typed = index_error(error)
        if typed is error:
            raise
        raise typed from error


class AsyncIndex:
    """Fast search, Deep search lifecycle and exact source reads."""

    def __init__(self, transport: Transport) -> None:
        self._transport = transport

    async def capabilities(self) -> IndexCapabilities:
        """Read the Index contract version, tariff, request limits and rate limits."""
        with _typed_refusals():
            return await self._transport.request("getIndexCapabilities", IndexCapabilities)

    async def search(
        self,
        query: str,
        *,
        collections: Sequence[str] | None = None,
        result_count: int | None = None,
        idempotency_key: str | None = None,
    ) -> IndexKeyed[IndexFastSearchResult]:
        """Run a ranked-only Fast search; `no_match` answers with empty `hits`."""
        body = IndexSearchRequest.model_validate(
            {
                "query": query,
                **({} if collections is None else {"collections": list(collections)}),
                **({} if result_count is None else {"result_count": result_count}),
            }
        )
        key = _key(idempotency_key)
        with _typed_refusals():
            value = await self._transport.request(
                "searchIndex", IndexFastSearchResult, body=body, idempotency_key=key
            )
        return IndexKeyed[IndexFastSearchResult](value=value, idempotency_key=key)

    async def start(
        self,
        query: str,
        *,
        collections: Sequence[str] | None = None,
        result_count: int | None = None,
        maximum_charge: str | Decimal | None = None,
        deadline_seconds: int | None = None,
        idempotency_key: str | None = None,
    ) -> IndexKeyed[IndexSearchStatus]:
        """Admit a Deep search; the server holds `maximum_charge` (default 0.50 USD)."""
        limits: dict[str, Money | int] = {}
        if maximum_charge is not None:
            limits["maximum_charge"] = _money(maximum_charge)
        if deadline_seconds is not None:
            limits["deadline_seconds"] = deadline_seconds
        body = IndexDeepSearchRequest.model_validate(
            {
                "query": query,
                **({} if collections is None else {"collections": list(collections)}),
                **({} if result_count is None else {"result_count": result_count}),
                **({"limits": IndexDeepLimits.model_validate(limits)} if limits else {}),
            }
        )
        key = _key(idempotency_key)
        with _typed_refusals():
            value = await self._transport.request(
                "createIndexSearch", IndexSearchStatus, body=body, idempotency_key=key
            )
        return IndexKeyed[IndexSearchStatus](value=value, idempotency_key=key)

    async def get(self, search_id: str) -> IndexSearchStatus:
        """Read one search observation: lifecycle, outcome, result state and receipt."""
        with _typed_refusals():
            return await self._transport.request(
                "getIndexSearch",
                IndexSearchStatus,
                path={"search_id": require_non_empty("search_id", search_id)},
            )

    async def get_by_receipt(self, receipt_id: str) -> IndexSearchStatus:
        """Open one of the caller org's searches by a receipt id (`irc_...`) on any of
        its operations; the same observation as `get`.

        Another org's receipt, a source-read receipt and an unknown or malformed id all
        raise `IndexSearchNotFoundError`.
        """
        with _typed_refusals():
            return await self._transport.request(
                "getIndexSearchByReceipt",
                IndexSearchStatus,
                path={"receipt_id": require_non_empty("receipt_id", receipt_id)},
            )

    async def get_by_request(self, request_id: str) -> IndexSearchStatus:
        """Open one of the caller org's searches by the X-Request-ID of the request that
        admitted it; the same observation as `get`.

        An unknown, foreign or malformed id raises `IndexSearchNotFoundError`; an id that
        admitted more than one search raises `IndexRequestIdAmbiguousError` (open it by
        search or receipt id instead).
        """
        with _typed_refusals():
            return await self._transport.request(
                "getIndexSearchByRequest",
                IndexSearchStatus,
                path={"request_id": require_non_empty("request_id", request_id)},
            )

    async def result(self, search_id: str) -> IndexSearchResult:
        """Read the terminal result; raises `IndexResultNotReadyError` until it exists.

        A completed Deep search whose Monitor delivery review is still running raises
        `IndexResultReviewPendingError` (a not-ready refusal); a withheld result raises
        `IndexResultWithheldError` and an exhausted review `IndexResultReviewUnavailableError`.
        """
        with _typed_refusals():
            return await self._transport.request(
                "getIndexSearchResult",
                IndexSearchResult,
                path={"search_id": require_non_empty("search_id", search_id)},
            )

    async def wait(
        self,
        search_id: str,
        *,
        timeout_seconds: float = INDEX_WAIT_SECONDS_DEFAULT,
        poll_seconds: float = INDEX_POLL_SECONDS_DEFAULT,
    ) -> IndexSearchResult:
        """Poll the result until it is ready, sleeping each refusal's Retry-After.

        Each sleep is clamped to `INDEX_POLL_SECONDS_MAX` and to the time left.
        Raises `IndexWaitTimeoutError` after `timeout_seconds`, and the typed
        410 `IndexResultUnavailableError` for failed, cancelled or expired searches.
        """
        if not 0 < timeout_seconds <= 3600 or not 0 < poll_seconds <= INDEX_POLL_SECONDS_MAX:
            raise ValueError("timeout_seconds must be in (0, 3600] and poll_seconds in (0, 30]")
        clock, sleep = self._transport.clock, self._transport.sleep
        deadline = clock() + timeout_seconds
        while True:
            try:
                return await self.result(search_id)
            except IndexResultNotReadyError as not_ready:
                remaining = deadline - clock()
                if remaining <= 0:
                    raise IndexWaitTimeoutError(search_id, timeout_seconds) from not_ready
                hinted = not_ready.retry_after_seconds
                delay = poll_seconds if hinted is None else float(hinted)
                await sleep(min(max(delay, 0.0), INDEX_POLL_SECONDS_MAX, remaining))

    async def cancel(
        self, search_id: str, *, idempotency_key: str | None = None
    ) -> IndexKeyed[IndexSearchStatus]:
        """Request cancellation; returns the authoritative observation."""
        key = _key(idempotency_key)
        with _typed_refusals():
            value = await self._transport.request(
                "cancelIndexSearch",
                IndexSearchStatus,
                path={"search_id": require_non_empty("search_id", search_id)},
                idempotency_key=key,
            )
        return IndexKeyed[IndexSearchStatus](value=value, idempotency_key=key)

    async def contents(
        self,
        contribution_id: str,
        revision_id: str,
        *,
        asset_id: str | None = None,
        start_byte: int | None = None,
        max_bytes: int | None = None,
        idempotency_key: str | None = None,
    ) -> IndexKeyed[IndexContents]:
        """Read an exact byte window of a cited source revision."""
        body = IndexContentsRequest.model_validate(
            {
                "contribution_id": contribution_id,
                "revision_id": revision_id,
                **({} if asset_id is None else {"asset_id": asset_id}),
                **({} if start_byte is None else {"start_byte": start_byte}),
                **({} if max_bytes is None else {"max_bytes": max_bytes}),
            }
        )
        key = _key(idempotency_key)
        with _typed_refusals():
            value = await self._transport.request(
                "readIndexContents", IndexContents, body=body, idempotency_key=key
            )
        return IndexKeyed[IndexContents](value=value, idempotency_key=key)

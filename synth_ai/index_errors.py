"""Typed Index refusals (`synth-index-search-v1`, SYN-6214).

Each Index problem code has one exception class. Every class keeps the server
Problem, request id and idempotency key of the refused call; generic callers can
still catch the shared status classes (`RateLimitedError`, `ConflictError`, ...).
"""

from __future__ import annotations

from .errors import (
    ConflictError,
    ForbiddenError,
    NotFoundError,
    PaymentRequiredError,
    RateLimitedError,
    SwarmsAPIError,
    SynthError,
    UpstreamUnavailableError,
)

__all__ = [
    "IndexAPIError",
    "IndexApiRetiredError",
    "IndexBudgetError",
    "IndexDeepCapacityExhaustedError",
    "IndexDeepCapacityRefusedError",
    "IndexDeepPausedError",
    "IndexIdempotencyConflictError",
    "IndexNotAvailableError",
    "IndexQuotaExceededError",
    "IndexResultNotReadyError",
    "IndexResultUnavailableError",
    "IndexScopeMissingError",
    "IndexSearchNotFoundError",
    "IndexSourceNotFoundError",
    "IndexSourceSupersededError",
    "IndexUnavailableError",
    "IndexWaitTimeoutError",
    "index_error",
]


class IndexAPIError(SwarmsAPIError):
    """Base class of every typed Index refusal."""


class IndexQuotaExceededError(IndexAPIError, RateLimitedError):
    """429: an Index rate window is exhausted; retry after `retry_after_seconds`."""

    @property
    def operation_class(self) -> str | None:
        """The exhausted bucket: `fast`, `deep` or `source`."""
        value = self.problem.operation_class
        return None if value is None else str(value)

    @property
    def rate_window(self) -> str | None:
        """The fixed UTC window that binds: `minute`, `hour` or `day`."""
        value = self.problem.rate_window
        return None if value is None else str(value)


class IndexIdempotencyConflictError(IndexAPIError, ConflictError):
    """409: the Idempotency-Key was already used with a different intent."""


class IndexResultNotReadyError(IndexAPIError, ConflictError):
    """409: the search is not terminal; poll again after `retry_after_seconds`."""


class IndexResultUnavailableError(IndexAPIError):
    """410: the search has no deliverable result (failed, cancelled, expired, unavailable)."""


class IndexSearchNotFoundError(IndexAPIError, NotFoundError):
    """404: no such search for this caller (foreign ids answer the same)."""


class IndexNotAvailableError(IndexAPIError, NotFoundError):
    """404: Index is not exposed on this deployment yet."""


class IndexSourceNotFoundError(IndexAPIError, NotFoundError):
    """404: no readable revision in the caller's scope (absent, withdrawn and foreign look alike)."""


class IndexSourceSupersededError(IndexAPIError):
    """410: the revision was superseded; its exact contents are no longer readable (not charged)."""


class IndexScopeMissingError(IndexAPIError, ForbiddenError):
    """403: the credential lacks the route's Index scope.

    `index:read` gates capabilities, status and result; `index:search` gates Fast,
    Deep, cancel and contents. Neither implies the other: mint the key with both
    (`synth_ai.index.INDEX_SCOPES`) or re-consent.
    """


class IndexUnavailableError(IndexAPIError, UpstreamUnavailableError):
    """503: Index retrieval failed; a failed Fast search keeps a readable `search_id`."""

    @property
    def search_id(self) -> str | None:
        return self.problem.search_id


class IndexDeepCapacityRefusedError(IndexAPIError, UpstreamUnavailableError):
    """503: no new Deep search was admitted; nothing was held or charged.

    Retry after `retry_after_seconds`. Subclasses name the cause.
    """

    @property
    def operation_class(self) -> str | None:
        """The refused bucket (`deep`)."""
        value = self.problem.operation_class
        return None if value is None else str(value)

    @property
    def dimension(self) -> str | None:
        """The exhausted platform dimension (for example `in_flight`)."""
        value = (self.problem.model_extra or {}).get("dimension")
        return None if value is None else str(value)


class IndexDeepPausedError(IndexDeepCapacityRefusedError):
    """503: new Deep searches are paused on this deployment."""


class IndexDeepCapacityExhaustedError(IndexDeepCapacityRefusedError):
    """503: platform Deep capacity is exhausted."""


class IndexBudgetError(IndexAPIError, PaymentRequiredError):
    """402: the organization cannot fund the Index operation."""


class IndexApiRetiredError(IndexAPIError):
    """410: a retired Index route; use `successor` (`/v1/index`). No alias is served."""

    @property
    def successor(self) -> str | None:
        return self.problem.successor


class IndexWaitTimeoutError(SynthError, TimeoutError):
    """`index.wait` ran out of time before the Deep search finished."""

    code = "index_wait_timeout"

    def __init__(self, search_id: str, timeout_seconds: float) -> None:
        super().__init__(f"index_wait_timeout: {search_id} not terminal after {timeout_seconds}s")
        self.search_id = search_id
        self.timeout_seconds = timeout_seconds


_BY_CODE: dict[str, type[IndexAPIError]] = {
    "index_quota_exceeded": IndexQuotaExceededError,
    "index_idempotency_conflict": IndexIdempotencyConflictError,
    "index_result_not_ready": IndexResultNotReadyError,
    "index_result_unavailable": IndexResultUnavailableError,
    "index_search_not_found": IndexSearchNotFoundError,
    "index_source_not_found": IndexSourceNotFoundError,
    "index_source_superseded": IndexSourceSupersededError,
    "index_deep_paused": IndexDeepPausedError,
    "index_deep_capacity_exhausted": IndexDeepCapacityExhaustedError,
    "index_not_available": IndexNotAvailableError,
    "index_scope_missing": IndexScopeMissingError,
    "index_unavailable": IndexUnavailableError,
    "index_api_retired": IndexApiRetiredError,
}


def index_error(error: SwarmsAPIError) -> SwarmsAPIError:
    """Return the typed Index refusal for `error`, or `error` when no Index type applies."""
    kind = _BY_CODE.get(error.code)
    if kind is None and error.status == 402:
        kind = IndexBudgetError
    if kind is None or isinstance(error, kind):
        return error
    typed = kind(error.problem, request_id=error.request_id, idempotency_key=error.idempotency_key)
    typed.retry_after_seconds = error.retry_after_seconds
    return typed

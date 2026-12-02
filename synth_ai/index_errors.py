"""Typed Index refusals (`synth-index-search-v1`, SYN-6214).

Each Index problem code has one exception class. Every class keeps the server
Problem, request id and idempotency key of the refused call; generic callers can
still catch the shared status classes (`RateLimitedError`, `ConflictError`, ...).
When an upstream (synth-index or the Agents Deep execution) caused the refusal,
`upstream_service` and `upstream_code` name it.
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
    "IndexCapabilityRefusedError",
    "IndexDeadlineExceededError",
    "IndexDeepCapacityExhaustedError",
    "IndexDeepCapacityRefusedError",
    "IndexDeepOrgShareExhaustedError",
    "IndexDeepPausedError",
    "IndexIdempotencyConflictError",
    "IndexNotAvailableError",
    "IndexQuotaExceededError",
    "IndexRequestRefusedError",
    "IndexResultNotReadyError",
    "IndexResultUnavailableError",
    "IndexRetrievalUnavailableError",
    "IndexScopeMissingError",
    "IndexSearchNotFoundError",
    "IndexSourceNotFoundError",
    "IndexSourceSupersededError",
    "IndexUnavailableError",
    "IndexUpstreamRefusedError",
    "IndexWaitTimeoutError",
    "index_error",
]


class IndexAPIError(SwarmsAPIError):
    """Base class of every typed Index refusal."""

    @property
    def upstream_service(self) -> str | None:
        """The upstream that refused (`synth_index` or `agents`); None when Core decided."""
        value = self.problem.upstream_service
        return None if value is None else str(value)

    @property
    def upstream_code(self) -> str | None:
        """The upstream's own error code (for example `index_lexical_unavailable`)."""
        return self.problem.upstream_code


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
    """503: Index retrieval failed; a failed Fast search keeps a readable `search_id`.

    Exact-source reads also answer `index_overloaded`, `index_unreachable` and
    `index_transport_failed` with this class; `cause` carries the specific class.
    """

    @property
    def search_id(self) -> str | None:
        return self.problem.search_id


class IndexRetrievalUnavailableError(IndexUnavailableError):
    """503: synth-index could not serve retrieval (for example a replica without its
    lexical snapshot). `upstream_code` names synth-index's code; retry after
    `retry_after_seconds`. Not charged.
    """


class IndexUpstreamRefusedError(IndexAPIError, UpstreamUnavailableError):
    """502: synth-index refused or mis-answered Core's own request (Core's fault, not the
    caller's). Nothing is charged; `upstream_status` and `upstream_code` say why.
    """


class IndexCapabilityRefusedError(IndexUpstreamRefusedError):
    """502: synth-index refused Core's capability (401/403, for example expired)."""


class IndexRequestRefusedError(IndexUpstreamRefusedError):
    """502: synth-index refused Core's request with another 4xx."""


class IndexDeadlineExceededError(IndexAPIError, UpstreamUnavailableError):
    """504: synth-index did not answer within the deadline; the read may have run
    (outcome unknown). Nothing is charged.
    """


class IndexDeepCapacityRefusedError(IndexAPIError, UpstreamUnavailableError):
    """503 (or 429 per organization): no new Deep search was admitted; nothing was
    held or charged.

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


class IndexDeepOrgShareExhaustedError(IndexDeepCapacityRefusedError, RateLimitedError):
    """429: this organization already runs its share of Deep searches (`dimension`
    `org_in_flight`); retry after one finishes.
    """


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
    "index_deep_org_share_exhausted": IndexDeepOrgShareExhaustedError,
    "index_not_available": IndexNotAvailableError,
    "index_scope_missing": IndexScopeMissingError,
    "index_unavailable": IndexUnavailableError,
    "index_overloaded": IndexUnavailableError,
    "index_unreachable": IndexUnavailableError,
    "index_transport_failed": IndexUnavailableError,
    "index_retrieval_unavailable": IndexRetrievalUnavailableError,
    "index_capability_refused": IndexCapabilityRefusedError,
    "index_request_refused": IndexRequestRefusedError,
    "index_upstream_failed": IndexUpstreamRefusedError,
    "index_response_invalid": IndexUpstreamRefusedError,
    "index_corpus_unidentified": IndexUpstreamRefusedError,
    "index_source_window_invalid": IndexUpstreamRefusedError,
    "index_retrieval_unclassified": IndexUpstreamRefusedError,
    "index_deadline_exceeded": IndexDeadlineExceededError,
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

"""Typed Index refusals (`synth-index-search-v1`, SYN-6214).

Each Index problem code has one exception class. Every class keeps the server
Problem, request id and idempotency key of the refused call; generic callers can
still catch the shared status classes (`RateLimitedError`, `ConflictError`, ...).
When an upstream (synth-index or the Agents Deep execution) caused the refusal,
`upstream_service` and `upstream_code` name it.
"""

from __future__ import annotations

from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from .errors import (
    ConflictError,
    ForbiddenError,
    InvalidRequestError,
    NotFoundError,
    PaymentRequiredError,
    RateLimitedError,
    SwarmsAPIError,
    SynthError,
    UpstreamUnavailableError,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ._generated.models import ProblemOperationClass, ProblemRateWindow, ProblemUpstreamService

__all__ = [
    "IndexAPIError",
    "IndexApiRetiredError",
    "IndexBudgetError",
    "IndexCapabilityRefusedError",
    "IndexDeadlineExceededError",
    "IndexDeepCapacityExhaustedError",
    "IndexDeepCapacityRefusedError",
    "IndexDeepDeadlineBelowMinimumError",
    "IndexDeepMaxChargeBelowMinimumError",
    "IndexDeepOrgShareExhaustedError",
    "IndexDeepPausedError",
    "IndexErrorCode",
    "IndexIdempotencyConflictError",
    "IndexMonitorUnavailableError",
    "IndexNotAvailableError",
    "IndexQuotaExceededError",
    "IndexRequestIdAmbiguousError",
    "IndexRequestRefusedError",
    "IndexResultNotReadyError",
    "IndexResultReviewPendingError",
    "IndexResultReviewUnavailableError",
    "IndexResultUnavailableError",
    "IndexResultWithheldError",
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
    def upstream_service(self) -> ProblemUpstreamService | None:
        """The upstream that refused (`synth_index` or `agents`); None when Core decided."""
        return self.problem.upstream_service

    @property
    def upstream_code(self) -> str | None:
        """The upstream's own error code (for example `index_lexical_unavailable`)."""
        return self.problem.upstream_code


class IndexQuotaExceededError(IndexAPIError, RateLimitedError):
    """429: an Index rate window is exhausted; retry after `retry_after_seconds`."""

    @property
    def operation_class(self) -> ProblemOperationClass | None:
        """The exhausted bucket: `fast`, `deep` or `source`."""
        return self.problem.operation_class

    @property
    def rate_window(self) -> ProblemRateWindow | None:
        """The fixed UTC window that binds: `minute`, `hour` or `day`."""
        return self.problem.rate_window


class IndexIdempotencyConflictError(IndexAPIError, ConflictError):
    """409: the Idempotency-Key was already used with a different intent."""


class IndexResultNotReadyError(IndexAPIError, ConflictError):
    """409: the search is not terminal; poll again after `retry_after_seconds`."""


class IndexResultReviewPendingError(IndexResultNotReadyError):
    """202 `index_result_review_pending`: the Deep search completed but its Monitor
    delivery review has not decided yet. No result bytes and no charge are decided;
    poll again after `retry_after_seconds` (`wait` does). The SDK raises this from
    the server's 202 reply: `problem.upstream_status` is 202 and `problem.status`
    the not-ready 409 of its parent class.
    """

    @property
    def search_id(self) -> str | None:
        return self.problem.search_id

    @property
    def review_state(self) -> str | None:
        """The search's `review_state` (`review_pending`), from the 202 body."""
        value = (self.problem.model_extra or {}).get("review_state")
        return None if value is None else str(value)


class IndexResultWithheldError(IndexAPIError, ForbiddenError):
    """403: the Monitor delivery review withheld the Deep result or the exact-source
    window (`index.contents`); it is never delivered and is charged $0. Final for a
    Deep result; a source read is re-reviewed on every read.
    """


class IndexResultReviewUnavailableError(IndexAPIError, UpstreamUnavailableError):
    """503: the Monitor delivery review could not decide; nothing is delivered and
    it is charged $0. For a Deep result the review exhausted its attempts: final,
    not retryable. For an exact-source read (`index.contents`) the review could not
    decide on this read (no reviewer, broker outage, uncertain verdict);
    `upstream_service` is `openmonitor_broker` when the broker answered and
    `problem.retryable` says whether reading again may succeed.
    """


class IndexResultUnavailableError(IndexAPIError):
    """410: the search has no deliverable result (failed, cancelled, expired, unavailable)."""


class IndexSearchNotFoundError(IndexAPIError, NotFoundError):
    """404: no such search for this caller (foreign ids answer the same)."""


class IndexRequestIdAmbiguousError(IndexAPIError, ConflictError):
    """409: the X-Request-ID admitted more than one of the caller's searches (the
    client reused it); open the search by search id or receipt id instead.
    """


class IndexNotAvailableError(IndexAPIError, NotFoundError):
    """404: Index is not exposed on this deployment yet."""


class IndexSourceNotFoundError(IndexAPIError, NotFoundError):
    """404: no readable revision in the caller's scope (absent, withdrawn and foreign look alike)."""


class IndexSourceSupersededError(IndexAPIError):
    """410: the revision was superseded; its exact contents are no longer readable (not charged)."""


class IndexDeepMaxChargeBelowMinimumError(IndexAPIError, InvalidRequestError):
    """422: the Deep `maximum_charge` is below the minimum ($0.25, capabilities
    `deep_minimum_maximum_charge`). Nothing was admitted, held or charged.
    """


class IndexDeepDeadlineBelowMinimumError(IndexAPIError, InvalidRequestError):
    """422: the Deep `deadline_seconds` is below the minimum (150 s, capabilities
    `request_limits.deep_deadline_seconds.min`). Nothing was admitted, held or charged.
    """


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


class IndexMonitorUnavailableError(IndexUnavailableError):
    """503 `index_monitor_unavailable`: the OpenMonitor delivery review could not
    decide (for example the broker answered `monitor_not_ready`), so nothing was
    delivered and nothing is charged. `upstream_service` is `openmonitor_broker`
    and `upstream_code` the broker's own code; `problem.retryable` says whether a
    resend under a new Idempotency-Key may succeed after `retry_after_seconds`.
    """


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
    def operation_class(self) -> ProblemOperationClass | None:
        """The refused bucket (`deep`)."""
        return self.problem.operation_class

    @property
    def dimension(self) -> str | None:
        """The exhausted platform dimension (for example `in_flight`).

        Read from the Problem's extension members: the vendored contract does not
        declare `dimension` on Problem yet, so it stays an open string here.
        """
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


class IndexErrorCode(StrEnum):
    """Every Problem `code` Core answers on an Index route (closed set)."""

    QUOTA_EXCEEDED = "index_quota_exceeded"
    IDEMPOTENCY_CONFLICT = "index_idempotency_conflict"
    RESULT_NOT_READY = "index_result_not_ready"
    RESULT_UNAVAILABLE = "index_result_unavailable"
    RESULT_REVIEW_PENDING = "index_result_review_pending"
    RESULT_WITHHELD = "index_result_withheld"
    RESULT_REVIEW_UNAVAILABLE = "index_result_review_unavailable"
    SEARCH_NOT_FOUND = "index_search_not_found"
    REQUEST_ID_AMBIGUOUS = "index_request_id_ambiguous"
    SOURCE_NOT_FOUND = "index_source_not_found"
    SOURCE_SUPERSEDED = "index_source_superseded"
    DEEP_PAUSED = "index_deep_paused"
    DEEP_CAPACITY_EXHAUSTED = "index_deep_capacity_exhausted"
    DEEP_ORG_SHARE_EXHAUSTED = "index_deep_org_share_exhausted"
    DEEP_MAX_CHARGE_BELOW_MINIMUM = "index_deep_max_charge_below_minimum"
    DEEP_DEADLINE_BELOW_MINIMUM = "index_deep_deadline_below_minimum"
    NOT_AVAILABLE = "index_not_available"
    SCOPE_MISSING = "index_scope_missing"
    UNAVAILABLE = "index_unavailable"
    MONITOR_UNAVAILABLE = "index_monitor_unavailable"
    SCOPE_UNAVAILABLE = "index_scope_unavailable"
    OVERLOADED = "index_overloaded"
    UNREACHABLE = "index_unreachable"
    TRANSPORT_FAILED = "index_transport_failed"
    RETRIEVAL_UNAVAILABLE = "index_retrieval_unavailable"
    CAPABILITY_REFUSED = "index_capability_refused"
    REQUEST_REFUSED = "index_request_refused"
    UPSTREAM_FAILED = "index_upstream_failed"
    RESPONSE_INVALID = "index_response_invalid"
    CORPUS_UNIDENTIFIED = "index_corpus_unidentified"
    SOURCE_WINDOW_INVALID = "index_source_window_invalid"
    RETRIEVAL_UNCLASSIFIED = "index_retrieval_unclassified"
    DEADLINE_EXCEEDED = "index_deadline_exceeded"
    API_RETIRED = "index_api_retired"


_CODES: Final[Mapping[str, IndexErrorCode]] = MappingProxyType(
    {code.value: code for code in IndexErrorCode}
)

_BY_CODE: Final[Mapping[IndexErrorCode, type[IndexAPIError]]] = MappingProxyType(
    {
        IndexErrorCode.QUOTA_EXCEEDED: IndexQuotaExceededError,
        IndexErrorCode.IDEMPOTENCY_CONFLICT: IndexIdempotencyConflictError,
        IndexErrorCode.RESULT_NOT_READY: IndexResultNotReadyError,
        IndexErrorCode.RESULT_UNAVAILABLE: IndexResultUnavailableError,
        IndexErrorCode.RESULT_REVIEW_PENDING: IndexResultReviewPendingError,
        IndexErrorCode.RESULT_WITHHELD: IndexResultWithheldError,
        IndexErrorCode.RESULT_REVIEW_UNAVAILABLE: IndexResultReviewUnavailableError,
        IndexErrorCode.SEARCH_NOT_FOUND: IndexSearchNotFoundError,
        IndexErrorCode.REQUEST_ID_AMBIGUOUS: IndexRequestIdAmbiguousError,
        IndexErrorCode.SOURCE_NOT_FOUND: IndexSourceNotFoundError,
        IndexErrorCode.SOURCE_SUPERSEDED: IndexSourceSupersededError,
        IndexErrorCode.DEEP_PAUSED: IndexDeepPausedError,
        IndexErrorCode.DEEP_CAPACITY_EXHAUSTED: IndexDeepCapacityExhaustedError,
        IndexErrorCode.DEEP_ORG_SHARE_EXHAUSTED: IndexDeepOrgShareExhaustedError,
        IndexErrorCode.DEEP_MAX_CHARGE_BELOW_MINIMUM: IndexDeepMaxChargeBelowMinimumError,
        IndexErrorCode.DEEP_DEADLINE_BELOW_MINIMUM: IndexDeepDeadlineBelowMinimumError,
        IndexErrorCode.NOT_AVAILABLE: IndexNotAvailableError,
        IndexErrorCode.SCOPE_MISSING: IndexScopeMissingError,
        IndexErrorCode.UNAVAILABLE: IndexUnavailableError,
        IndexErrorCode.MONITOR_UNAVAILABLE: IndexMonitorUnavailableError,
        IndexErrorCode.SCOPE_UNAVAILABLE: IndexUnavailableError,
        IndexErrorCode.OVERLOADED: IndexUnavailableError,
        IndexErrorCode.UNREACHABLE: IndexUnavailableError,
        IndexErrorCode.TRANSPORT_FAILED: IndexUnavailableError,
        IndexErrorCode.RETRIEVAL_UNAVAILABLE: IndexRetrievalUnavailableError,
        IndexErrorCode.CAPABILITY_REFUSED: IndexCapabilityRefusedError,
        IndexErrorCode.REQUEST_REFUSED: IndexRequestRefusedError,
        IndexErrorCode.UPSTREAM_FAILED: IndexUpstreamRefusedError,
        IndexErrorCode.RESPONSE_INVALID: IndexUpstreamRefusedError,
        IndexErrorCode.CORPUS_UNIDENTIFIED: IndexUpstreamRefusedError,
        IndexErrorCode.SOURCE_WINDOW_INVALID: IndexUpstreamRefusedError,
        IndexErrorCode.RETRIEVAL_UNCLASSIFIED: IndexUpstreamRefusedError,
        IndexErrorCode.DEADLINE_EXCEEDED: IndexDeadlineExceededError,
        IndexErrorCode.API_RETIRED: IndexApiRetiredError,
    }
)
if _BY_CODE.keys() != set(IndexErrorCode):  # exhaustive by construction, checked at import
    raise AssertionError("index error table must map every IndexErrorCode")


def index_error(error: SwarmsAPIError) -> SwarmsAPIError:
    """Return the typed Index refusal for `error`, or `error` when no Index type applies."""
    code = _CODES.get(error.code)
    kind = None if code is None else _BY_CODE[code]
    if kind is None and error.status == 402:
        kind = IndexBudgetError
    if kind is None or isinstance(error, kind):
        return error
    typed = kind(error.problem, request_id=error.request_id, idempotency_key=error.idempotency_key)
    typed.retry_after_seconds = error.retry_after_seconds
    return typed

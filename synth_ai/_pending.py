"""Typed refusals for a 202 "not yet" reply beside an operation's 200 success.

An operation whose contract declares both a 200 success and a distinct 202 schema
(`Operation.pending_model`, for example `getIndexSearchResult` answering
`IndexSearchReviewPending` while the Monitor delivery review runs) never decodes a
202 body as its success model. The 202 becomes a typed, retryable refusal keyed by
the body's `code`; the server's real status stays in `upstream_status`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, NoReturn

from pydantic import ValidationError

from ._generated.models import MODELS, Problem
from .errors import ResponseContractError, local_problem, raise_problem, retry_after_seconds

if TYPE_CHECKING:
    import httpx

PENDING_STATUS: Final = 202
"""The only non-200 success status the SDK treats as a pending refusal."""
PENDING_REFUSAL_STATUS: Final = 409
"""Problem status of the refusal: a not-ready read, as `index_result_not_ready` answers."""
_CARRIED_FIELDS: Final = ("search_id", "review_state")
"""Body members copied onto the refusal's Problem (typed accessors read them)."""


def raise_pending(
    operation_id: str, pending_model: str, response: httpx.Response, sent_request_id: str
) -> NoReturn:
    """Raise the typed refusal for a 202 pending reply."""
    request_id = _request_id(response, sent_request_id)

    def invalid() -> ResponseContractError:
        return ResponseContractError(
            local_problem("response_contract_invalid", operation_id, upstream_status=202),
            request_id=request_id,
        )

    try:
        body = MODELS[pending_model].model_validate_json(response.content)
    except ValidationError as error:
        raise invalid() from error
    fields = body.model_dump(mode="json")
    code = fields.get("code")
    if not isinstance(code, str) or not code:
        raise invalid()
    base = local_problem(
        code,
        operation_id,
        status=PENDING_REFUSAL_STATUS,
        upstream_status=PENDING_STATUS,
        detail=f"{code}: the server answered 202; retry after Retry-After",
    )
    try:
        # Carried members are open extras of the pending model; Problem validates them.
        problem = Problem.model_validate(
            {
                **base.model_dump(),
                "retryable": True,
                **{name: fields[name] for name in _CARRIED_FIELDS if fields.get(name) is not None},
            }
        )
    except ValidationError as error:
        raise invalid() from error
    raise_problem(
        problem,
        request_id=request_id,
        retry_after_seconds=retry_after_seconds(response.headers.get("retry-after")),
    )
    raise AssertionError("raise_problem always raises")  # pragma: no cover


def _request_id(response: httpx.Response, sent_request_id: str) -> str:
    served = response.headers.get("x-request-id")
    return served if isinstance(served, str) and served else sent_request_id

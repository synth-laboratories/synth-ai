"""Public Problem Details retain the server's refusal and outcome semantics."""

from __future__ import annotations

import asyncio
from enum import StrEnum
from typing import TYPE_CHECKING, ClassVar

from pydantic import ValidationError

from ._generated.models import File, Problem, ProblemOutcome, RunSnapshot
from ._limits import UPLOAD_MEDIA_TYPE_MAX_BYTES
from ._retry import retry_after_seconds, server_retry_after

if TYPE_CHECKING:
    import httpx

    from ._stream import StreamCheckpoint


__all__ = [
    "ApiVersionUnsupportedError",
    "ArtifactoryOriginRequiresHumanCredentialError",
    "ArtifactoryPayloadError",
    "ArtifactoryRevisionConflictError",
    "BillingAdminRequiredError",
    "BrowserSessionRequiredError",
    "ClientClosedError",
    "ConflictError",
    "ContinueFromInputsUnavailableError",
    "ContinueFromNotFoundError",
    "ContinueFromNotTerminalError",
    "DataIntegrityError",
    "DirectoryUploadCancelledError",
    "DirectoryUploadError",
    "ErrorKind",
    "ForbiddenError",
    "InsufficientCreditsError",
    "InvalidRequestError",
    "LaunchBudgetBelowActorFloorError",
    "LaunchChoiceUnaffordableError",
    "LaunchMenuRevisionStaleError",
    "LaunchValidationError",
    "LimitAboveCeilingError",
    "LimitStillReachedError",
    "LimitsRevisionConflictError",
    "MalformedErrorResponseError",
    "MessageReplyTimeoutError",
    "MessageReplyUnavailableError",
    "MessageTooLargeError",
    "MessagingUnavailableError",
    "NotFoundError",
    "OutputContentTooLargeError",
    "PaginationError",
    "PaymentRequiredError",
    "PlanRequestCooldownError",
    "ProviderPolicyError",
    "ProviderPresetNotAllowedError",
    "RateLimitedError",
    "ResourceAdmissionError",
    "ResponseContractError",
    "ResultUnavailableError",
    "RunBudgetBelowCallBoundError",
    "RunExpiredError",
    "RunFailedError",
    "RunHistoryUnavailableError",
    "RunMessageQueueFullError",
    "RunMessageRateLimitedError",
    "RunNotAcceptingMessagesError",
    "RunObservationError",
    "RunPausedError",
    "RunReplaySettlementPendingError",
    "ServerError",
    "SpendEntitlementExceededError",
    "SubscriptionChangePaymentFailedError",
    "SwarmsAPIError",
    "SynthError",
    "TransportFailureError",
    "UnauthenticatedError",
    "UpgradeRequiredError",
    "UploadFormatUnsupportedError",
    "UploadSizeExceededError",
    "UploadTransferError",
    "UpstreamUnavailableError",
    "WaitTimeoutError",
    "check_upload_format",
    "local_problem",
    "output_content_too_large",
    "raise_for_response",
    "raise_problem",
    "retry_after_seconds",
    "stream_interrupted",
    "upload_format_unsupported",
    "upload_size_exceeded",
]


class ErrorKind(StrEnum):
    API = "api"
    TRANSPORT = "transport"
    CONTRACT = "contract"
    UPLOAD = "upload"
    OBSERVATION = "observation"
    CONFIGURATION = "configuration"
    INTEGRITY = "integrity"
    LIFECYCLE = "lifecycle"


class SynthError(Exception):
    """Base SDK error with a stable category and machine-readable code."""

    kind: ClassVar[ErrorKind] = ErrorKind.CONFIGURATION
    code: str = "sdk_error"


class ClientClosedError(SynthError, RuntimeError):
    kind = ErrorKind.LIFECYCLE
    code = "client_closed"


class DataIntegrityError(SynthError, ValueError):
    kind = ErrorKind.INTEGRITY
    code = "content_integrity_failed"


class ArtifactoryPayloadError(SynthError, ValueError):
    """A Human Artifactory payload is the wrong type or does not match its category's schema."""

    code = "artifactory_payload_invalid"


class PaginationError(SynthError, ValueError):
    code = "pagination_invalid"

    def __init__(self, message: str, *, cursor: str | None) -> None:
        super().__init__(message)
        self.cursor = cursor


class SwarmsAPIError(SynthError):
    kind = ErrorKind.API
    checkpoint: StreamCheckpoint | None = None
    retry_after_seconds: int | None = None
    """The refusal's `Retry-After` in whole seconds, when the server sent one."""

    def __init__(
        self, problem: Problem, *, request_id: str | None = None, idempotency_key: str | None = None
    ) -> None:
        super().__init__(f"{problem.code}: {problem.detail}")
        self.problem = problem
        self.code = problem.code
        self.status = problem.status
        self.service = problem.service
        self.stage = problem.stage
        self.outcome = problem.outcome
        self.request_id = request_id
        self.idempotency_key = idempotency_key


class InvalidRequestError(SwarmsAPIError):
    pass


class LaunchValidationError(InvalidRequestError, ValueError):
    """A local launch refusal; also preserves ValueError compatibility."""


class UnauthenticatedError(SwarmsAPIError):
    pass


class ApiKeyInvalidError(UnauthenticatedError):
    """401 api_key_invalid: an unknown key, or one whose user, org, membership or grant is gone.

    Core discloses nothing further about the key. Configure a valid key.
    """


class ApiKeyRefusedError(UnauthenticatedError):
    """A 401 for a key Core recognised but no longer accepts (expired or revoked).

    The Problem names the key without its secret: `key_last4`, `credential_name`
    when the key has one, and `next_action`.
    """

    @property
    def key_last4(self) -> str | None:
        return self.problem.key_last4

    @property
    def credential_name(self) -> str | None:
        return self.problem.credential_name

    @property
    def next_action(self) -> str | None:
        return self.problem.next_action


class ApiKeyExpiredError(ApiKeyRefusedError):
    """401 api_key_expired: the key passed its expiry (`expired_at`, UTC). Mint a new key."""

    @property
    def expired_at(self) -> str | None:
        return self.problem.expired_at


class ApiKeyRevokedError(ApiKeyRefusedError):
    """401 api_key_revoked: the key was revoked or rotated out. Use its replacement."""


class PaymentRequiredError(SwarmsAPIError):
    pass


class ForbiddenError(SwarmsAPIError):
    pass


class NotFoundError(SwarmsAPIError):
    pass


class ConflictError(SwarmsAPIError):
    pass


class ContinueFromNotFoundError(NotFoundError):
    """The parent run is absent or inaccessible in the caller's organization."""


class ContinueFromNotTerminalError(ConflictError):
    """The selected parent has not reached a terminal state."""


class ContinueFromInputsUnavailableError(ConflictError):
    """The parent's required retained input references are unavailable."""


class LimitsRevisionConflictError(ConflictError):
    @property
    def current_revision(self) -> int | None:
        if self.problem.current_revision is not None:
            return self.problem.current_revision
        value = (self.problem.model_extra or {}).get("current_revision")
        if type(value) is int and value >= 0:
            return value
        if isinstance(value, str) and value.isascii() and value.isdigit():
            return int(value)
        return None


class LimitAboveCeilingError(InvalidRequestError):
    pass


class LimitStillReachedError(ConflictError):
    pass


class RunExpiredError(ConflictError):
    pass


class SpendEntitlementExceededError(PaymentRequiredError):
    pass


class RateLimitedError(SwarmsAPIError):
    pass


class UpstreamUnavailableError(SwarmsAPIError):
    """A 502/503/504 refusal.

    For `run_message_admission_pending`, raised only after the SDK's bounded
    same-key retry ran out: `attempts` counts requests sent and `elapsed_seconds`
    the time spent; both are None for every other refusal.
    """

    attempts: int | None = None
    elapsed_seconds: float | None = None


class MessageTooLargeError(InvalidRequestError):
    """The UTF-8 message body exceeds the public message limit."""


class RunMessageRateLimitedError(RateLimitedError):
    """The run's send allowance is exhausted; the Problem owns retryability."""


class RunNotAcceptingMessagesError(ConflictError):
    """The run cannot currently accept a customer message."""


class RunMessageQueueFullError(ConflictError):
    """The bounded customer queue has no capacity."""


class MessagingUnavailableError(UpstreamUnavailableError):
    """The run has no admitted customer messaging interface."""


class RunReplaySettlementPendingError(UpstreamUnavailableError):
    """503 on objective and event reads: Orchestra is settling the run's replay epoch (retryable)."""

    @property
    def retry_after_ms(self) -> int | None:
        """Core's delay: body `retry_after_ms`, else the `Retry-After` header."""
        seconds = self.retry_after_seconds
        return self.problem.retry_after_ms or (None if seconds is None else seconds * 1000)


class ServerError(SwarmsAPIError):
    pass


class ApiVersionUnsupportedError(SwarmsAPIError):
    """The server refused the requested Synth-API-Version or Synth-API-Major (406)."""


class UpgradeRequiredError(SwarmsAPIError):
    """The API no longer serves this synth-ai version (426 client_upgrade_required).

    SDK releases are full cutovers with no support window; upgrade with
    `pip install -U synth-ai`. Never retried.
    """

    UPGRADE_HINT: ClassVar[str] = "pip install -U synth-ai"

    def __init__(
        self, problem: Problem, *, request_id: str | None = None, idempotency_key: str | None = None
    ) -> None:
        super().__init__(problem, request_id=request_id, idempotency_key=idempotency_key)
        self.minimum_version: str | None = problem.minimum_version
        self.client_version: str | None = problem.client_version


class UploadFormatUnsupportedError(InvalidRequestError):
    """422 upload_format_unsupported: the media type is not an accepted upload format.

    Raised before transfer for a media type outside Core's bounded ASCII
    type/subtype grammar. Binary media types are accepted.
    """

    maximum_media_type_bytes: ClassVar[int] = UPLOAD_MEDIA_TYPE_MAX_BYTES


class UploadSizeExceededError(InvalidRequestError):
    """422 upload_size_exceeded: the file is larger than Core accepts for one upload.

    Raised before transfer for a file over `maximum_size_bytes` (16 MiB), and
    mapped from Core's own 422. The Problem carries `maximum_size_bytes`.
    """


class OutputContentTooLargeError(InvalidRequestError):
    """413 output_content_too_large_for_mcp: the output is over the MCP inline bound.

    The Problem carries `byte_size` (a lower bound when `byte_size_lower_bound`),
    `max_bytes` and `download_operation`; read it with `download_output` instead.
    """


def output_content_too_large(
    byte_size: int, max_bytes: int, *, lower_bound: bool
) -> OutputContentTooLargeError:
    base = local_problem(
        "output_content_too_large_for_mcp",
        "getRunOutputContent",
        status=413,
        detail=f"output is {'over ' if lower_bound else ''}{byte_size} bytes; MCP returns at most {max_bytes}. Download it over HTTP (getRunOutputContent).",
    )
    return OutputContentTooLargeError(
        Problem.model_validate(
            {
                **base.model_dump(),
                "byte_size": byte_size,
                "byte_size_lower_bound": lower_bound,
                "max_bytes": max_bytes,
                "download_operation": "getRunOutputContent",
            }
        )
    )


class LaunchBudgetBelowActorFloorError(InvalidRequestError):
    """422 launch_budget_below_actor_floor: maximum_charge cannot fund every actor at once.

    The budget must cover the planner, the reviewer and each of
    `limits.parallel_workers` workers; the Problem detail states the minimum in
    micro-USD. Raise the budget or lower parallel_workers.
    """


class ProviderPolicyError(InvalidRequestError):
    pass


class ProviderPresetNotAllowedError(ForbiddenError):
    pass


class ResourceAdmissionError(InvalidRequestError):
    pass


class MalformedErrorResponseError(SwarmsAPIError):
    kind = ErrorKind.CONTRACT


class TransportFailureError(SwarmsAPIError):
    """A transport or retryable stream failure outlasted its bounded reconnects.

    Observation failures retain the delivery checkpoint, the number of feed
    connections attempted and the last authoritative snapshot, when one was read.
    """

    kind = ErrorKind.TRANSPORT
    snapshot: RunSnapshot | None = None
    connection_attempts: int | None = None


class UploadTransferError(SynthError):
    kind = ErrorKind.UPLOAD
    code = "upload_incomplete"

    def __init__(self, upload_id: str, idempotency_key: str) -> None:
        super().__init__("Upload is incomplete; resume the retained upload")
        self.upload_id = upload_id
        self.idempotency_key = idempotency_key


class DirectoryUploadError(SynthError):
    """A partial directory upload retains committed files and retry identity."""

    kind = ErrorKind.UPLOAD
    code = "directory_upload_incomplete"

    def __init__(
        self,
        name: str,
        completed_files: tuple[File, ...],
        idempotency_key: str,
        file_idempotency_key: str,
    ) -> None:
        super().__init__(f"Directory upload is incomplete at {name}")
        self.name = name
        self.completed_files = completed_files
        self.idempotency_key = idempotency_key
        self.file_idempotency_key = file_idempotency_key


class DirectoryUploadCancelledError(asyncio.CancelledError):
    """Cancellation retains directory custody while remaining a CancelledError."""

    code = "directory_upload_cancelled"

    def __init__(
        self,
        name: str,
        completed_files: tuple[File, ...],
        idempotency_key: str,
        file_idempotency_key: str,
    ) -> None:
        super().__init__(f"Directory upload cancelled at {name}")
        self.name = name
        self.completed_files = completed_files
        self.idempotency_key = idempotency_key
        self.file_idempotency_key = file_idempotency_key


class ResponseContractError(SwarmsAPIError):
    """A response could not be decoded; mutation identity remains recoverable."""

    kind = ErrorKind.CONTRACT


class RunObservationError(SynthError):
    kind = ErrorKind.OBSERVATION

    def __init__(
        self, message: str, *, snapshot: RunSnapshot | None = None, run_id: str | None = None
    ) -> None:
        super().__init__(message)
        self.snapshot = snapshot
        self.run_id = snapshot.run_id if snapshot is not None else run_id


class MessageReplyTimeoutError(RunObservationError):
    """A local observation deadline; the server message remains unchanged."""

    code = "message_reply_timeout"

    def __init__(self, *, run_id: str, message_id: str) -> None:
        super().__init__("Message reply was not observed before the deadline", run_id=run_id)
        self.message_id = message_id


class MessageReplyUnavailableError(RunObservationError):
    """The feed reached finality without a correlated reply."""

    code = "message_reply_unavailable"

    def __init__(self, *, run_id: str, message_id: str) -> None:
        super().__init__("Run closed without an observed message reply", run_id=run_id)
        self.message_id = message_id


class RunFailedError(RunObservationError):
    code = "run_failed"


class RunPausedError(RunObservationError):
    code = "run_paused"


class WaitTimeoutError(RunObservationError):
    code = "wait_timeout"


class ResultUnavailableError(RunObservationError):
    code = "result_unavailable"


class RunHistoryUnavailableError(RunObservationError):
    code = "run_history_unavailable"


class RunBudgetBelowCallBoundError(InvalidRequestError):
    code = "run_budget_below_call_bound"

    @property
    def minimum_budget_micros(self) -> int | None:
        return self.problem.minimum_budget_micros

    @property
    def budget_floor(self) -> object:
        return self.problem.budget_floor


class InsufficientCreditsError(PaymentRequiredError):
    code = "insufficient_credits"


class LaunchChoiceUnaffordableError(PaymentRequiredError):
    code = "launch_choice_unaffordable"


class LaunchMenuRevisionStaleError(ConflictError):
    code = "launch_menu_revision_stale"


class SubscriptionChangePaymentFailedError(PaymentRequiredError):
    code = "subscription_change_payment_failed"


class BillingAdminRequiredError(ForbiddenError):
    code = "billing_admin_required"


class BrowserSessionRequiredError(ForbiddenError):
    code = "browser_session_required"


class PlanRequestCooldownError(RateLimitedError):
    code = "plan_request_cooldown"


class ArtifactoryOriginRequiresHumanCredentialError(ForbiddenError):
    """origin=human (or revising a human record) needs a Console session or personal API key.

    Automation keys, legacy keys and MCP OAuth grants are refused (403); write the
    record with origin=agent instead, or sign in as the person who owns it.
    """

    code = "artifactory_origin_requires_human_credential"


class ArtifactoryRevisionConflictError(ConflictError):
    """expected_revision or expected_supersedes_digest no longer matches (409).

    Another writer revised the record first; read it again and retry on the new revision.
    """

    code = "artifactory_revision_conflict"


_BY_STATUS: dict[int, type[SwarmsAPIError]] = {
    400: InvalidRequestError,
    401: UnauthenticatedError,
    402: PaymentRequiredError,
    403: ForbiddenError,
    404: NotFoundError,
    406: ApiVersionUnsupportedError,
    409: ConflictError,
    410: NotFoundError,
    422: InvalidRequestError,
    426: UpgradeRequiredError,
    429: RateLimitedError,
    502: UpstreamUnavailableError,
    503: UpstreamUnavailableError,
    504: UpstreamUnavailableError,
}


_BY_CODE: dict[str, type[SwarmsAPIError]] = {
    "api_key_invalid": ApiKeyInvalidError,
    "api_key_expired": ApiKeyExpiredError,
    "api_key_revoked": ApiKeyRevokedError,
    "continue_from_not_found": ContinueFromNotFoundError,
    "continue_from_not_terminal": ContinueFromNotTerminalError,
    "continue_from_inputs_unavailable": ContinueFromInputsUnavailableError,
    "message_too_large": MessageTooLargeError,
    "run_message_rate_limited": RunMessageRateLimitedError,
    "run_not_accepting_messages": RunNotAcceptingMessagesError,
    "run_message_queue_full": RunMessageQueueFullError,
    "messaging_unavailable": MessagingUnavailableError,
    "run_replay_settlement_pending": RunReplaySettlementPendingError,
    "limits_revision_conflict": LimitsRevisionConflictError,
    "limit_above_ceiling": LimitAboveCeilingError,
    "limit_still_reached": LimitStillReachedError,
    "run_expired": RunExpiredError,
    "spend_entitlement_exceeded": SpendEntitlementExceededError,
    "run_budget_below_call_bound": RunBudgetBelowCallBoundError,
    "insufficient_credits": InsufficientCreditsError,
    "budget_exceeded": InsufficientCreditsError,
    "launch_choice_unaffordable": LaunchChoiceUnaffordableError,
    "launch_menu_revision_stale": LaunchMenuRevisionStaleError,
    "subscription_change_payment_failed": SubscriptionChangePaymentFailedError,
    "billing_admin_required": BillingAdminRequiredError,
    "browser_session_required": BrowserSessionRequiredError,
    "plan_request_cooldown": PlanRequestCooldownError,
    "artifactory_origin_requires_human_credential": ArtifactoryOriginRequiresHumanCredentialError,
    "artifactory_revision_conflict": ArtifactoryRevisionConflictError,
    "api_version_unsupported": ApiVersionUnsupportedError,
    "client_upgrade_required": UpgradeRequiredError,
    "upload_format_unsupported": UploadFormatUnsupportedError,
    "upload_size_exceeded": UploadSizeExceededError,
    "launch_budget_below_actor_floor": LaunchBudgetBelowActorFloorError,
    "provider_preset_not_allowed": ProviderPresetNotAllowedError,
    **dict.fromkeys(
        (
            "provider_model_unavailable",
            "provider_preset_unavailable",
            "provider_policy_invalid",
            "provider_policy_mismatch",
            "provider_model_mismatch",
            "routing_constraints_invalid",
            "routing_constraints_unsatisfiable",
        ),
        ProviderPolicyError,
    ),
    **dict.fromkeys(
        (
            "resource_request_invalid",
            "resource_limits_required",
            "grant_not_widenable",
            "resource_routing_unverified",
        ),
        ResourceAdmissionError,
    ),
}


def local_problem(
    code: str,
    stage: str,
    *,
    status: int = 503,
    unknown: bool = False,
    upstream_status: int | None = None,
    detail: str | None = None,
) -> Problem:
    return Problem(
        type="about:blank",
        title=code,
        status=status,
        detail=detail if detail is not None else code,
        instance="urn:synth-ai:request",
        code=code,
        service="synth-ai",
        stage=stage,
        outcome=ProblemOutcome.UNKNOWN if unknown else ProblemOutcome.NOT_ACCEPTED,
        upstream_status=upstream_status,
    )


def stream_interrupted(
    attempts: int, checkpoint: StreamCheckpoint, snapshot: RunSnapshot | None
) -> TransportFailureError:
    """Exhausted feed reconnects; recovery state stays on the error."""
    reconnects = attempts - 1
    error = TransportFailureError(
        local_problem(
            "event_stream_interrupted",
            "listRunEvents",
            detail=(
                f"event stream ended without completion after {attempts} connection "
                f"attempt{'s' if attempts != 1 else ''} ({reconnects} "
                f"reconnect{'s' if reconnects != 1 else ''})"
            ),
        )
    )
    error.checkpoint = checkpoint
    error.snapshot = snapshot
    error.connection_attempts = attempts
    return error


def raise_for_response(response: httpx.Response) -> None:
    if response.is_success:
        return
    try:
        problem = Problem.model_validate_json(response.content)
        if problem.status != response.status_code:
            raise ValueError("status mismatch")
    except (ValidationError, ValueError):
        raise MalformedErrorResponseError(
            local_problem(
                "malformed_error_response",
                "decode",
                status=response.status_code if 400 <= response.status_code <= 599 else 502,
                upstream_status=response.status_code,
                unknown=response.request.method not in {"GET", "HEAD"},
            ),
            request_id=response.headers.get("x-request-id")
            or response.request.headers.get("x-request-id"),
            idempotency_key=response.request.headers.get("idempotency-key"),
        ) from None
    retry_after = response.headers.get("retry-after")
    raise_problem(
        problem,
        request_id=response.headers.get("x-request-id")
        or response.request.headers.get("x-request-id"),
        idempotency_key=response.request.headers.get("idempotency-key"),
        retry_after_seconds=retry_after_seconds(server_retry_after(retry_after, problem)),
    )


def raise_problem(
    problem: Problem,
    *,
    request_id: str | None = None,
    idempotency_key: str | None = None,
    retry_after_seconds: int | None = None,
) -> None:
    kind = _BY_CODE.get(problem.code) or _BY_STATUS.get(
        problem.status, ServerError if problem.status >= 500 else InvalidRequestError
    )
    error = kind(problem, request_id=request_id, idempotency_key=idempotency_key)
    error.retry_after_seconds = retry_after_seconds
    raise error


def upload_format_unsupported(media_type: str | None) -> UploadFormatUnsupportedError:
    """The typed local refusal for a media type Core does not accept for uploads."""
    return UploadFormatUnsupportedError(
        local_problem(
            "upload_format_unsupported",
            "upload",
            status=422,
            detail=f"Media type must be ASCII type/subtype without whitespace, at most {UPLOAD_MEDIA_TYPE_MAX_BYTES} bytes.",
        )
    )


def upload_size_exceeded(maximum_bytes: int) -> UploadSizeExceededError:
    """The typed local refusal for a file over Core's per-upload byte limit."""
    base = local_problem(
        "upload_size_exceeded",
        "upload",
        status=422,
        detail=f"File exceeds the {maximum_bytes}-byte upload limit.",
    )
    return UploadSizeExceededError(
        Problem.model_validate({**base.model_dump(), "maximum_size_bytes": str(maximum_bytes)})
    )


def check_upload_format(media_type: str | None) -> str:
    """Return `media_type` when Core accepts it as an upload, else raise the typed refusal."""
    if media_type is None:
        raise upload_format_unsupported(media_type)
    slash = media_type.find("/")
    if (
        not media_type
        or len(media_type) > UPLOAD_MEDIA_TYPE_MAX_BYTES
        or slash <= 0
        or slash == len(media_type) - 1
        or any(ord(character) <= 32 or ord(character) >= 127 for character in media_type)
    ):
        raise upload_format_unsupported(media_type)
    return media_type

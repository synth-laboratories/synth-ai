"""HTTP read helpers for dedicated objective endpoints and snapshot compatibility (SYN-6118)."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from urllib.parse import quote

import httpx
from pydantic import JsonValue, ValidationError

from ._generated.models import ObjectiveAnswer, Problem
from ._operations import response_problem, retryable_response
from ._replay_errors import EPOCH_UNSETTLED_CODE
from ._retry import (
    SETTLEMENT_PENDING_CODE,
    retry_after_ms_value,
    retry_after_seconds,
    retry_delay,
    server_retry_after,
)
from ._validation import require_non_empty
from ._wire import JSON_VALUE
from .errors import (
    ConflictError,
    NotFoundError,
    ResponseContractError,
    RunReplayEpochUnsettledError,
    RunReplaySettlementPendingError,
    SwarmsAPIError,
    TransportFailureError,
    local_problem,
    raise_for_response,
)
from .objectives import (
    ObjectiveAnswerExport,
    ObjectiveAnswerExportState,
    ObjectiveDetail,
    ObjectivesReadStatus,
    RunObjectivesRead,
    answer_export_from_objective,
    objective_detail_from_payload,
    objectives_read_from_payload,
    objectives_read_from_snapshot,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic import BaseModel

    from ._transport import Transport
    from .swarms import AsyncSwarms

__all__ = [
    "decode_wire_detail",
    "decode_wire_list",
    "get_objective",
    "get_objective_answer",
    "get_objective_fallback",
    "list_objectives",
    "list_objectives_fallback",
]

_ROUTE_ABSENT_CODES = frozenset({"route_not_found", "not_found", "method_not_allowed"})
_RESOURCE_NOT_FOUND_CODES = frozenset({"run_not_found", "objective_not_found"})


def _is_route_absent(error: SwarmsAPIError) -> bool:
    """True only when the responding Core server does not implement the dedicated objectives route."""
    if error.problem.code in _RESOURCE_NOT_FOUND_CODES:
        return False
    if error.problem.status in {405, 501}:
        return True
    return error.problem.status == 404 and error.problem.code in _ROUTE_ABSENT_CODES


async def _snapshot_objectives(
    swarms: AsyncSwarms, transport: Transport, run_id: str
) -> RunObjectivesRead:
    """Project objectives from the run read; re-read a pending read after Core's delay.

    `objectives_read: pending` means Orchestra is still settling the run's replay history,
    not that the ledger is unavailable. The re-read stays inside the RetryPolicy attempts
    and deadline; a delay past the deadline is not slept and the PENDING read is returned.
    """
    policy = transport.retry_policy
    deadline = transport.clock() + policy.deadline_seconds
    attempt = 0
    while True:
        read = objectives_read_from_snapshot(await swarms.get(run_id))
        attempt += 1
        if read.read_status is not ObjectivesReadStatus.PENDING or attempt >= policy.attempts:
            return read
        delay = retry_delay(retry_after_ms_value(read.retry_after_ms), attempt)
        if delay is None or transport.clock() + delay >= deadline:
            return read
        await transport.sleep(delay)


def _settlement_pending(listed: RunObjectivesRead, operation_id: str) -> SwarmsAPIError:
    """The typed retryable refusal for a one-objective read whose run read stayed pending."""
    base = local_problem(
        SETTLEMENT_PENDING_CODE,
        operation_id,
        status=503,
        detail="Orchestra is still settling the run's replay history; read again later",
    )
    problem = Problem.model_validate(
        {**base.model_dump(), "retryable": True, "retry_after_ms": listed.retry_after_ms}
    )
    error = RunReplaySettlementPendingError(problem)
    error.retry_after_seconds = retry_after_seconds(retry_after_ms_value(listed.retry_after_ms))
    return error


def _epoch_unsettled(operation_id: str) -> RunReplayEpochUnsettledError:
    """The typed final refusal for a one-objective read whose run read says unsettled.

    The run read names no candidates; only Core's 422 on the objectives routes does.
    """
    base = local_problem(
        EPOCH_UNSETTLED_CODE,
        operation_id,
        status=422,
        detail="No replay epoch the current code knows reproduces this run's stored history",
    )
    return RunReplayEpochUnsettledError(
        Problem.model_validate({**base.model_dump(), "retryable": False})
    )


def _require_read(listed: RunObjectivesRead, operation_id: str) -> None:
    """Refuse a one-objective lookup over a pending, unsettled or unavailable objective list."""
    if listed.read_status is ObjectivesReadStatus.PENDING:
        raise _settlement_pending(listed, operation_id)
    if listed.read_status is ObjectivesReadStatus.UNSETTLED:
        raise _epoch_unsettled(operation_id)
    if listed.read_status is ObjectivesReadStatus.UNAVAILABLE:
        raise SwarmsAPIError(
            local_problem(
                "objectives_unavailable",
                operation_id,
                status=503,
                detail=listed.unavailable_reason or "run objectives unavailable",
            )
        )


async def _get_json(
    transport: Transport,
    operation_id: str,
    route: str,
) -> Mapping[str, JsonValue]:
    """Execute one bounded GET against a dedicated objective read route."""
    headers = transport.headers(auth=True)
    request_id = headers["X-Request-Id"]
    deadline = transport.clock() + transport.retry_policy.deadline_seconds
    response: httpx.Response | None = None
    attempt = 0
    while attempt < transport.retry_policy.attempts:
        try:
            remaining = deadline - transport.clock()
            async with asyncio.timeout(max(0, remaining)):
                response = await transport.client.request(
                    "GET",
                    transport.base_url + route,
                    follow_redirects=False,
                    headers=headers,
                    auth=transport.auth,
                    timeout=min(transport.timeout, max(0, remaining)),
                )
        except (httpx.TransportError, TimeoutError) as error:
            raise TransportFailureError(
                local_problem("transport_failed", operation_id, unknown=False),
                request_id=request_id,
            ) from error
        if response.status_code in {429, 503} and retryable_response(response):
            attempt += 1
            if attempt < transport.retry_policy.attempts:
                delay = retry_delay(
                    server_retry_after(
                        response.headers.get("Retry-After"), response_problem(response)
                    ),
                    attempt,
                )
                if delay is not None and transport.clock() + delay < deadline:
                    await transport.sleep(delay)
                    continue
        break
    assert response is not None
    if response.status_code >= 400:
        raise_for_response(response)
    try:
        decoded: JsonValue = JSON_VALUE.validate_json(response.content)
    except ValidationError as error:
        raise ResponseContractError(
            local_problem(
                "invalid_response_json",
                operation_id,
                status=response.status_code,
                detail="objective read response was not valid JSON",
            ),
            request_id=request_id,
        ) from error
    if not isinstance(decoded, dict):
        raise ResponseContractError(
            local_problem(
                "invalid_response_shape",
                operation_id,
                status=response.status_code,
                detail="objective read response must be a JSON object",
            ),
            request_id=request_id,
        )
    return decoded


async def list_objectives(
    swarms: AsyncSwarms, transport: Transport, run_id: str
) -> RunObjectivesRead:
    """Read run objectives from GET /v1/runs/{run_id}/objectives or RunSnapshot on older servers."""
    validated = require_non_empty("run_id", run_id)
    route = f"/v1/runs/{quote(validated, safe='')}/objectives"
    try:
        payload = await _get_json(transport, "listRunObjectives", route)
    except SwarmsAPIError as error:
        if not _is_route_absent(error):
            raise
        return await _snapshot_objectives(swarms, transport, validated)
    try:
        return objectives_read_from_payload(validated, payload)
    except ValidationError as error:
        raise ResponseContractError(
            local_problem(
                "invalid_response_shape",
                "listRunObjectives",
                status=502,
                upstream_status=200,
                detail=str(error),
            )
        ) from error


async def get_objective(
    swarms: AsyncSwarms, transport: Transport, run_id: str, objective_id: str
) -> ObjectiveDetail:
    """Read one objective from GET /v1/runs/{run_id}/objectives/{objective_id} or snapshot fallback."""
    validated_run = require_non_empty("run_id", run_id)
    validated_objective = require_non_empty("objective_id", objective_id)
    route = (
        f"/v1/runs/{quote(validated_run, safe='')}/objectives/{quote(validated_objective, safe='')}"
    )
    try:
        payload = await _get_json(transport, "getRunObjective", route)
    except SwarmsAPIError as error:
        if not _is_route_absent(error):
            raise
        listed = await list_objectives(swarms, transport, validated_run)
        try:
            _require_read(listed, "getRunObjective")
        except SwarmsAPIError as refusal:
            raise refusal from error
        for item in listed.objectives:
            if item.id == validated_objective:
                return item
        raise NotFoundError(
            local_problem(
                "objective_not_found",
                "getRunObjective",
                status=404,
                detail=f"objective {validated_objective} not found on run {validated_run}",
            )
        ) from error
    try:
        return objective_detail_from_payload(payload, read_source="detail_endpoint")
    except ValidationError as error:
        raise ResponseContractError(
            local_problem(
                "invalid_response_shape",
                "getRunObjective",
                status=502,
                upstream_status=200,
                detail=str(error),
            )
        ) from error


def decode_wire_list(run_id: str, wire: BaseModel) -> RunObjectivesRead:
    """Convert a validated RunObjectivesList wire record to RunObjectivesRead."""
    return objectives_read_from_payload(run_id, wire.model_dump(mode="json"))


def decode_wire_detail(wire: BaseModel) -> ObjectiveDetail:
    """Convert a validated RunObjectiveDetail wire record to ObjectiveDetail."""
    return objective_detail_from_payload(
        wire.model_dump(mode="json"), read_source="detail_endpoint"
    )


async def list_objectives_fallback(
    swarms: AsyncSwarms,
    transport: Transport,
    run_id: str,
    error: ResponseContractError | SwarmsAPIError,
) -> RunObjectivesRead:
    """Fall back to snapshot or legacy payload decoding only for route-absent or legacy shapes."""
    if isinstance(error, ResponseContractError):
        return await list_objectives(swarms, transport, run_id)
    if not _is_route_absent(error):
        raise error
    return await _snapshot_objectives(swarms, transport, require_non_empty("run_id", run_id))


async def get_objective_fallback(
    swarms: AsyncSwarms,
    transport: Transport,
    run_id: str,
    objective_id: str,
    error: ResponseContractError | SwarmsAPIError,
) -> ObjectiveDetail:
    """Fall back to snapshot or legacy payload decoding only for route-absent or legacy shapes."""
    if isinstance(error, ResponseContractError):
        return await get_objective(swarms, transport, run_id, objective_id)
    if not _is_route_absent(error):
        raise error
    validated_run = require_non_empty("run_id", run_id)
    validated_objective = require_non_empty("objective_id", objective_id)
    listed = await list_objectives(swarms, transport, validated_run)
    try:
        _require_read(listed, "getRunObjective")
    except SwarmsAPIError as refusal:
        raise refusal from error
    for item in listed.objectives:
        if item.id == validated_objective:
            return item
    raise NotFoundError(
        local_problem(
            "objective_not_found",
            "getRunObjective",
            status=404,
            detail=f"objective {validated_objective} not found on run {validated_run}",
        )
    ) from error


async def get_objective_answer(
    swarms: AsyncSwarms, transport: Transport, run_id: str, objective_id: str
) -> ObjectiveAnswerExport:
    """Resolve one objective's answer export state and pinned answer payload when available."""
    validated_run = require_non_empty("run_id", run_id)
    validated_objective = require_non_empty("objective_id", objective_id)
    detail = await get_objective(swarms, transport, validated_run, validated_objective)
    export = answer_export_from_objective(detail)

    if export.answer is not None:
        return export

    output_id = export.output_id
    digest_sha256 = export.digest_sha256
    if output_id is not None and digest_sha256 is not None:
        resolved = export
        if resolved.revision_id is None:
            try:
                out_meta = await swarms.output(validated_run, output_id)
            except NotFoundError:
                out_meta = None
            if out_meta is not None:
                ref = out_meta.reference or {}
                ref_digest = ref.get("digest_sha256")
                if ref_digest is not None and ref_digest != "" and ref_digest != digest_sha256:
                    raise ResponseContractError(
                        local_problem(
                            "objective_answer_digest_mismatch",
                            "getRunObjectiveAnswer",
                            status=502,
                            upstream_status=200,
                            detail="exported answer output digest does not match objective record",
                        )
                    )
                rev_id = ref.get("revision_id")
                resolved = ObjectiveAnswerExport(
                    objective_id=resolved.objective_id,
                    state=resolved.state,
                    definition_revision=resolved.definition_revision,
                    answer_revision=resolved.answer_revision,
                    artifact_id=resolved.artifact_id,
                    output_id=output_id,
                    revision_id=rev_id if isinstance(rev_id, str) and rev_id != "" else None,
                    digest_sha256=digest_sha256,
                    filename=out_meta.filename or resolved.filename,
                    by=resolved.by,
                    sources=list(resolved.sources),
                    answer=resolved.answer,
                    answer_text=resolved.answer_text,
                    reason=resolved.reason,
                )
        if resolved.revision_id is not None:
            raw_bytes = await swarms.output_content(
                validated_run,
                output_id,
                revision_id=resolved.revision_id,
                digest_sha256=digest_sha256,
            )
            return _enrich_export_from_bytes(detail, resolved, raw_bytes)
        return resolved

    if detail.read_source == "run_snapshot":
        try:
            result = await swarms.result(validated_run)
        except ConflictError:
            result = None
        if (
            result is not None
            and result.objective_answer is not None
            and result.objective_answer.objective_id == validated_objective
        ):
            ans = result.objective_answer
            out = result.answer_output
            ref = out.reference if out is not None and out.reference is not None else {}
            state = _export_state_for_revision(detail.definition_revision, ans.definition_revision)
            return ObjectiveAnswerExport(
                objective_id=validated_objective,
                state=state,
                definition_revision=ans.definition_revision,
                answer_revision=ans.answer.revision,
                output_id=out.output_id if out is not None else None,
                revision_id=ref.get("revision_id"),
                digest_sha256=ref.get("digest_sha256"),
                filename=out.filename if out is not None else None,
                answer=ans,
                answer_text=ans.answer.text,
            )
    return export


def _export_state_for_revision(
    current_revision: int | None, answer_revision: int | None
) -> ObjectiveAnswerExportState:
    if (
        current_revision is not None
        and answer_revision is not None
        and answer_revision != current_revision
    ):
        return ObjectiveAnswerExportState.SUPERSEDED
    return ObjectiveAnswerExportState.AVAILABLE


def _enrich_export_from_bytes(
    detail: ObjectiveDetail,
    export: ObjectiveAnswerExport,
    raw_bytes: bytes,
) -> ObjectiveAnswerExport:
    try:
        decoded = ObjectiveAnswer.model_validate_json(raw_bytes, strict=True)
    except ValidationError as error:
        raise ResponseContractError(
            local_problem(
                "invalid_objective_answer",
                "getRunObjectiveAnswer",
                status=502,
                upstream_status=200,
                detail=str(error),
            )
        ) from error
    if decoded.objective_id != detail.id:
        raise ResponseContractError(
            local_problem(
                "objective_answer_mismatch",
                "getRunObjectiveAnswer",
                status=502,
                upstream_status=200,
                detail=f"answer output targeted {decoded.objective_id}, expected {detail.id}",
            )
        )
    state = (
        ObjectiveAnswerExportState.SUPERSEDED
        if export.state is ObjectiveAnswerExportState.SUPERSEDED
        else _export_state_for_revision(detail.definition_revision, decoded.definition_revision)
    )
    return ObjectiveAnswerExport(
        objective_id=detail.id,
        state=state,
        definition_revision=decoded.definition_revision
        if decoded.definition_revision is not None
        else export.definition_revision,
        answer_revision=decoded.answer.revision
        if decoded.answer.revision is not None
        else export.answer_revision,
        artifact_id=export.artifact_id,
        output_id=export.output_id,
        revision_id=export.revision_id,
        digest_sha256=export.digest_sha256,
        filename=export.filename,
        by=export.by or decoded.answer.by,
        sources=list(export.sources),
        answer=decoded,
        answer_text=decoded.answer.text,
        reason=export.reason,
    )

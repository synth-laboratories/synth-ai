"""Map validated MCP input to public SDK calls. See docs/protocols.md.

The JSON mapping exists only at this serialization boundary. Each operation
parses its contract body before invoking a typed SDK method.
"""

from collections.abc import Mapping

from pydantic import BaseModel, JsonValue, TypeAdapter

from synth_ai._generated.models import (
    LaunchRequest,
    PromoRedeemRequest,
    RunApprovalCreateRequest,
    RunApprovalDecisionRequest,
    RunLabelsRequest,
    RunLimitUpdate,
    RunQuestionCancelRequest,
    RunQuestionReplyRequest,
    SendRunMessage,
    UploadFileRequest,
)
from synth_ai._limits import SERVER_WAIT_SECONDS_DEFAULT
from synth_ai._requests import DomicileRequirement
from synth_ai.aclient import AsyncSynthClient

from ._arguments import optional, page_limit, required, validate_with
from .resource_dispatch import dispatch_resource

__all__ = ["dispatch"]


async def dispatch(
    client: AsyncSynthClient, operation: str, arguments: Mapping[str, JsonValue]
) -> BaseModel | None:
    match operation:
        case "redeemPromo":
            body = required(arguments, "body", PromoRedeemRequest)
            return await client.account.redeem_promo(
                body.code, idempotency_key=required(arguments, "idempotency_key", str)
            )
        case "getAccount":
            return await client.account.get()
        case "getBalance":
            return await client.billing.balance()
        case "getBillingOverview":
            return await client.billing.overview()
        case "listRuns":
            return await client.swarms.list(
                limit=page_limit(arguments),
                cursor=optional(arguments, "cursor", str),
                state=optional(arguments, "state", str),
                created_after=optional(arguments, "created_after", str),
            )
        case "createRun":
            return await client.swarms.launch_request(
                required(arguments, "body", LaunchRequest),
                idempotency_key=optional(arguments, "idempotency_key", str),
            )
        case "preflightRun":
            return await client.swarms.preflight_request(
                required(arguments, "body", LaunchRequest),
            )
        case "listRunObjectives":
            return await client.swarms.list_objectives(required(arguments, "run_id", str))
        case "getRunObjective":
            return await client.swarms.get_objective(
                required(arguments, "run_id", str),
                required(arguments, "objective_id", str),
            )
        case "listRunApprovals":
            return await client.swarms.approvals(
                required(arguments, "run_id", str),
                status=optional(arguments, "status", str),
                cursor=optional(arguments, "cursor", str),
                limit=page_limit(arguments),
            )
        case "createRunApproval":
            return await client.swarms.interactions.create_approval(
                required(arguments, "run_id", str),
                required(arguments, "body", RunApprovalCreateRequest),
                idempotency_key=optional(arguments, "idempotency_key", str),
            )
        case "decideRunApproval":
            return await client.swarms.decide_approval(
                required(arguments, "run_id", str),
                required(arguments, "approval_id", str),
                required(arguments, "body", RunApprovalDecisionRequest),
                idempotency_key=optional(arguments, "idempotency_key", str),
            )
        case "listRunQuestions":
            return await client.swarms.interactions.questions(
                required(arguments, "run_id", str),
                status=optional(arguments, "status", str),
                cursor=optional(arguments, "cursor", str),
                limit=page_limit(arguments),
            )
        case "replyRunQuestion":
            return await client.swarms.interactions.reply_question(
                required(arguments, "run_id", str),
                required(arguments, "question_id", str),
                required(arguments, "body", RunQuestionReplyRequest),
                idempotency_key=optional(arguments, "idempotency_key", str),
            )
        case "cancelRunQuestion":
            return await client.swarms.interactions.cancel_question(
                required(arguments, "run_id", str),
                required(arguments, "question_id", str),
                required(arguments, "body", RunQuestionCancelRequest),
                idempotency_key=optional(arguments, "idempotency_key", str),
            )
        case "getRun":
            return await client.swarms.get(required(arguments, "run_id", str))
        case "sendRunMessage":
            body = required(arguments, "body", SendRunMessage)
            return await client.swarms.send_message(
                required(arguments, "run_id", str),
                body.text,
                kind=body.kind,
                idempotency_key=required(arguments, "idempotency_key", str),
            )
        case "listRunMessages":
            return await client.swarms.messages(
                required(arguments, "run_id", str),
                cursor=optional(arguments, "cursor", str),
                limit=page_limit(arguments),
            )
        case "getRunMessage":
            return await client.swarms.message(
                required(arguments, "run_id", str),
                required(arguments, "message_id", str),
            )
        case "waitRun":
            return await client.swarms.wait_update(
                required(arguments, "run_id", str),
                timeout_seconds=required(arguments, "timeout_seconds", int)
                if "timeout_seconds" in arguments
                else SERVER_WAIT_SECONDS_DEFAULT,
            )
        case "cancelRun":
            return await client.swarms.cancel(
                required(arguments, "run_id", str),
                idempotency_key=optional(arguments, "idempotency_key", str),
            )
        case "pauseRun":
            return await client.swarms.pause(
                required(arguments, "run_id", str),
                idempotency_key=optional(arguments, "idempotency_key", str),
            )
        case "resumeRun":
            return await client.swarms.resume(
                required(arguments, "run_id", str),
                idempotency_key=optional(arguments, "idempotency_key", str),
            )
        case "listRunEvents":
            return await client.swarms.events(
                required(arguments, "run_id", str),
                cursor=optional(arguments, "cursor", str),
                limit=page_limit(arguments),
            )
        case "listRunTasks":
            return await client.swarms.tasks(
                required(arguments, "run_id", str),
                cursor=optional(arguments, "cursor", str),
                limit=page_limit(arguments),
            )
        case "getRunSandboxes":
            return await client.swarms.sandboxes(
                required(arguments, "run_id", str),
                resource_after=optional(arguments, "resource_after", str),
            )
        case "listRunServices":
            return await client.swarms.services(
                required(arguments, "run_id", str),
                resource_after=optional(arguments, "resource_after", str),
                limit=page_limit(arguments),
            )
        case "listRunTrialComparisons":
            return await client.swarms.trial_comparisons(
                required(arguments, "run_id", str),
                resource_after=optional(arguments, "resource_after", str),
                limit=page_limit(arguments),
            )
        case "getRunReport":
            return await client.swarms.report(required(arguments, "run_id", str))
        case "getRunAllocation":
            return await client.swarms.allocation(required(arguments, "run_id", str))
        case "listRunOutputs":
            return await client.swarms.outputs(
                required(arguments, "run_id", str),
                cursor=optional(arguments, "cursor", str),
                limit=page_limit(arguments),
            )
        case "getRunOutput":
            return await client.swarms.output(
                required(arguments, "run_id", str),
                required(arguments, "output_id", str),
            )
        case "getRunOutputContent":
            return await client.swarms.output_inline(
                required(arguments, "run_id", str),
                required(arguments, "output_id", str),
                revision_id=required(arguments, "revision_id", str),
                digest_sha256=required(arguments, "digest_sha256", str),
            )
        case "getRunResult":
            return await client.swarms.result(required(arguments, "run_id", str))
        case "getLaunchChoices":
            return await client.swarms.launch_choices(
                profile=optional(arguments, "profile", str),
                domicile_requirement=validate_with(
                    TypeAdapter(DomicileRequirement | None),
                    arguments.get("domicile_requirement"),
                ),
                parallel_workers=optional(arguments, "parallel_workers", int),
                wall_time_seconds=optional(arguments, "wall_time_seconds", int),
                budget=optional(arguments, "maximum_charge", str),
            )
        case "listFamilies":
            return await client.swarms.families()
        case "listProfiles":
            return await client.swarms.profiles(
                research_task=optional(arguments, "research_task", str),
            )
        case "listUsageRecords":
            return await client.account.usage_records(
                run_id=optional(arguments, "run_id", str),
                since=optional(arguments, "since", str),
                until=optional(arguments, "until", str),
                cursor=optional(arguments, "cursor", str),
                limit=page_limit(arguments),
            )
        case "uploadFile":
            upload = required(arguments, "body", UploadFileRequest)
            return await client.swarms.upload_text(
                upload.content,
                name=upload.name,
                media_type=upload.media_type,
                idempotency_key=optional(arguments, "idempotency_key", str),
            )
        case "updateRunLabels":
            labels = required(arguments, "body", RunLabelsRequest)
            return await client.swarms.update_labels(
                required(arguments, "run_id", str),
                labels.labels,
                expected_revision=labels.expected_revision,
            )
        case "getRunLimits":
            return await client.swarms.limits(required(arguments, "run_id", str))
        case "updateRunLimits":
            return await client.swarms.update_limits_request(
                required(arguments, "run_id", str),
                required(arguments, "body", RunLimitUpdate),
                idempotency_key=optional(arguments, "idempotency_key", str),
            )
        case _:
            return await dispatch_resource(client, operation, arguments)

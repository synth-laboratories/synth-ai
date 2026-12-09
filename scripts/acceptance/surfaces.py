"""One public operation through SDK, CLI subprocess or MCP; the outcome stays typed.

See SYN-5695. A surface runs an OpenAPI operationId with explicit path, query,
body and idempotency key, and returns an `Outcome`. Refusals keep the public
Problem (minus per-request `instance`) so journeys can compare them exactly.
Untyped refusals, such as a raw pydantic error, are recorded as untyped.
Credentials stay in the client or child environment, never argv or receipts.
"""

from __future__ import annotations

# ruff: noqa: UP045 -- Explicit Optional at acceptance contract boundaries.
import errno
import hashlib
import json
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Protocol, cast

from pydantic import BaseModel, JsonValue, ValidationError

from synth_ai import ArtifactoryHypothesis, SynthClient
from synth_ai._generated.models import (
    CreateRegistryCredentialRequest,
    CreateSandboxVolumeRequest,
    CreateSandboxVolumeSnapshotRequest,
    RunApprovalCreateRequest,
    RunApprovalDecisionRequest,
    RunQuestionCancelRequest,
    RunQuestionReplyRequest,
    SandboxVolumeKind,
)
from synth_ai.errors import SwarmsAPIError, SynthError
from synth_ai.mcp.index_tools import INDEX_TOOLS
from synth_ai.models import MessageKind, Money, OptimizerRequest, RunLimitUpdate

from ._surface_cli import (
    CLI_ARGV,
    body_file,
    continuation_parent,
    launch_argv,
    limits_argv,
    obj,
    run_id,
    text,
    text_file,
)
from .mcp_driver import HostedFailure, ToolCaller

if TYPE_CHECKING:
    from synth_ai._generated.models import CheckoutRequestPackId, MintApiKeyRequestPurpose, Scope

__all__ = [
    "CLI_ARGV",
    "CLI_ARGV_TOO_LONG",
    "SDK_CALLS",
    "CLISurface",
    "Call",
    "MCPSurface",
    "Outcome",
    "SDKSurface",
    "Surface",
    "SurfaceName",
    "body_file",
    "launch_argv",
    "limits_argv",
    "text_file",
]

ROOT = Path(__file__).parents[2]
CLI_SECONDS = 120
CLI_ARGV_TOO_LONG = "cli_argv_too_long"
# Problem members that identify one request rather than the refusal itself.
PER_REQUEST = frozenset({"instance", "request_id", "trace_id"})


class SurfaceName(StrEnum):
    SDK = "sdk"
    CLI = "cli"
    MCP_STDIO = "mcp_stdio"
    MCP_HOSTED = "mcp_hosted"


@dataclass(frozen=True, slots=True)
class Call:
    operation: str
    path: Mapping[str, str] = field(default_factory=dict)
    query: Mapping[str, JsonValue] = field(default_factory=dict)
    body: Optional[Mapping[str, JsonValue]] = None
    idempotency_key: Optional[str] = None


@dataclass(frozen=True, slots=True)
class Outcome:
    """`accepted` or a refusal; a refusal is typed only when it carries a code."""

    operation: str
    accepted: bool
    value: JsonValue = None
    status: Optional[int] = None
    code: Optional[str] = None
    retry_after: Optional[int] = None
    retryable: Optional[bool] = None
    problem: Optional[Mapping[str, JsonValue]] = None
    cause: str = ""
    # A local refusal's one-line message; a server refusal carries it in `problem`.
    detail: Optional[str] = None

    @property
    def typed(self) -> bool:
        return not self.accepted and self.code is not None

    def evidence(self) -> dict[str, JsonValue]:
        # Response bodies stay out of receipts except a refusal's own Problem.
        cell: dict[str, JsonValue] = {
            "operation": self.operation,
            "accepted": self.accepted,
            "status": self.status,
            "code": self.code,
            "retry_after": self.retry_after,
            "retryable": self.retryable,
            "typed": self.typed,
            "cause": self.cause,
        }
        if not self.accepted:
            # The J-refusals reducer compares these with the error guide (SYN-5666).
            problem = self.problem or {}
            cell["detail"] = self.detail if self.detail is not None else text(problem, "detail")
            link = text(problem, "type")
            cell["guide"] = link if link is not None and link != "about:blank" else None
        return cell


def comparable(problem: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    return {key: value for key, value in problem.items() if key not in PER_REQUEST}


def integer(body: Mapping[str, JsonValue], name: str) -> Optional[int]:
    value = body.get(name)
    return value if isinstance(value, int) else None


def accepted(operation: str, value: object) -> Outcome:
    if isinstance(value, BaseModel):
        # Match CLI and MCP for message wire shapes where inapplicable fields
        # must be absent, including decision_step and disposition on posted replies.
        if operation in {"sendRunMessage", "listRunMessages", "getRunMessage"}:
            return Outcome(operation, True, value.model_dump(mode="json", exclude_unset=True))
        return Outcome(operation, True, value.model_dump(mode="json"))
    return Outcome(operation, True, None if value is None else str(value))


def refused_problem(
    operation: str, problem: Mapping[str, JsonValue], *, retry_after: Optional[int]
) -> Outcome:
    status = problem.get("status")
    code = problem.get("code")
    retryable = problem.get("retryable")
    return Outcome(
        operation,
        False,
        status=status if isinstance(status, int) else None,
        code=code if isinstance(code, str) else None,
        retry_after=retry_after,
        retryable=retryable if isinstance(retryable, bool) else None,
        problem=comparable(problem),
    )


class Surface(Protocol):
    name: SurfaceName

    def call(self, call: Call) -> Outcome: ...


def launch(client: SynthClient, call: Call) -> object:
    # The public keyword launch, as a customer writes it. Contract-invalid input
    # reaches the SDK's own validation exactly as a customer's would.
    body = dict(call.body or {})
    limits = obj(body.get("limits"))
    charge = obj(limits.get("maximum_charge"))
    # Unvalidated on purpose: the SDK's own launch validation must judge it.
    optimizer = cast("Optional[OptimizerRequest]", body.get("optimizer"))
    return client.swarms.launch(
        str(body.get("message")),
        budget=str(charge.get("amount")),
        wall_time_seconds=integer(limits, "wall_time_seconds"),
        optimizer=optimizer,
        profile=text(body, "profile"),
        continue_from=continuation_parent(call),
        idempotency_key=call.idempotency_key,
    )


def update_limits(client: SynthClient, call: Call) -> object:
    request = RunLimitUpdate.model_validate(call.body)
    return client.swarms.update_limits_request(
        run_id(call), request, idempotency_key=call.idempotency_key
    )


def checkout(client: SynthClient, call: Call) -> object:
    body = dict(call.body or {})
    credit = body.get("credit")
    return client.billing.checkout(
        plan_id=text(body, "plan_id"),
        pack_id=cast("Optional[CheckoutRequestPackId]", text(body, "pack_id")),
        credit=None if credit is None else Money.model_validate(credit),
        idempotency_key=call.idempotency_key,
    )


def mint(client: SynthClient, call: Call) -> object:
    body = dict(call.body or {})
    return client.account.api_keys.mint(
        purpose=cast("Optional[MintApiKeyRequestPurpose]", text(body, "purpose")),
        name=text(body, "name"),
        scopes=cast("Optional[list[Scope]]", body.get("scopes")),
        expires_at=text(body, "expires_at"),
        request_id=text(body, "request_id"),
        idempotency_key=call.idempotency_key,
    )


SdkCall = Callable[[SynthClient, Call], object]


def event_page(client: SynthClient, call: Call) -> object:
    cursor = call.query.get("cursor")
    limit = call.query.get("limit", 20)
    if cursor is not None and not isinstance(cursor, str):
        raise ValueError("event_cursor_invalid")
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 100:
        raise ValueError("event_limit_invalid")
    return client.swarms.events(run_id(call), cursor=cursor, limit=limit)


def send_message(client: SynthClient, call: Call) -> object:
    body = call.body
    kind = text(body, "kind") if body is not None else None
    message_text = text(body, "text") if body is not None else None
    if kind is None or message_text is None or call.idempotency_key is None:
        raise ValueError("message_request_invalid")
    return client.swarms.send_message(
        run_id(call),
        message_text,
        kind=MessageKind(kind),
        idempotency_key=call.idempotency_key,
    )


def message_page(client: SynthClient, call: Call) -> object:
    cursor = call.query.get("cursor")
    limit = call.query.get("limit", 20)
    if cursor is not None and not isinstance(cursor, str):
        raise ValueError("message_cursor_invalid")
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("message_limit_invalid")
    return client.swarms.messages(run_id(call), cursor=cursor, limit=limit)


def update_key(client: SynthClient, call: Call) -> object:
    body = dict(call.body or {})
    return client.account.api_keys.update_grants(
        call.path["key_id"],
        scopes=cast("list[Scope]", body["scopes"]),
        expected_version=cast("int", body["expected_version"]),
    )


def update_labels(client: SynthClient, call: Call) -> object:
    body = dict(call.body or {})
    return client.swarms.update_labels(
        run_id(call),
        labels=cast("dict[str, str]", body["labels"]),
        expected_revision=cast("int", body["expected_revision"]),
    )


def output_content(client: SynthClient, call: Call) -> str:
    content = client.swarms.output_content(
        run_id(call),
        call.path["output_id"],
        revision_id=cast("str", call.query["revision_id"]),
        digest_sha256=cast("str", call.query["digest_sha256"]),
    )
    return hashlib.sha256(content).hexdigest()


def _create_registry_credential(client: SynthClient, call: Call) -> object:
    body = CreateRegistryCredentialRequest.model_validate(
        call.body
        or {
            "name": "probe-cred",
            "purpose": "registry_pull",
            "auth_scheme": "oci_basic",
            "secret_payload": {"REGISTRY_USERNAME": "probe", "REGISTRY_PASSWORD": "secret"},
        }
    )
    return client.registry_credentials.create(
        body.name,
        body.purpose,
        body.auth_scheme,
        body.secret_payload,
        allowed_hosts=body.allowed_hosts,
        allowed_repo_prefix=body.allowed_repo_prefix,
        operation_id=body.operation_id,
        idempotency_key=call.idempotency_key,
    )


def _create_sandbox_volume(client: SynthClient, call: Call) -> object:
    body = CreateSandboxVolumeRequest.model_validate(call.body or {"name": "probe-volume"})
    return client.volumes.create(
        body.name,
        kind=body.kind if body.kind is not None else SandboxVolumeKind.PERSISTENT,
        run_id=body.run_id,
        quota_bytes=body.quota_bytes,
        lifecycle_class=body.lifecycle_class,
        authorized_writers=body.authorized_writers,
        bucket_name=body.bucket_name,
        bucket_endpoint_url=body.bucket_endpoint_url,
        bucket_key_prefix=body.bucket_key_prefix,
        bucket_credential_id=body.bucket_credential_id,
        oidc_auth_role_arn=body.oidc_auth_role_arn,
        expires_at=body.expires_at,
        operation_id=body.operation_id,
        idempotency_key=call.idempotency_key,
    )


def _create_sandbox_volume_snapshot(client: SynthClient, call: Call) -> object:
    body = CreateSandboxVolumeSnapshotRequest.model_validate(call.body or {})
    return client.volumes.snapshot(
        call.path["volume_id"],
        name=body.name,
        expected_revision=body.expected_revision,
        require_digest=body.require_digest,
        share_scope=body.share_scope,
        files=body.files,
        operation_id=body.operation_id,
        idempotency_key=call.idempotency_key,
    )


# Public SDK methods only. An operation absent here is uncovered for the SDK.
SDK_CALLS: Mapping[str, SdkCall] = {
    "getAccount": lambda c, a: c.account.get(),
    "getBalance": lambda c, a: c.billing.balance(),
    "listStatements": lambda c, a: c.billing.statements(),
    "listBillingHistory": lambda c, a: c.billing.history(
        cursor=cast("Optional[str]", a.query.get("cursor")),
        limit=cast("int", a.query.get("limit", 20)),
        since=cast("Optional[str]", a.query.get("since")),
        until=cast("Optional[str]", a.query.get("until")),
    ),
    "createCheckout": checkout,
    "getCheckout": lambda c, a: c.billing.checkout_status(a.path["id"]),
    "cancelSubscription": lambda c, a: c.billing.cancel_subscription(
        idempotency_key=a.idempotency_key
    ),
    "createRun": launch,
    "getRun": lambda c, a: c.swarms.get(run_id(a)),
    "getRunLimits": lambda c, a: c.swarms.limits(run_id(a)),
    "updateRunLimits": update_limits,
    "pauseRun": lambda c, a: c.swarms.pause(run_id(a), idempotency_key=a.idempotency_key),
    "resumeRun": lambda c, a: c.swarms.resume(run_id(a), idempotency_key=a.idempotency_key),
    "cancelRun": lambda c, a: c.swarms.cancel(run_id(a), idempotency_key=a.idempotency_key),
    "getRunReport": lambda c, a: c.swarms.report(run_id(a)),
    "getRunResult": lambda c, a: c.swarms.result(run_id(a)),
    "listRunOutputs": lambda c, a: c.swarms.outputs(run_id(a)),
    "getRunOutput": lambda c, a: c.swarms.output(run_id(a), a.path["output_id"]),
    "getRunOutputContent": output_content,
    "waitRun": lambda c, a: c.swarms.wait_update(run_id(a), timeout_seconds=1),
    "updateRunLabels": update_labels,
    "getUpload": lambda c, a: c.swarms.upload(a.path["upload_id"]),
    "finalizeUpload": lambda c, a: c.swarms.finalize_upload(
        a.path["upload_id"], idempotency_key=a.idempotency_key
    ),
    "getRunAllocation": lambda c, a: c.swarms.allocation(run_id(a)),
    "listRunObjectives": lambda c, a: c.swarms.list_objectives(run_id(a)),
    "getRunObjective": lambda c, a: c.swarms.get_objective(run_id(a), a.path["objective_id"]),
    "listRunApprovals": lambda c, a: c.swarms.approvals(
        run_id(a),
        status=cast("Optional[str]", a.query.get("status")),
        cursor=cast("Optional[str]", a.query.get("cursor")),
        limit=cast("int", a.query.get("limit", 20)),
    ),
    "createRunApproval": lambda c, a: c.swarms.interactions.create_approval(
        run_id(a),
        RunApprovalCreateRequest.model_validate(
            a.body
            or {
                "approval_id": "apr_probe_1",
                "action_kind": "tool_call",
                "summary": "probe",
                "timeout_ms": 60000,
            }
        ),
        idempotency_key=a.idempotency_key,
    ),
    "decideRunApproval": lambda c, a: c.swarms.decide_approval(
        run_id(a),
        a.path["approval_id"],
        RunApprovalDecisionRequest.model_validate(a.body or {"decision": "reject"}),
        idempotency_key=a.idempotency_key,
    ),
    "listRunQuestions": lambda c, a: c.swarms.interactions.questions(
        run_id(a),
        status=cast("Optional[str]", a.query.get("status")),
        cursor=cast("Optional[str]", a.query.get("cursor")),
        limit=cast("int", a.query.get("limit", 20)),
    ),
    "replyRunQuestion": lambda c, a: c.swarms.interactions.reply_question(
        run_id(a),
        a.path["question_id"],
        RunQuestionReplyRequest.model_validate(a.body or {"text": "probe"}),
        idempotency_key=a.idempotency_key,
    ),
    "cancelRunQuestion": lambda c, a: c.swarms.interactions.cancel_question(
        run_id(a),
        a.path["question_id"],
        RunQuestionCancelRequest.model_validate(a.body or {"cause": "probe"}),
        idempotency_key=a.idempotency_key,
    ),
    "getRunConfiguration": lambda c, a: c.swarms.configuration(run_id(a)),
    "getRunProgram": lambda c, a: c.swarms.program(run_id(a)),
    "getRunSandboxes": lambda c, a: c.swarms.sandboxes(
        run_id(a), resource_after=cast("Optional[str]", a.query.get("resource_after"))
    ),
    "listRunServices": lambda c, a: c.swarms.services(
        run_id(a),
        resource_after=cast("Optional[str]", a.query.get("resource_after")),
        limit=cast("int", a.query.get("limit", 20)),
    ),
    "listRunTrialComparisons": lambda c, a: c.swarms.trial_comparisons(
        run_id(a),
        resource_after=cast("Optional[str]", a.query.get("resource_after")),
        limit=cast("int", a.query.get("limit", 20)),
    ),
    "listRunTasks": lambda c, a: c.swarms.tasks(run_id(a)),
    "listRunEvents": event_page,
    "sendRunMessage": send_message,
    "listRunMessages": message_page,
    "getRunMessage": lambda c, a: c.swarms.message(run_id(a), a.path["message_id"]),
    "getFile": lambda c, a: c.swarms.file(a.path["file_id"]),
    "getUsageExport": lambda c, a: c.account.usage_export(a.path["export_id"]),
    "withdrawPlanRequest": lambda c, a: c.account.withdraw_plan_request(a.path["request_id"]),
    "revokeOAuthGrant": lambda c, a: c.account.revoke_oauth_grant(a.path["grant_id"]),
    "createApiKey": mint,
    "updateApiKey": update_key,
    "rotateApiKey": lambda c, a: c.account.api_keys.rotate(
        a.path["key_id"], idempotency_key=a.idempotency_key
    ),
    "revokeApiKey": lambda c, a: c.account.api_keys.revoke(a.path["key_id"]),
    "getRunReview": lambda c, a: c.swarms.review(run_id(a)),
    "getArtifact": lambda c, a: c.artifacts.get_artifact(a.path["artifact_id"]),
    "getArtifactLifecycle": lambda c, a: c.artifacts.get_artifact_lifecycle(a.path["artifact_id"]),
    "setArtifactLifecycle": lambda c, a: c.artifacts.set_artifact_lifecycle(
        a.path["artifact_id"],
        revision_id=str((a.body or {}).get("revision_id", "rev_probe")),
        expected_generation=int(cast("int", (a.body or {}).get("expected_generation", 0))),
        archived=bool((a.body or {}).get("archived", True)),
        idempotency_key=a.idempotency_key,
    ),
    "diffArtifact": lambda c, a: c.artifacts.diff_artifact(
        a.path["artifact_id"],
        from_revision=cast("Optional[int]", a.query.get("from_revision")),
        to_revision=cast("Optional[int]", a.query.get("to_revision")),
    ),
    "updateArtifact": lambda c, a: c.artifacts.update_artifact(
        a.path["artifact_id"],
        str((a.body or {}).get("content", "")),
        str((a.body or {}).get("summary", "")),
        idempotency_key=a.idempotency_key,
    ),
    "getArtifactContent": lambda c, a: c.artifacts.get_artifact_content(
        a.path["artifact_id"],
        revision_id=cast("Optional[str]", a.query.get("revision_id")),
        digest_sha256=cast("Optional[str]", a.query.get("digest_sha256")),
    ),
    "shareArtifact": lambda c, a: c.artifacts.share_artifact(
        a.path["artifact_id"],
        scope=str((a.body or {}).get("scope", "org")),
        idempotency_key=a.idempotency_key,
    ),
    "revokeArtifactShare": lambda c, a: c.artifacts.revoke_artifact_share(a.path["artifact_id"]),
    "listNotebookArtifacts": lambda c, a: c.artifacts.list_artifacts(
        a.path["notebook_id"], run_id=cast("Optional[str]", a.query.get("run_id"))
    ),
    "createExperiment": lambda c, a: c.experiments.create_experiment(
        a.path["notebook_id"],
        str((a.body or {}).get("run_id", "")),
        str((a.body or {}).get("title", "")),
        str((a.body or {}).get("specification", "")),
        cast("Sequence[str]", (a.body or {}).get("arms") or ["baseline"]),
        idempotency_key=a.idempotency_key,
    ),
    "listNotebookExperiments": lambda c, a: c.experiments.list_experiments(
        a.path["notebook_id"], run_id=cast("Optional[str]", a.query.get("run_id"))
    ),
    "getExperiment": lambda c, a: c.experiments.get_experiment(a.path["experiment_id"]),
    "reviseExperiment": lambda c, a: c.experiments.revise_experiment(
        a.path["experiment_id"],
        title=cast("Optional[str]", (a.body or {}).get("title")),
        specification=cast("Optional[str]", (a.body or {}).get("specification")),
        hypothesis=cast("Optional[str]", (a.body or {}).get("hypothesis")),
        stopping_criteria=cast("Optional[str]", (a.body or {}).get("stopping_criteria")),
        idempotency_key=a.idempotency_key,
    ),
    "initResearchLog": lambda c, a: c.research_logs.create_log(
        a.path["notebook_id"],
        title=str((a.body or {}).get("title", "")),
        summary=cast("Optional[str]", (a.body or {}).get("summary")),
        idempotency_key=a.idempotency_key,
    ),
    "appendResearchLogEntry": lambda c, a: c.research_logs.append_entry(
        a.path["notebook_id"],
        str((a.body or {}).get("category", "observation")),
        str((a.body or {}).get("text", "")),
        run_id=cast("Optional[str]", (a.body or {}).get("run_id")),
        idempotency_key=a.idempotency_key,
    ),
    "searchResearchLog": lambda c, a: c.research_logs.search_entries(
        a.path["notebook_id"],
        query=cast("Optional[str]", a.query.get("query")),
        category=cast("Optional[str]", a.query.get("category")),
        run_id=cast("Optional[str]", a.query.get("run_id")),
    ),
    "correctResearchLogEntry": lambda c, a: c.research_logs.correct_entry(
        a.path["notebook_id"],
        a.path["entry_id"],
        str((a.body or {}).get("text", "")),
        idempotency_key=a.idempotency_key,
    ),
    "listNotebooks": lambda c, a: c.notebooks.list_notebooks(
        cursor=cast("Optional[str]", a.query.get("cursor"))
    ),
    "createArtifactoryRecord": lambda c, a: c.artifactory.create_record(
        a.path["notebook_id"],
        str((a.body or {}).get("title", "probe")),
        ArtifactoryHypothesis.model_validate(
            (a.body or {}).get("hypothesis") or {"statement": "Tenant-isolation probe."}
        ),
        idempotency_key=a.idempotency_key,
    ),
    "listArtifactoryRecords": lambda c, a: c.artifactory.list_records(
        a.path["notebook_id"], run_id=cast("Optional[str]", a.query.get("run_id"))
    ),
    "resolveEffectivePreference": lambda c, a: c.artifactory.resolve_preference(
        a.path["notebook_id"], run_id=cast("Optional[str]", a.query.get("run_id"))
    ),
    "getArtifactoryRecord": lambda c, a: c.artifactory.get_record(a.path["record_id"]),
    "reviseArtifactoryRecord": lambda c, a: c.artifactory.revise_record(
        a.path["record_id"],
        summary=str((a.body or {}).get("summary", "Tenant-isolation probe.")),
        idempotency_key=a.idempotency_key,
    ),
    "exportResearchLog": lambda c, a: c.research_logs.export_log(
        a.path["notebook_id"],
        run_id=cast("Optional[str]", a.query.get("run_id")),
        fmt=str(a.query.get("format") or "markdown"),
    ),
    "createRegistryCredential": lambda c, a: _create_registry_credential(c, a),
    "listRegistryCredentials": lambda c, a: c.registry_credentials.list(
        purpose=cast("Optional[str]", a.query.get("purpose")),
        limit=cast("int", a.query.get("limit", 20)),
        cursor=cast("Optional[str]", a.query.get("cursor")),
    ),
    "revokeRegistryCredential": lambda c, a: c.registry_credentials.delete(a.path["credential_id"]),
    "createSandboxImage": lambda c, a: c.images.create_raw(
        dict(a.body or {}), idempotency_key=a.idempotency_key
    ),
    "listSandboxImages": lambda c, a: c.images.list(
        status=cast("Optional[str]", a.query.get("status")),
        limit=cast("int", a.query.get("limit", 20)),
        cursor=cast("Optional[str]", a.query.get("cursor")),
    ),
    "getSandboxImage": lambda c, a: c.images.get(a.path["image_id"]),
    "deleteSandboxImage": lambda c, a: c.images.delete(a.path["image_id"]),
    "createSandboxVolume": lambda c, a: _create_sandbox_volume(c, a),
    "listSandboxVolumes": lambda c, a: c.volumes.list(
        kind=cast("Optional[str]", a.query.get("kind")),
        limit=cast("int", a.query.get("limit", 20)),
        cursor=cast("Optional[str]", a.query.get("cursor")),
    ),
    "getSandboxVolume": lambda c, a: c.volumes.get(a.path["volume_id"]),
    "deleteSandboxVolume": lambda c, a: c.volumes.delete(a.path["volume_id"]),
    "createSandboxVolumeSnapshot": lambda c, a: _create_sandbox_volume_snapshot(c, a),
    "getIndexSearch": lambda c, a: c.index.get(a.path["search_id"]),
    "getIndexSearchByReceipt": lambda c, a: c.index.get_by_receipt(a.path["receipt_id"]),
    "getIndexSearchByRequest": lambda c, a: c.index.get_by_request(a.path["request_id"]),
    "getIndexSearchResult": lambda c, a: c.index.result(a.path["search_id"]),
    "cancelIndexSearch": lambda c, a: c.index.cancel(
        a.path["search_id"], idempotency_key=a.idempotency_key
    ),
}


class SDKSurface:
    name = SurfaceName.SDK

    def __init__(self, client: SynthClient) -> None:
        self.client = client

    def call(self, call: Call) -> Outcome:
        method = SDK_CALLS.get(call.operation)
        if method is None:
            return Outcome(call.operation, False, cause="surface_operation_unmapped")
        try:
            return accepted(call.operation, method(self.client, call))
        except SwarmsAPIError as error:
            return refused_problem(
                call.operation,
                error.problem.model_dump(mode="json"),
                retry_after=error.retry_after_seconds,
            )
        except SynthError as error:
            # Local SDK refusals carry a documented code but no HTTP status.
            return Outcome(
                call.operation, False, code=error.code, cause="local_sdk_error", detail=str(error)
            )
        except ValidationError as error:
            return Outcome(
                call.operation,
                False,
                cause=f"untyped pydantic.ValidationError ({error.error_count()} errors)",
            )


def cli_problem(text: str) -> Optional[dict[str, JsonValue]]:
    for line in reversed(text.strip().splitlines()):
        try:
            document = json.loads(line)
        except ValueError:
            continue
        if isinstance(document, dict) and isinstance(document.get("code"), str):
            return cast("dict[str, JsonValue]", document)
    return None


class CLISurface:
    """`python -m synth_ai.cli --env PROFILE ... --json` in a real child process."""

    name = SurfaceName.CLI

    def __init__(
        self,
        *,
        python: Path,
        environment: Mapping[str, str],
        work_directory: Path,
        profile: str = "local",
    ) -> None:
        self.python = python
        self.environment = dict(environment)
        self.work_directory = work_directory
        self.profile = profile

    def argv(self, arguments: Sequence[str]) -> list[str]:
        return [str(self.python), "-m", "synth_ai.cli", "--env", self.profile, *arguments, "--json"]

    def run(self, operation: str, arguments: Sequence[str]) -> Outcome:
        try:
            result = subprocess.run(
                self.argv(arguments),
                cwd=ROOT,
                env=self.environment,
                capture_output=True,
                text=True,
                timeout=CLI_SECONDS,
                check=False,
            )
        except OSError as error:
            if error.errno == errno.E2BIG:
                # Other oversized arguments can still exceed the OS argv limit.
                return Outcome(operation, False, cause=CLI_ARGV_TOO_LONG)
            raise
        if result.returncode == 0:
            stdout = result.stdout.strip()
            return Outcome(operation, True, json.loads(stdout) if stdout else None)
        problem = cli_problem(result.stderr)
        if problem is None:
            return Outcome(operation, False, cause=f"CLI exit {result.returncode} without code")
        retry = problem.pop("retry_after_seconds", None)
        if "status" in problem:
            return refused_problem(
                operation, problem, retry_after=retry if isinstance(retry, int) else None
            )
        # Exit 1 local refusals print {"code","detail"} with no HTTP status.
        code = problem["code"]
        return Outcome(
            operation,
            False,
            code=code if isinstance(code, str) else None,
            cause=f"CLI exit {result.returncode}",
            detail=text(problem, "detail"),
        )

    def call(self, call: Call) -> Outcome:
        builder = CLI_ARGV.get(call.operation)
        if builder is None:
            return Outcome(call.operation, False, cause="surface_operation_unmapped")
        if call.operation == "getRunOutputContent":
            with tempfile.TemporaryDirectory(dir=self.work_directory) as directory:
                return self.run(call.operation, builder(call, Path(directory)))
        return self.run(call.operation, builder(call, self.work_directory))


# Exposure-gated Index tools the stdio server lists beside the generated catalog. Only
# the ID-addressed ones: their flat schemas take the matrix call's path IDs.
INDEX_MATRIX_OPERATIONS = frozenset(
    {
        "getIndexSearch",
        "getIndexSearchByReceipt",
        "getIndexSearchByRequest",
        "getIndexSearchResult",
        "cancelIndexSearch",
    }
)


def catalog() -> dict[str, dict[str, JsonValue]]:
    tools = json.loads((ROOT / "contracts/mcp-tools.json").read_text())["tools"]
    # The Index definitions take the catalog's JSON shape, like the vendored tools.
    tools += json.loads(
        json.dumps([tool for tool in INDEX_TOOLS if tool["operationId"] in INDEX_MATRIX_OPERATIONS])
    )
    return {tool["operationId"]: tool for tool in tools if tool.get("operationId")}


class MCPSurface:
    """`tools/call` for the catalog tool whose operationId matches the call."""

    def __init__(self, caller: ToolCaller, *, name: SurfaceName) -> None:
        self.caller = caller
        self.name = name
        self.available = caller.tools()
        self.tools = catalog()

    def arguments(self, call: Call, schema: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        properties = schema.get("properties")
        allowed = set(properties) if isinstance(properties, dict) else set()
        candidate: dict[str, JsonValue] = {**call.path, **call.query}
        if call.body is not None:
            candidate["body"] = dict(call.body)
        if call.idempotency_key is not None:
            candidate["idempotency_key"] = call.idempotency_key
        return {key: value for key, value in candidate.items() if key in allowed}

    def call_tool(self, operation: str, tool: str, arguments: dict[str, JsonValue]) -> Outcome:
        if tool not in self.available:
            return Outcome(operation, False, cause="mcp_tool_unavailable")
        outcome = self.caller.call(tool, arguments)
        try:
            document = json.loads(outcome.text) if outcome.text else None
        except ValueError:
            document = None
        if not outcome.is_error:
            return Outcome(operation, True, document)
        if isinstance(document, dict) and isinstance(document.get("code"), str):
            retry = document.pop("retry_after_seconds", None)
            return refused_problem(
                operation, document, retry_after=retry if isinstance(retry, int) else None
            )
        try:
            hosted = HostedFailure.model_validate(document)
        except ValidationError:
            return Outcome(operation, False, cause="mcp unstructured tool error")
        if hosted.data is not None and hosted.data.response is not None:
            return refused_problem(
                operation, hosted.data.response.model_dump(mode="json"), retry_after=None
            )
        return Outcome(operation, False, cause=f"mcp tool error {hosted.error}")

    def call(self, call: Call) -> Outcome:
        tool = self.tools.get(call.operation)
        if tool is None:
            return Outcome(call.operation, False, cause="surface_operation_unmapped")
        schema = tool["inputSchema"]
        assert isinstance(schema, dict)
        return self.call_tool(call.operation, str(tool["name"]), self.arguments(call, schema))

    def mapped(self) -> frozenset[str]:
        return frozenset(self.tools)

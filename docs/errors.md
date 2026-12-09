# Errors

HTTP refusals and SDK transport failures carry a stable `code`. Branch on the code, not
the message. The [error guide](#error-guide) below says what each one means and
what to do.

Catch `SwarmsAPIError` for HTTP refusals. Its `problem` preserves the RFC 9457
fields `type`, `title`, `status`, `detail`, `instance` and the Synth extensions
`code`, `service`, `stage`, `upstream_status`, `cause`, `outcome`.
`request_id` carries the response request identifier.

Status-specific subclasses cover invalid requests, authentication, payment,
forbidden access, missing resources, conflicts, rate limits and upstream/server
failures. Unknown codes remain intact. Malformed responses and transport failures
have distinct classes; a mutation transport failure has outcome `unknown`.

`RunFailedError` means a closed run failed. `WaitTimeoutError` means polling
expired; it does not cancel the run. The CLI prints one JSON refusal to stderr.

## Admission codes

| Code | HTTP | Error class | Next action |
| --- | --- | --- | --- |
| `provider_model_unavailable` | 422 | `ProviderPolicyError` | Choose a currently offered model from the run profile. |
| `provider_preset_unavailable` | 422 | `ProviderPolicyError` | Select an available preset from the profile menu. |
| `provider_policy_invalid` | 422 | `ProviderPolicyError` | Correct the provider policy fields named in the Problem. |
| `provider_policy_mismatch` | 422 | `ProviderPolicyError` | Refresh the profile menu and use its current policy. |
| `provider_model_mismatch` | 422 | `ProviderPolicyError` | Choose a model offered by the selected provider and preset. |
| `routing_constraints_invalid` | 422 | `ProviderPolicyError` | Correct the routing constraints in the request. |
| `routing_constraints_unsatisfiable` | 422 | `ProviderPolicyError` | Choose constraints that the current provider menu can satisfy. |
| `provider_preset_not_allowed` | 403 | `ProviderPresetNotAllowedError` | Choose a preset admitted for your organization. |
| `resource_request_invalid` | 422 | `ResourceAdmissionError` | Correct the invalid resource fields named in the Problem. |
| `resource_limits_required` | 422 | `ResourceAdmissionError` | Supply the required resource limits. |
| `resource_routing_unverified` | 422 | `ResourceAdmissionError` | Select a resource route with verified admission. |
| `grant_not_widenable` | 422 | `ResourceAdmissionError` | Keep the request within the parent grant or ask its owner for a new grant. |
| `launch_budget_below_actor_floor` | 422 | `LaunchBudgetBelowActorFloorError` | Raise the budget or reduce parallel workers. |
| `project_not_found` | 404 | `NotFoundError` | Check the project ID and the credential’s organization. |
| `mutation_identity_required` | 422 | `InvalidRequestError` | Supply an idempotency key before retrying the request. |
| `gateway_url_missing` | 503 | `UpstreamUnavailableError` | Give support the request ID so they can check Gateway configuration. |
| `codex_pool_unavailable` | 503 | `UpstreamUnavailableError` | Check the available profiles and select one with an available pool. |
| `resource_authority_unavailable` | 503 | `UpstreamUnavailableError` | Use the Problem’s retry guidance, or share the request ID with support. |
| `plugin_not_qualified` | 409 | `ConflictError` | Choose a profile with a currently qualified runtime. |
| `gateway_issue_malformed` | 502 | `UpstreamUnavailableError` | Share the request ID with support so they can inspect Gateway’s response. |

`launch_budget_below_actor_floor` (an `InvalidRequestError`): `maximum_charge`
cannot fund the planner, the reviewer and every one of `limits.parallel_workers`
workers at once (each parallel worker holds an equal slice of the budget). The
Problem `detail` states the minimum in micro-USD. Raise `budget` or lower
`parallel_workers` (`--parallel-workers`).

## Continuation codes

| Code | HTTP | Error class | Next action |
| --- | --- | --- | --- |
| `continue_from_not_found` | 404 | `ContinueFromNotFoundError` | Check the parent run ID and its organization. |
| `continue_from_not_terminal` | 409 | `ContinueFromNotTerminalError` | Wait for the parent run to finish, then launch with a new key. |
| `continue_from_inputs_unavailable` | 409 | `ContinueFromInputsUnavailableError` | Launch with fresh explicit inputs if you can reconstruct them. |

These refusals leave the parent unchanged and do not create a child run. The
current source refuses missing retained input producers explicitly; the
launch argument alone does not establish successful continuation.

## Message codes

| Code | HTTP | Error class | Next action |
| --- | --- | --- | --- |
| `message_too_large` | 422 | `MessageTooLargeError` | Shorten the message and submit it with a new key. |
| `run_message_rate_limited` | 429 | `RunMessageRateLimitedError` | Follow the Problem’s retry guidance and wait for the rate window to reset. |
| `run_not_accepting_messages` | 409 | `RunNotAcceptingMessagesError` | Check the run state and use a run with an admitted manager queue. |
| `run_message_queue_full` | 409 | `RunMessageQueueFullError` | Wait for existing messages to drain and follow the Problem’s retry guidance. |
| `messaging_unavailable` | 503 | `MessagingUnavailableError` | Check that the run has a visible thread and consult the Problem’s retry guidance. |
| `run_message_admission_pending` | 503 | `UpstreamUnavailableError` | None: the SDK, CLI and MCP retry it automatically under the same key; if raised, the run stayed unadmitted for the whole budget. |

Message retries follow the Problem's `retryable` field. A `Retry-After` header
does not authorize retrying a non-retryable refusal.

`run_message_admission_pending` (503, retryable, with `Retry-After`): the send
reached a run whose admission is not committed yet, either in the launch-to-dispatch
gap or while the run waits for capacity. Core refuses before it holds the body, so
the SDK resends automatically: `swarms.send_message` (async and sync), `synth
message` and the MCP tool `swarms_run_message_send`. All three share one transport
path. Every attempt carries the same Idempotency-Key; when the caller supplies none,
the transport generates one before the first attempt. Each wait is the
`Retry-After` seconds, 1 s when the header is missing or invalid, and at most 60 s.
These retries are bounded by a fixed 120 s total budget, not by `RetryPolicy`
attempts or deadline. A wait that would cross the budget stops the retry. The SDK
then raises `UpstreamUnavailableError` with `code`, the full `problem`,
`idempotency_key`, `retry_after_seconds`, `attempts` (requests sent) and
`elapsed_seconds`. Send again later with the same key. No other code is retried
this way. `MessageReplyTimeoutError`
is a local observation timeout and leaves the run and message unchanged.

## Upload codes

| Code | HTTP | Error class | Next action |
| --- | --- | --- | --- |
| `upload_format_unsupported` | 422 | `UploadFormatUnsupportedError` | Convert the file to an accepted media type. |
| `upload_size_exceeded` | 422 | `UploadSizeExceededError` | Split or shrink the file to at most 16 MiB. |

`upload_format_unsupported` (an `InvalidRequestError`): the media type is not
an accepted upload format. Media types must match Core's bounded ASCII
`type/subtype` grammar without whitespace (at most 255 bytes,
`maximum_media_type_bytes` on the error); binary media types are accepted. The
SDK raises it before any request from `upload_file`, `upload_text`,
`prepare_upload` and the stdio MCP upload tool (as an `isError` Problem), and
maps the server's own 422 to the same class. The CLI prints it like any refusal
and exits 4. Supply a valid ASCII `type/subtype` media type. Other stdio MCP
schema refusals return `tool_arguments_invalid` (422, `InvalidRequestError`),
and client-side argument validation failures return `invalid_arguments` (422).

`upload_size_exceeded` (an `InvalidRequestError`): the file is larger than one
upload accepts, 16,777,216 bytes (`maximum_size_bytes` on the error). The SDK
raises it before any transfer from `upload_file` and `run --file`, and maps
Core's own 422 to the same class. The CLI prints it like any refusal and exits
4. Split the file or shrink it below the limit.

All are `SwarmsAPIError` subclasses; the original Problem fields are preserved.
The specialized admission classes also inherit their HTTP-status class.

## Run control codes

| Code | Error class | Next action |
| --- | --- | --- |
| `limits_revision_conflict` | `LimitsRevisionConflictError` | Read the current limits and resubmit the desired change with the current revision. |
| `limit_above_ceiling` | `LimitAboveCeilingError` | Choose a value at or below the allowed ceiling. |
| `limit_still_reached` | `LimitStillReachedError` | Raise the reached limit before resuming the run. |
| `run_expired` | `RunExpiredError` | Collect existing outputs and launch a new run if you still need work. |
| `spend_entitlement_exceeded` | `SpendEntitlementExceededError` | Check available spend and ask an organization admin to adjust the entitlement if needed. |
| `run_budget_below_call_bound` | `RunBudgetBelowCallBoundError` | Raise `limits.maximum_charge` to at least `minimum_budget_micros` and relaunch with a new key. |
| `insufficient_credits` | `InsufficientCreditsError` | Add prepaid credits or wait for weekly allowance reset, then retry with a new key. |
| `budget_exceeded` | `InsufficientCreditsError` | Add prepaid credits or lower the requested budget, then retry with a new key. |
| `launch_choice_unaffordable` | `LaunchChoiceUnaffordableError` | Raise `limits.maximum_charge` or select a lower-cost choice from `GET /v1/launch-choices`. |
| `launch_menu_revision_stale` | `LaunchMenuRevisionStaleError` | Re-read `GET /v1/launch-choices` and resubmit with the fresh `menu_revision`. |
| `subscription_change_payment_failed` | `SubscriptionChangePaymentFailedError` | Update the organization payment method and retry the subscription change. |
| `billing_admin_required` | `BillingAdminRequiredError` | Have an organization admin perform this billing action. |
| `browser_session_required` | `BrowserSessionRequiredError` | Complete this billing action from a signed-in browser session in the Console. |
| `plan_request_cooldown` | `PlanRequestCooldownError` | Wait until the denial cooldown expires before submitting a new plan request. |
| `api_version_unsupported` | `ApiVersionUnsupportedError` | Check `GET /.well-known/synth-api` and align `synth-ai` with a supported API version. |
| `run_replay_settlement_pending` | `RunReplaySettlementPendingError` | None at first: objective reads and the event stream retry it automatically. If raised, read again after `retry_after_ms`. |
| `run_replay_epoch_unsettled` | `RunReplayEpochUnsettledError` | None: final for the run. Rereading answers the same; `replay_epoch_candidates` names the epochs Orchestra tried. |

`run_replay_settlement_pending` (503, `outcome: not_accepted`, `retryable: true`)
answers `GET /v1/runs/{run_id}/objectives[/{objective_id}]` while Orchestra settles
the run's replay history (`upstream_service` `orchestra`, `upstream_code`
`replay_epoch_settlement_pending`). Nothing was read. Core advises the delay twice:
`retry_after_ms` in the body and `Retry-After` (whole seconds, rounded up) in the
header. The SDK uses the body value first, then the header. `swarms.list_objectives`,
`get_objective` and `get_objective_answer` (async and sync), `synth objectives` and
the MCP objective tools retry it within the `RetryPolicy` attempts and deadline. A
delay that would cross the deadline is not slept; the SDK then raises
`RunReplaySettlementPendingError` (an `UpstreamUnavailableError`) with `code`,
`retry_after_ms` and `retry_after_seconds`.

The same 503 answers `GET /v1/runs/{run_id}/events` (JSON page and SSE). `events()` and
`iter_events()` retry it like any retryable safe read. `follow()` and `watch()` reconnect
with the checkpoint after at least the advised delay, within the `RetryPolicy` attempts;
when the attempts are spent, or the delay exceeds the deadline, they raise
`RunReplaySettlementPendingError` rather than a generic stream interruption. The MCP
event poll and stream errors carry `code`, `retryable` and `retry_after_ms`.

`GET /v1/runs/{run_id}` keeps succeeding while Orchestra settles and says
`objectives_read: "pending"` with `objectives_retry_after_ms`; `objectives` is then
empty and is not the run's answer. The SDK projects this as
`ObjectivesReadStatus.PENDING` with `RunObjectivesRead.retry_after_ms`. The snapshot
objective reads (servers without the objectives route) re-read the run after that delay
within the `RetryPolicy` attempts and deadline, then return the PENDING read; a
one-objective read raises `RunReplaySettlementPendingError`. `synth status` prints
`objectives: pending (retry after N ms)`; `--json` carries both fields.

`run_replay_epoch_unsettled` (422, `outcome: not_accepted`, `retryable: false`) answers
`GET /v1/runs/{run_id}/objectives[/{objective_id}]` and `GET /v1/runs/{run_id}/events`
(JSON page and in-stream `event: error`) when no replay epoch the current code knows
reproduces the run's stored history (`upstream_service: orchestra`, `upstream_code:
replay_epoch_unsettled`). It is final. The SDK raises `RunReplayEpochUnsettledError` (an
`InvalidRequestError`) at once: the operation retry loop, the objective reads,
`follow()`, `watch()` and `wait()` never retry it. `replay_epoch_candidates` is a tuple
of the epochs Orchestra tried, empty when it named none. The run read keeps succeeding
and says `objectives_read: "unsettled"` (`ObjectivesReadStatus.UNSETTLED`, with empty
`objectives`); a one-objective read over that snapshot raises the same error without
candidates. `synth status` prints `objectives: unsettled (replay epoch candidates: …)`,
reading the candidates from one objectives read, and the CLI prints the same line under
the refusal. MCP event errors carry `replay_epoch_candidates`.

## Human Artifactory codes

| Code | HTTP | Error class | Next action |
| --- | --- | --- | --- |
| `artifactory_origin_requires_human_credential` | 403 | `ArtifactoryOriginRequiresHumanCredentialError` | Use a Console session or a personal API key, or write the record with `origin=agent`. |
| `artifactory_revision_conflict` | 409 | `ArtifactoryRevisionConflictError` | Read the record again and retry with its current `revision` as `expected_revision`. |

`origin=human` (or `author_kind=human`), and any revision of an `origin=human`
record, needs a Console session or a personal API key. Automation keys, legacy
keys and MCP OAuth grants get `artifactory_origin_requires_human_credential`.
The MCP tool `swarms_artifactory_record_create` therefore defaults to
`origin=agent`.

## Error guide

One line per code: what it means, then what the caller should do.

### Launch and run

- `invalid_launch_request` (422): the launch body is invalid, for example the
  message is missing or empty; `cause` names the field. Fix the request and
  launch again with a new idempotency key.
- `idempotency_key_reused` (422): the key was already used with a different
  request body. Use a new key for a new request.
- `run_pool_below_actor_floor`: the run ended because its pool fell below the
  minimum number of actors it needs. Launch again, with a larger budget or a
  profile whose pool is available (`synth profiles`).
- `run_deadline`: the run stopped at its wall-time limit. Collect the outputs
  it published; launch again with a larger `wall_time_seconds` (`--wall`).
- `org_suspended` (403): the organization is suspended; launches and other
  mutations are refused. Contact support; retrying will not help.
- `run_not_found` (404) and other `NotFoundError` codes: the ID is wrong or
  belongs to another organization. Check the ID and the key's organization.
- `file_not_found` (404): the file does not exist in this organization. Check
  the file ID and the credential's organization.
- `upload_not_found` (404): the upload is not available to this organization.
  Check the upload ID and the credential's organization.
- `upload_bytes_missing` (409): the upload was finalized before its bytes
  reached storage. PUT the file to the upload's grant (`resume_upload` renews
  it), then finalize again with the same idempotency key.
- `key_not_found` (404): no active API key with that ID belongs to you. Check
  the key ID and list your keys.
- `credential_version_changed` (409): the API key changed since you read it.
  Read the key again and repeat the change.
- `labels_revision_conflict` (409): the expected revision is not the run's
  current labels revision. Read the run's labels, then resend with the current
  revision.
- `plan_request_unknown` (404): the plan request does not exist for this
  organization. List this organization's plan requests and use a returned ID.
- `plan_request_not_pending` (409): the plan request is no longer pending. Read
  its current status; only a pending request can be withdrawn.
- `usage_export_not_found` (404): the usage export does not exist in this
  organization. Check the export ID and the credential's organization.

### Authentication, authorization and service errors

- `unauthenticated` (401): the request supplies no credential. Sign in or
  configure an API key for the intended organization.
- `api_key_invalid` (401): Core does not know the key, or the key's user,
  organization, membership or grant is gone. Core discloses nothing further.
  Configure a valid key.
- `api_key_expired` (401) and `api_key_revoked` (401): Core recognised the key
  but no longer accepts it. The Problem names the key without its secret:
  `key_last4`, `credential_name` when set, `next_action`, and `expired_at`
  (UTC, expired only). Mint a new key, or use the revoked or rotated-out key's
  replacement.
- `authentication_required` (401): the operation requires valid authentication.

| Code | HTTP | Error class | Next action |
| --- | --- | --- | --- |
| `api_key_invalid` | 401 | `ApiKeyInvalidError` | Configure a valid key. |
| `api_key_expired` | 401 | `ApiKeyExpiredError` | Mint a new key; `expired_at` says when this one expired. |
| `api_key_revoked` | 401 | `ApiKeyRevokedError` | Use the key's replacement; `key_last4` names the refused key. |

All three subclass `UnauthenticatedError`. `ApiKeyExpiredError` and
`ApiKeyRevokedError` share `ApiKeyRefusedError`, which exposes `key_last4`,
`credential_name` and `next_action`.

- `insufficient_scope` (403): the credential does not grant the operation's
  scope. Use a credential with the required grant or ask an organization admin.
- `launch_requires_sdk_or_mcp` (403): a signed-in browser session cannot launch
  a run directly. Use an API key through the SDK, CLI or MCP.
- `invalid_request` (422): the request does not match the operation contract.
  Inspect the problem's detail and correct the request before trying again.
- `resource_not_found` (404): the requested resource is unavailable to this
  caller. Check the identifier and the credential's organization.
- `oauth_grant_not_found` (404): `revoke_oauth_grant` named no grant of the
  caller's own user in this organization. Another user's grant, another
  organization's grant and an absent grant get the same code. List your own
  grants and revoke one of those; an already revoked grant answers
  `outcome: already_revoked` instead.
- `terms_version_unknown` (400): the requested terms version is not recognized.
  Refresh the Console and use the currently presented terms.
- `service_unavailable` (503): a required service cannot handle the request.
  Retry with backoff when safe. For a mutation with an uncertain outcome, reuse
  its idempotency key rather than creating a second operation.
- `internal_error` (500): the server encountered an unexpected error. Retain
  the request ID and contact support if the problem persists. Reconcile an
  uncertain mutation using its original idempotency key before attempting a new one.

### Client version

- `client_upgrade_required` (426, `UpgradeRequiredError`): the API no longer
  serves this synth-ai version. Each SDK release is a full cutover with no
  support window. Run `pip install -U synth-ai`. The error carries
  `minimum_version` (the oldest version served) and `client_version` (the
  version this client sent); `retryable` is false and the SDK never retries
  it. The CLI prints the problem, then a one-line upgrade hint.

### Idempotency replay

Mutations take an `Idempotency-Key`. Reusing a key with the same request replays
the recorded result, including a recorded refusal: a refused launch stays
refused under its key. To retry a refused launch, fix the cause and send it with
a new key. A mutation whose transport failed has outcome `unknown`; retry it
with the same key, which never runs it twice.

### Rate limits

- `rate_limit_exceeded` (429, `RateLimitedError`): the API key exceeded 600
  requests per minute, or the organization exceeded 3000 per minute across its
  keys. Wait for `Retry-After` seconds (also `RateLimit-Reset`) and retry; the
  SDK retries safe reads within its retry policy. Spread work across time, not
  across keys.
- `rate_limiter_unavailable` (503): the limiter could not decide. Retry with
  backoff.

### Event streams

- `event_owner_unavailable` (503): the run's event feed moved to another owner,
  for example during a deploy. `wait()`, `follow()`, `synth wait` and
  `synth logs -f` reconnect from their checkpoint without repeating events.
  Since contract 1.4.0 the server marks in-stream refusals with `retryable` and
  `last_event_id`; the SDK reconnects only when `retryable` is true, and treats
  this exact code and status as retryable when an older server omits the field.
- `event_stream_invalid` (local, `ResponseContractError`): a stream frame did
  not match the contract. Upgrade the SDK; report it if the latest release fails.
- `event_stream_timeout` (local, `TransportFailureError`): the stream outlasted
  its timeout. Resume with the error's `checkpoint`.

### Local SDK errors

- `artifactory_payload_invalid` (`ArtifactoryPayloadError`): a Human
  Artifactory payload is not a preference, hypothesis or finding model, or a
  `--file` does not validate against its `--category` schema. Fix the payload;
  nothing was sent.
- `wait_timeout` (`WaitTimeoutError`): the wait expired; the run keeps running.
  Wait again or check `status`.
- `run_failed` (`RunFailedError`): the run finished `failed` (only with
  `raise_on_failure=True`). Read `report()` and outputs.
- `result_unavailable` (`ResultUnavailableError`): `result()` was called before
  the run finished (Core's 409 `result_unavailable`; the error carries a fresh
  snapshot). `wait()` first.
- `result_answer_too_large`, `result_answer_not_text` (`ConflictError`, 409):
  the answer output is over 1 MiB or not UTF-8 text. Fetch it with
  `download_output`.
- `run_history_unavailable` (`RunHistoryUnavailableError`): the run's event
  history is no longer retained. Read the snapshot and outputs instead.
- `content_integrity_failed` (`DataIntegrityError`): downloaded bytes did not
  match the recorded digest or size bound. Retry the download; never use the bytes.
- `pagination_invalid` (`PaginationError`): the server returned an inconsistent
  page or cursor. Restart the listing from the first page.
- `upload_incomplete` (`UploadTransferError`) and `upload_transfer_failed`: the
  file did not finish uploading. Resume with `resume_upload(upload_id, ...)`
  and the same idempotency key.
- `output_transfer_failed`: an output download failed in transit. Retry it.
- `client_closed` (`ClientClosedError`): the client was used after `close()`.
  Create a new client.

### CLI

- `usage_error` (exit 1): bad arguments. See `synth COMMAND --help`.
- `client_error` (exit 1): a local failure such as an unreadable file. Local SDK
  errors print their own code instead (for example `result_unavailable`).
- `wait_timeout` (exit 2): the run is still running. Run `synth wait RUN` again.
- Exit 3: the run finished `failed` or `cancelled`. Run `synth report RUN`.
- Exit 4: a server refusal; stderr carries `code: detail` (the problem JSON
  under `--json`). Use the codes above.


## Capacity and queue refusals

- `run_queue_full` (429): the admission queue has no room. A server Problem with
  `retryable: true` permits a bounded retry after `Retry-After` plus jitter.
- `overloaded` (503): the service cannot admit this request. Retry only when
  the server marks it retryable; the SDK shares that decision with CLI and MCP.
- Quota or spend exhaustion marked `retryable: false` surfaces immediately,
  preserving the server's code, detail and named limit fields. An omitted
  retryable member also refuses automatic replay.

Automatic retries cover safe reads and contract-authorized writes with a stable
idempotency key and a proven `not_accepted` outcome. Unknown mutation outcomes
never retry automatically. `RetryPolicy` bounds attempts, jitter and the overall
deadline; a server delay outside the remaining budget surfaces the refusal.

### Journey refusal cases

- `optimizer_topology_not_allowed`: this environment does not admit the topology.
  Select an admitted topology from its current catalog.
- `optimizer_topology_unavailable`: the topology has no usable served definition.
  Choose an available topology from the current catalog.
- `optimizer_version_unavailable`: the requested topology version is not served.
  Use the version published by the current catalog.
- `launch_request_too_large`: the serialized launch exceeds the server's limit.
  Shorten the message or upload long material as files referenced by the launch.
- `index_not_available` (404, `IndexNotAvailableError`): the deployment has not opened
  the Index exposure gate, so the seven `/v1/index` routes are not served yet. The
  SDK, `synth index ...` and the `index_*` MCP tools send the request and surface
  this server refusal; retrying will not help until Index launches.

### Index search

Every server Index `code` below (`index_*`) except `index_answer_ungrounded` is a
member of `synth_ai.IndexErrorCode`; `index_answer_ungrounded` maps to
`InvalidRequestError` (422), the 402 budget refusal keeps Core's billing code and
`index_wait_timeout` is local.
`upstream_service`,
`operation_class` and `rate_window` on the typed errors are the generated StrEnums
(`ProblemUpstreamService`, `ProblemOperationClass`, `ProblemRateWindow`).

- `index_quota_exceeded` (429, `IndexQuotaExceededError`): an Index rate window is
  exhausted. `operation_class` (fast, deep, source) and `rate_window` (minute, hour,
  day, fixed UTC) say which; wait `retry_after_seconds`.
- `index_idempotency_conflict` (409, `IndexIdempotencyConflictError`): the
  Idempotency-Key was used with a different request. Use a new key for a new intent.
- `index_result_not_ready` (409, `IndexResultNotReadyError`): the Deep search is not
  terminal. Poll after `retry_after_seconds`, or call `index.wait`.
- `index_result_review_pending` (server 202, `IndexResultReviewPendingError`, a
  subclass of `IndexResultNotReadyError`): the Deep search completed but its Monitor
  delivery review has not decided (`review_state` `review_pending`); no result and no
  charge are decided yet. The SDK never decodes the 202 body as a result: it raises
  this retryable refusal (`problem.upstream_status` 202) with `retry_after_seconds`
  from `Retry-After`, and `index.wait` keeps polling.
- `index_result_withheld` (403, `IndexResultWithheldError`): the Monitor review
  withheld the Deep result, or the exact-source window of `index.contents` (every
  read and replay is reviewed). Never delivered, charged $0.
- `index_answer_ungrounded` (422, `InvalidRequestError`): citation grounding
  refused a completed Deep answer before any Monitor review because at least one
  claim kept no citation matching a byte-exact source slice of at most 320 bytes
  (`review_state` `withheld`, policy `index-deep-citation-grounding-2026-12-05`,
  `failure_code` `answer_unsupported`, `charge_reason` `answer_ungrounded`,
  `retryable: false`). No result bytes are delivered and charge is $0; final for
  that completed search, never `index_result_withheld`.
- `index_result_review_unavailable` (503, `IndexResultReviewUnavailableError`): the
  Monitor review could not decide; charged $0. Final, not retryable, for a Deep result
  whose review exhausted its attempts. On `index.contents` it covers one read (no
  reviewer, broker outage, uncertain verdict): `upstream_service` `openmonitor_broker`
  when the broker answered; read again when `problem.retryable` is true.
- `index_result_unavailable` (410, `IndexResultUnavailableError`): the search failed,
  was cancelled, or its result expired or is unavailable. Read `index.get` for why.
- `index_search_not_found` (404, `IndexSearchNotFoundError`): no such search for this
  caller; foreign ids answer the same. `index.get_by_receipt` /
  `index.get_by_request` also answer it for an unknown, foreign, malformed or
  source-read receipt or request id.
- `index_request_id_ambiguous` (409, `IndexRequestIdAmbiguousError`): the
  X-Request-ID passed to `index.get_by_request` admitted more than one search (the
  client reused it). Open the search by search id or receipt id instead.
- `index_scope_missing` (403, `IndexScopeMissingError`): the credential lacks the
  route's Index scope: `index:read` for capabilities, status and result;
  `index:search` for Fast, Deep, cancel and contents. Neither implies the other and
  default-minted keys carry neither; mint with `synth_ai.INDEX_SCOPES` or re-consent.
- `index_deep_paused` / `index_deep_capacity_exhausted` (503,
  `IndexDeepPausedError` / `IndexDeepCapacityExhaustedError`, both
  `IndexDeepCapacityRefusedError`): no new Deep search was admitted, held or charged.
  Retry after `retry_after_seconds`; `dimension` names the exhausted capacity.
- `index_deep_org_share_exhausted` (429, `IndexDeepOrgShareExhaustedError`, an
  `IndexDeepCapacityRefusedError` and a `RateLimitedError`): this organization already
  runs its share of Deep searches (`dimension` `org_in_flight`). Nothing was admitted,
  held or charged; retry after one finishes.
- `index_deep_max_charge_below_minimum` (422, `IndexDeepMaxChargeBelowMinimumError`, an
  `InvalidRequestError`): the Deep `maximum_charge` is below $0.25 (capabilities
  `deep_minimum_maximum_charge`; default $0.50, ceiling $5.00). Nothing was admitted,
  held or charged.
- `index_deep_deadline_below_minimum` (422, `IndexDeepDeadlineBelowMinimumError`, an
  `InvalidRequestError`): the Deep `deadline_seconds` is below 150 s (capabilities
  `request_limits.deep_deadline_seconds.min`; default 180, maximum 600). Nothing was
  admitted, held or charged.
- `index_source_not_found` (404, `IndexSourceNotFoundError`): no readable revision in
  the caller's scope (absent, withdrawn and foreign revisions answer the same).
- `index_source_superseded` (410, `IndexSourceSupersededError`): the revision was
  superseded; references to it carry `superseded: true` and its exact contents are no
  longer readable. The read is not charged.
- `index_unavailable` (503, `IndexUnavailableError`): retrieval failed. A failed Fast
  search keeps its `search_id` readable; a retry needs a new Idempotency-Key.
  Exact-source reads also answer `index_overloaded`, `index_unreachable` and
  `index_transport_failed` with this class; a result read whose organization scope
  cannot be resolved answers `index_scope_unavailable` with it.
- `index_monitor_unavailable` (503, `IndexMonitorUnavailableError`, an
  `IndexUnavailableError`): the OpenMonitor delivery review could not decide, so
  nothing was delivered or charged. `upstream_service` is `openmonitor_broker` and
  `upstream_code` the broker's own code (for example `monitor_not_ready`). Resend
  with a new Idempotency-Key after `retry_after_seconds` when `retryable` is true.
- `index_retrieval_unavailable` (503, `IndexRetrievalUnavailableError`, an
  `IndexUnavailableError`): synth-index could not serve retrieval (for example a
  replica without its lexical snapshot). Retry after `retry_after_seconds`; not charged.
- `index_capability_refused` / `index_request_refused` (502,
  `IndexCapabilityRefusedError` / `IndexRequestRefusedError`, both
  `IndexUpstreamRefusedError`): synth-index refused Core's own request (401/403 on its
  capability, or another 4xx). This is a platform fault, not the caller's; nothing is
  charged. `index_upstream_failed`, `index_response_invalid`, `index_corpus_unidentified`,
  `index_source_window_invalid` and `index_retrieval_unclassified` also map to
  `IndexUpstreamRefusedError`.
- `index_deadline_exceeded` (504, `IndexDeadlineExceededError`): synth-index did not
  answer within the deadline; the read may have run (outcome unknown). Not charged.
- Every typed Index refusal exposes `upstream_service` (`synth_index` or `agents`) and
  `upstream_code` (the upstream's own code, for example `index_lexical_unavailable`)
  when an upstream caused it, beside `upstream_status`. Both are None when Core decided.
- A failed search's status and Fast/Deep result carry `failure_upstream_service`,
  `failure_upstream_status` (0 when the upstream reported the failure in its terminal
  state) and `failure_upstream_code` beside `failure_code`; all are absent when Core
  decided the failure itself.
- `idempotency_key_required` (400): an Index POST arrived without an Idempotency-Key
  (1-255 bytes). The SDK always sends one; raw HTTP callers must add it.
- 402 on an Index operation (`IndexBudgetError`): the organization cannot fund it.
- `index_api_retired` (410, `IndexApiRetiredError`): a retired Index route such as
  `/api/v1/index`. Use `successor` (`/v1/index`); no alias or translation is served.
- `index_wait_timeout` (local, `IndexWaitTimeoutError`): `index.wait` ran out of time;
  the search continues server-side.
- `route_not_found`: the requested API route is not served. Check the origin and
  current contract; retired products have no replacement route at that URL.
- `billing_admin_required` (403): the operation requires an organization admin or owner.
  Ask an authorized admin to perform it; retrying the same credential will not help.

### Usage and billing

Each billing and usage operation in the public contract lists its refusals.

Request and lookup:

- `invalid_filter` (422): a usage filter, such as a time, cannot be parsed. Fix
  the query parameter named in `detail`.
- `usage_window_invalid` (422): `until` is not after `since`, or the window is
  longer than 366 days. Narrow the window.
- `invalid_cursor` (422): the page cursor is not one this listing issued. Start
  again from the first page.
- `invalid_limit` (422): the page size is out of range. Use a `limit` within the
  documented range.
- `invalid_history_filter` (422): a billing history parameter is invalid;
  `detail` names it.
- `invalid_id` (422): the checkout ID is malformed. Use the ID the checkout
  returned.
- `checkout_not_found` (404): no checkout with that ID belongs to this org.
- `checkout_request_invalid` (422) and `malformed_request` (422): the checkout
  body is invalid. Send either a plan or a credit amount within the stated bounds.
- `credit_pack_unknown` (422): the credit pack does not exist. Pick one from
  the current price list.
- `plan_not_purchasable` (422): the plan cannot be bought by checkout.
- `plan_unknown` (400): the plan ID does not exist. Use a listed plan.
- `spend_alerts_invalid` (400): a spend alert threshold is invalid. Fix it and
  save again.
- `auto_reload_invalid` (400): an auto-reload field is out of bounds; `field`
  names it and `reason` `below_threshold` means the amount is below the
  threshold.
- `auto_reload_disclosure_required` (422): `disclosure_version` is missing or
  unknown. Show the current disclosure and send its version.

Permission and setup:

- `browser_session_required` (403): an API key or OAuth grant tried to turn
  auto-reload on. Turn it on from a signed-in browser session.
- `payment_method_required` (409): no card is saved. Add one, then retry.
- `billing_customer_not_found` (404): the org has no Stripe customer, so there is
  no payment method to manage.
- `config_missing` (503): the service is missing billing configuration; `detail`
  names it. Retrying will not help until the operator fixes it.
- `stripe_price_missing` (503): a Stripe price is not configured; `detail` names
  the lookup key. Same as `config_missing`.
- `portal_configuration_unsafe` (503): the payment-method portal would allow
  more than payment methods and invoices, so the session is refused. Report it.

Subscription state:

- `subscription_already_active` (409): the org already holds a subscription
  that Stripe has not ended. Change the plan instead of buying a second one.
- `subscription_not_found` (404): the org has no subscription.
- `subscription_not_self_serve` (409): Stripe does not hold the org's plan, so it
  cannot be changed, cancelled or resumed through these operations.
- `subscription_not_cancelable` (409): the subscription is `incomplete` or
  `incomplete_expired`. There is nothing to cancel.
- `subscription_not_resumable` (409): no cancellation is pending, or the
  subscription already ended.
- `subscription_cancel_pending` (409): a cancellation is pending. Resume the
  subscription before changing the plan.
- `subscription_not_changeable` (409): the subscription is `past_due`,
  `unpaid`, `paused` or `incomplete`. Update the card first.
- `subscription_plan_unchanged` (409): the requested plan is the current plan.
- `subscription_binding_conflict` (409): the org's stored subscription binding
  does not match the Stripe subscription. Retrying will not help; report it with
  the `request_id`.
- `subscription_change_payment_failed` (402): the payment for the switch was
  declined. The plan is unchanged and the switch is final; paying its voided
  invoice later applies nothing. Fix the card and request the change again.
- `idempotency_in_progress` (409): the same Idempotency-Key is still being
  processed. Retry after `Retry-After` with the same key.

Stripe failures (502, `upstream_kind: stripe`):

- `stripe_checkout_failed` (502), `stripe_customer_read_failed` (502),
  `stripe_payment_method_read_failed` (502),
  `stripe_invoice_preview_failed` (502),
  `stripe_subscription_read_failed` (502) and
  `stripe_portal_session_failed` (502): the Stripe call failed. Retry later.
- `stripe_portal_configuration_read_failed` (502) and
  `stripe_portal_configuration_create_failed` (502): Stripe could not read or
  create the payment-method portal configuration. Retry later.
- `stripe_subscription_cancel_failed` (502),
  `stripe_subscription_resume_failed` (502) and
  `stripe_subscription_change_failed` (502): Stripe refused the
  change. `upstream_status` and `cause` carry Stripe's status and code. Retry
  with the same Idempotency-Key.

These entries describe server Problems. The convenience launch method reports
invalid generated fields as `LaunchValidationError` (`invalid_launch_request`,
service `synth-ai`, outcome `not_accepted`) before any HTTP request. It also
inherits `ValueError`. Direct construction of generated models can still raise
`pydantic.ValidationError`; neither is a server refusal receipt.

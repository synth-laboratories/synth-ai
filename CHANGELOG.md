# Changelog

## Unreleased

This checkout tracks trunk changes since the last published release; it does not attest publication of unreleased changes or installed service acceptance. The pinned Core contract revision and digest are recorded in [contracts/SOURCE.toml](contracts/SOURCE.toml).

## 0.44.4.dev1 — Unreleased

Pre-release development line for `synth-ai==0.44.4` (Unreleased), pinned to Core contract 1.47.0 at synth-backend `714ea4b9` (see [contracts/SOURCE.toml](contracts/SOURCE.toml)). Final `0.44.4` version stamping and PyPI publication remain gated on `synth-backend` migration `0208_hosted_artifact_lifecycle.sql` rollout and owner approval; this entry does not attest publication or installed service acceptance.

- Conditional hosted artifact archive and restore across SDK, CLI, and MCP (PR #649, merge commit `b3ae8239`; commits `7d76c734`, `6a355e3c`, `28026fdb`, SYN-6468): export `ArtifactLifecycle`, add `artifacts.get_artifact_lifecycle` and `artifacts.set_artifact_lifecycle` (with keyword-only `revision_id`, `expected_generation`, `archived`, and optional `idempotency_key`), add `include_archived` to `artifacts.list_artifacts`, expose CLI `synth artifacts lifecycle|set-lifecycle`, and wire MCP tools `swarms_artifact_lifecycle_get` and `swarms_artifact_lifecycle_set`.
- Contract 1.47.0 sync to synth-backend `714ea4b9` (via `c717cb78` and `714ea4b9`): `durable_key` idempotency fencing, `Idempotency-Key` parameter and MCP tool name declarations on artifact lifecycle operations, and the `IndexAnswerUngrounded` (422 `index_answer_ungrounded`) Problem example (SYN-6468).
- Document `index_answer_ungrounded` (422) in [docs/errors.md](docs/errors.md) to match the vendored OpenAPI contract.

## 0.44.3 — 2026-12-24

Release `synth-ai==0.44.3` for PyPI: 0.44.2 with a stored sign-in that renews itself. The contract pin is unchanged. The tag workflow publishes it only after owner approval; this entry does not attest that publication happened.

- Renew a stored sign-in while a client is in use: shortly before its token ends, and once when Core refuses it with `oauth_token_invalid`. An access token lives for 10 minutes, so `synth index wait`, long streams and the MCP server stopped with a 401 although the work went on. API keys are never renewed. Signing in, renewing and signing out now take the lock file that Synth Code takes (`credentials.json.synth-code.lock`): two renewals at once spent one refresh token twice, which ends the sign-in. A client stops with an error when its sign-in is signed out or replaced; where an older program left no way to tell, it may still read but not start or pay for anything. Update every `synth-ai` that shares the credential file: 0.44.2 and older take no lock, so two programs may still spend the same refresh token.

## 0.44.2 — 2026-12-04

Release `synth-ai==0.44.2` for PyPI (candidate commit `1344f83b`, promoted to `main` at `7ae431e4` / tag `v0.44.2`), pinned to Core contract 1.47.0 at synth-backend `3a90fcc4` (see [contracts/SOURCE.toml](contracts/SOURCE.toml) at that tag). The tag workflow publishes it only after owner approval; this entry does not attest that publication happened.

- Decode Shoal response IDs on usage records and stamp the `0.44.2` candidate (SYN-6272).
- Add the `/v1/index` SDK client (`search`, `start`, `get`, `result`, `wait`, `cancel`, `contents`), receipt/request ID lookups (`get_by_receipt`, `get_by_request`), `synth index` CLI, gated `index_*` MCP tools (retiring the local index stub), Index scopes (`index:read`, `index:search`, `INDEX_SCOPES`), `IndexHighlight` / `IndexHighlightExtent` and `review_state` enums, capabilities `rate_usage` and Deep opt-in minimums (`$0.25` `maximum_charge`, `150 s` `deadline_seconds`), and typed `IndexErrorCode` refusals including Monitor review refusals (`index_result_review_pending`, `index_result_withheld`, `index_result_review_unavailable`, `index_monitor_unavailable`), `index_request_id_ambiguous`, capacity/org-share, retrieval, upstream, and deadline errors (SYN-6210, SYN-6211, SYN-6213, SYN-6214, SYN-6215, SYN-6219, SYN-6224, SYN-6226).
- Add typed replay-settlement handling on run, objective, and event reads: retryable 503 `run_replay_settlement_pending` (`RunReplaySettlementPendingError`, `objectives_read: "pending"` honoring `retry_after_ms`) and final 422 `run_replay_epoch_unsettled` (`RunReplayEpochUnsettledError` with `replay_epoch_candidates`, `objectives_read: "unsettled"`) (SYN-6124).
- Add `diffArtifact` (`GET /v1/artifacts/{artifact_id}/diff`) across SDK, CLI, and MCP (SYN-6136).
- Add fluent sandbox primitives (`Image`, `Volume`, `BundleMount`, `RegistryCredential`) and Swarms services / trial-comparisons readback across SDK, CLI, and MCP.
- Handle unindexed `event: state` SSE frames, negotiate `allocation-v2`, sync contract 1.47.0 fields (`rollout.progress`, `target.visual`), and align PBT billing wallet models and the TLA+ spec with Free `$10/day` and `$20/week` limits (SYN-6050).

## 0.44.1 — 2026-12-01

Release `synth-ai==0.44.1` for PyPI, pinned to Core contract 1.47.0 at synth-backend `a1c7e6c1` (see [contracts/SOURCE.toml](contracts/SOURCE.toml)). The tag workflow publishes it only after owner approval; this entry does not attest that publication happened.

- Contract 1.47.0 sync to synth-backend `a1c7e6c1`: customer-facing objective OpenAPI/MCP documentation cleanup with zero wire changes (SYN-6158).
- Bundled stdio MCP objective skills (`swarms-launch`, `swarms-supervise`) updated for mixed OEQ/DEO guidance and objective read tools, with built-wheel stdio objective E2E coverage and answer-export staleness, scoped-refusal, and stream deduplication fixes (SYN-6121).
- Lazy-import `mcp` in stdio elicitation and task modules so running bare `synth-ai-mcp` without the `[mcp]` extra reports clear install guidance (SYN-6121).

## 0.44.0 — 2026-11-30

Release `synth-ai==0.44.0` for PyPI, pinned to Core contract 1.47.0 at synth-backend `af91b0e8` (see [contracts/SOURCE.toml](contracts/SOURCE.toml)). The tag workflow publishes it only after owner approval; this entry does not attest that publication happened.

- Contract 1.47.0 sync to synth-backend `af91b0e8`: run objectives
  (`listRunObjectives`, `getRunObjective`), run approvals and questions
  (`createRunApproval`, `listRunQuestions`, `replyRunQuestion`,
  `cancelRunQuestion`), artifact share resolution (`resolveArtifactShare`),
  `RunProfile.supports_guidance`, `RunStopReason` / `stop_reason`,
  `ProfileOverrideReadback`, and `fork_flush` rounds 1..64 (`max_tasks`
  default 64) (SYN-6118, SYN-6121, SYN-6128, SYN-6155).
- Artifact bundle files in the SDK, CLI and MCP, with exact attachment byte
  verification (SYN-6137).
- Billing catalog at synth-backend `af91b0e8`: the Free plan allows $10/day of
  spend and includes $20 of usage a week (was $5/day and $10).
- API key refusals are typed per code: `api_key_invalid` raises
  `ApiKeyInvalidError`, `api_key_expired` raises `ApiKeyExpiredError` (with
  `expired_at`) and `api_key_revoked` raises `ApiKeyRevokedError`. All three
  subclass `UnauthenticatedError`; expired and revoked errors expose
  `key_last4`, `credential_name` and `next_action`, never the secret.
- `synth billing overview` CLI; contract 1.47.0 (synth-backend `22976454`, 94
  MCP tools): billing overview (`client.billing.overview()`, MCP
  `account_billing_overview`).
- Generated response-only models ignore additive server fields (`extra="ignore"`)
  so older SDK versions do not fail with `ResponseContractError` when Core adds
  optional fields; request-body models keep `extra="forbid"`.
- Align SDK allocation tests and staging-canary 4-way SDK/CLI/MCP parity checks
  with deployed contract surfaces (SYN-5957, SYN-6079).
- Update README, quickstart, and package changelog links to track current `dev`
  sources and PyPI release references (SYN-5511, SYN-6090).

## 0.43.0 — 2026-11-28

Published to PyPI as `synth-ai==0.43.0` (pinned to Core contract 1.47.0 in [contracts/SOURCE.toml](contracts/SOURCE.toml)).

- SDK/CLI/MCP ergonomics: launch choices, `synth watch` progress, SEP-3415
  local MCP events, MCP diagnostics, pagination, and billing views (SYN-6039,
  SYN-6040, SYN-6057, SYN-6058, SYN-6064).
- Client version headers (`Synth-API-Version` / `X-Synth-Client`), deprecation
  warning surfacing, `client.version()` / `synth version --server`, and
  `synth --version` (SYN-5957, SYN-6062).
- Fork & Flush (`fork_flush`, profile `fork-flush`) is a general profile since
  synth-backend `5519d228`: no `research_task`, family `swarms.fork_flush_public`,
  published on local, staging and production; it stays opt-in and never the
  default.
- Contract 1.47.0 (synth-backend `1eb0bcb9`): optional research-log page order
  (SYN-6066). `research_logs.search_entries(order=...)` takes `LogOrder.ASC`
  (log order, oldest first; the server default) or `LogOrder.DESC` (newest
  first); CLI `synth research-log search --order asc|desc`; MCP
  `swarms_research_log_search` forwards `order`. A cursor is bound to its
  order; replaying it under another is `cursor_order_mismatch` (400).
- Contract 1.47.0 (synth-backend `958f195b`): cursor paging and filters on
  notebook artifact, experiment and research-log lists (SYN-6066), and run
  readback `notebook_inheritance` (SYN-6068).
  - SDK: `artifacts.list_artifacts` gains keyword-only `kind`, `origin`, `q`,
    `limit` and `cursor`; `experiments.list_experiments` gains `q`, `limit` and
    `cursor`; `research_logs.search_entries` gains `q` (alias of `query`),
    `limit` and `cursor`. Pages carry `next_cursor` and `has_more`. Text
    filters match literally, including `%` and `_`. The server now returns at
    most 20 items per page by default (max 100).
  - CLI: `synth artifacts list --kind --origin --q`, `synth experiments list --q`
    and `synth research-log search --q --author-kind`, each with `--limit` and
    `--cursor`.
  - MCP: `swarms_artifacts_list`, `swarms_experiments_list` and
    `swarms_research_log_search` forward the new arguments.
  - Models: `RunSnapshot.notebook_inheritance` (`RunNotebookInheritance`,
    `RunInheritedRecord`).
- Contract 1.47.0 (synth-backend `3223ec2d`, 93 MCP tools): notebook discovery
  and the Human Artifactory across SDK, CLI and MCP.
  - SDK: `client.notebooks` (`list_notebooks`, `iter_notebooks`) and
    `client.artifactory` (`create_record`, `list_records`, `resolve_preference`,
    `get_record`, `revise_record`), sync and async, with typed
    `ArtifactoryPreference`, `ArtifactoryHypothesis` and `ArtifactoryFinding`
    payloads; the record category follows the payload type.
  - CLI: `synth notebooks list` and `synth artifactory list|get|preference|create|revise`
    with readable tables; `--file` payloads are validated before sending
    (`ArtifactoryPayloadError`, `artifactory_payload_invalid`).
  - MCP: `swarms_notebooks_list` and `swarms_artifactory_*`;
    `swarms_artifactory_record_create` defaults `origin` to `agent`.
  - Typed errors: `ArtifactoryOriginRequiresHumanCredentialError` (403) and
    `ArtifactoryRevisionConflictError` (409).
- Synth Style compliance and modularization across SDK (`synth_ai`), CLI, and MCP:
  split large CLI and helper modules below 800 lines, validate HTTP origins,
  idempotency keys, non-empty path IDs, and `--wait --timeout` before file uploads,
  sanitize validation errors with `hide_input_in_errors=True`, and align
  `synth-backend@1e3d493b` / `9b9a2f7d` (`1.43.0`) acceptance pins.

## 0.42.0 — 2026-11-24

Published to PyPI as `synth-ai==0.42.0` (pinned to Core contract 1.43.0 in [contracts/SOURCE.toml](contracts/SOURCE.toml)).

Changes below describe the Swarms release through `0.42.0`. Historical releases remain in Git history.

- Contract 1.43.0 (Core `0a0d61d3`): Track B Research & Artifacts across SDK, CLI,
  and MCP (83 MCP tools, 82 public OpenAPI operations):
  - SDK: `client.artifacts` (`ArtifactsClient` / `AsyncArtifacts`),
    `client.experiments` (`ExperimentsClient` / `AsyncExperiments`),
    `client.research_logs` (`ResearchLogsClient` / `AsyncResearchLogs`), and
    `client.swarms.review(run_id)`.
  - CLI: `synth artifacts`, `synth experiments`, `synth research-log`, and
    `synth inspect RUN --view review`.
  - MCP: `swarms_artifact_*`, `swarms_experiment_*`, `swarms_research_log_*`,
    and `swarms_run_review`.
- Contract 1.41.0–1.42.0: `parallel_workers` supports `1..32` workers per run
  and metered usage records surface `index_searches` when reported by Core
  (`/v1/index` routes stay gated with `index_not_available` until launch).
- Contract 1.40.0 (Core c17b5fd6): revoke your own MCP OAuth grant with an API key
  (SYN-5737): SDK `client.account.revoke_oauth_grant(grant_id)`, CLI
  `synth grants revoke GRANT`, MCP tool `account_oauth_grant_revoke` (`account:write`).
- Message sends retry Core's 503 `run_message_admission_pending` (SYN-5744): the
  SDK, CLI and MCP resend under the same Idempotency-Key, waiting Retry-After
  (1 s when absent, capped at 60 s) within a 120 s budget. Exhaustion raises
  `UpstreamUnavailableError` with `attempts` and `elapsed_seconds`.
- Diagnostics: `retry_suppressed` events with a typed `RetrySuppressed` when the
  deadline or an invalid `Retry-After` stops a retry (SYN-5724).
- Contract 1.39.0 (Core e9dc3a36, introduced at 1dfeed39): run messages
  (SYN-5745) and `continue_from` (SYN-5748).
  - SDK: `swarms.send_message`, `messages`/`iter_messages`, `message`,
    `follow_messages` and `wait_for_reply` (a local timeout never cancels the
    message or the run). `follow()` yields typed `run.message.*` events.
    `MessageKind`, `ManagerMessageState` and `MessageDisposition` are generated
    StrEnums; a discarded body is `BodyUnavailable(reason)`.
  - Typed refusals: `message_too_large`, `run_message_rate_limited` (Retry-After
    only when retryable), `run_not_accepting_messages`, `run_message_queue_full`,
    `messaging_unavailable`, `continue_from_not_found`,
    `continue_from_not_terminal` and `continue_from_inputs_unavailable`.
  - CLI: `synth message RUN TEXT [--kind ...]`, `synth messages RUN [--follow]`,
    `synth run --continue-from RUN`. MCP: `swarms_run_message_send`,
    `swarms_run_messages`, `swarms_run_message`, and `continue_from` on
    `swarms_run_launch`. `RunLineage` appears on the result and report.
- Contracts 1.37.0 and 1.38.0 (Core 033ca45a): `RunResult` now carries `run_id`,
  `status` (the terminal outcome: `completed`, `partial`, `failed` or
  `cancelled`) and `accounting` (the final ledger-backed `RunCharge`, always
  `final`, or `None` when Core has no accounting reader) through
  `swarms.result`, `synth result` (`--json`; human output adds `status` and
  `accounting` lines on stderr) and the `swarms_run_result` MCP tool (SYN-5637).
  A 422 `run_budget_below_call_bound` launch refusal's `Problem` carries
  `minimum_budget_micros` and `budget_floor` (`BudgetFloor`).
- Contract 1.36.1 (SYN-5667; 1.36.1 adds the public names to the contract and MCP tool descriptions): a `swarms_v2` pin takes `params.max_tasks`
  (1..4096) and `params.max_repairs_per_task` (0..32) in the SDK
  (`OptimizerParams`), the CLI (`--max-tasks`, `--max-repairs-per-task`, with
  `--optimizer swarms_v2@VERSION`) and the MCP launch tool. Public names are
  Swarms (`swarms_v2`, default) and Fork-and-Flush (`fork_flush`, experimental,
  never default); `topology_name()` and `synth families` print them.
- Contract 1.35.1: `synth login --device` and `auth.login_device` sign in on a
  machine without a browser through the OAuth device authorization grant (SYN-5680).
- Contract 1.35.0: `account.redeem_promo`, `synth promo redeem` and the
  `account_promo_redeem` MCP tool redeem a promotional code (SYN-5752). A trial
  campaign's redemption carries `trial` (plan and fixed start/end).
- Typed synchronous and asynchronous Swarms clients, CLI and MCP tools share the
  public Core contract. Files and a message launch a run; result reads preserve
  its answer, exact charge, output references and canonical attempt tree.
- The [CLI migration guide](docs/cli-migration-0.31-0.32.md) lists the grouped
  commands removed in 0.32, their replacements, and the corresponding commands
  in 0.41.
- Named `local`, `staging` and `prod` profiles select the target explicitly. The
  customer default is production; credentials remain bound to their host.
- Retryable 429 and 503 responses honor `Retry-After` with bounded jittered
  retries. Nonretryable refusals surface immediately. Queued runs expose their
  position, estimate and expiry while waiting for admission.
- Special Free requests, self-serve billing, run-limit updates and per-role
  launch choices use the same typed public API.
- Contract 1.34.0 includes queued run standing and result.md references. Source and fixture qualification do
  not establish acceptance of a deployed cohort.

- Nov 16 admits `swarms_v2` only. `fork_flush` stays a reserved public enum;
  pinned requests receive a typed refusal and experimental entries never default.

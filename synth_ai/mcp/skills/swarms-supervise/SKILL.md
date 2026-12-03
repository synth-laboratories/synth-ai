---
name: swarms-supervise
description: Supervise and steer active Cloud Swarms runs — send messages, decide approvals, update live limits with optimistic revisions, pause/resume/cancel, and continue from terminal runs.
---

# Supervising Active Cloud Swarms Runs

Use these workflows to inspect, steer, and control runs while they execute or to branch follow-up work once terminal.

## 1. Observe Progress and Objectives

- `swarms_run_get` (`run_id`): current lifecycle state, queue standing, and summary.
- `swarms_run_events` (`run_id`, `cursor`, `limit`) or `events/poll` / `events/stream` on `swarms.run.progress` (optional `objective_id` and `kinds` filters): ordered run and objective lifecycle events (`objective.created`, `objective.revised`, `objective.revision_approved`, `objective.claimed`, `objective.progress`, `objective.answered`, `objective.answer_exported`, `objective.verified`, `objective.rejected`, `objective.partial`, `objective.not_applicable`).
- `swarms_run_objectives_list` (`run_id`): complete revision-aware OEQ/DEO objective ledger, `review`, and `guidance_coverage`.
- `swarms_run_objective_get` (`run_id`, `objective_id`): full criteria, metric measurements, actor claims, independent reviewer verdicts, `verdict_history`, evidence receipts, answer export state, and bounded event history.
- `swarms_run_objective_answer` (`run_id`, `objective_id`): exact answer export state (`pending`, `available`, `superseded`, `absent`) and digest-verified answer payload when available.
- `swarms_run_tasks` (`run_id`, `cursor`, `limit`): delegated worker tasks.
- `swarms_run_sandboxes` / `swarms_run_allocation` (`run_id`): active sandboxes and role allocation.
- `swarms_run_services_list` (`run_id`, optional `resource_after`, `limit`): published private sandbox services with custody phase, probe health, accounting state, teardown state, provider absence, and bounded invocation receipts (`resource_after` pagination is decoupled from run event cursors).
- `swarms_run_trial_comparisons_list` (`run_id`, optional `resource_after`, `limit`): retained paired trial comparisons with baseline/candidate scores, terminal state (`improved`, `no_improvement`, `failed`, `timed_out`, `canceled`, `unknown_charge`), `unknown_bound_pico_usd` (never `0` cost when `cost_unknown` is true), and retained digests (`resource_after` pagination is decoupled from run event cursors).

### Interpreting Coverage, Measurements, and Claim vs Independent Verdict

- **Availability vs Empty:** `availability: "empty"` means no objectives have been written yet; a `503 objectives_unavailable` failure (or `objectives_read: "unavailable"` on `swarms_run_get`) means the read failed and must never be interpreted as zero objectives. `objectives_read: "pending"` (or a `503 run_replay_settlement_pending`, also on event reads) means Orchestra is still settling the run's replay history: nothing was read, so read again after `objectives_retry_after_ms` (or `retry_after_ms`). `objectives_read: "unsettled"` (or a `422 run_replay_epoch_unsettled`, `retryable: false`) is final: no replay epoch reproduces the run's history, `replay_epoch_candidates` names the epochs tried, and rereading answers the same.
- **Guidance Coverage:** inspect `guidance_coverage[]` for every configured `must` / `should` / `nice` guidance item (`kind: "question"` or `kind: "outcome"`):
  - `state: "covered"` maps `guidance_id` to concrete `objective_ids`.
  - `state: "declined"` carries `reason` and, for `priority: "must"`, `waiver_status` (`"pending"` until independently approved by the reviewer as `"approved"`).
- **Claim vs Independent Verdict (Verification Trail):**
  - `claims[]` (`progress` or `achievement`) are actor-reported updates and do **not** establish completion on their own.
  - On metric DEOs, platform-computed `metric_state` from signed rollout receipts is authoritative (`samples == 0` with `current: null` means **unsampled**, never a measured score of `0`).
  - Only an independent reviewer `verdict` (`decision: "verified"` vs `"partial"` or `"rejected"`) bound to the current `definition_revision` establishes verification; inspect `verdict.evidence` (SHA-256 receipt digests) and `verdict_history` alongside `revisions` to audit the full verification trail.
- **Answer Export States:** distinguish `available` (pinned `artifact_id`/`output_id`/`digest_sha256` matching `definition_revision`), `pending` (answer recorded, export artifact not yet finalized), `superseded` (objective revised after the answer), and `absent` (no answer written).

## 2. Steer with Run Messages

- Read thread: `swarms_run_messages` (`run_id`) or `swarms_run_message` (`run_id`, `message_id`).
- Send guidance: `swarms_run_message_send` (`run_id`, `body: {kind, text}`, `idempotency_key`). Requires `swarms:control`.
- Refusals:
  - `run_message_admission_pending` (503, retryable): run admission has not settled yet; retry after `Retry-After` with the **same** `idempotency_key`.
  - `run_message_queue_full` (409): wait for pending messages to drain before retrying.
  - `run_not_accepting_messages` (409): run is terminal or has no active manager queue.

## 3. Decide Pending Approvals

1. Call `swarms_run_approvals_list` (`run_id`, optional `status` filter) to inspect pending approval gates and their current revision.
2. Call `swarms_run_approval_decide` (`run_id`, `approval_id`, `body: {decision, reason?, expected_revision?}`, `idempotency_key`). Requires `swarms:control`.

## 4. Update Live Run Limits

Limits use optimistic concurrency via `revision`:
1. Read current state with `swarms_run_limits` (`run_id`) and capture `revision`.
2. Call `swarms_run_limits_update` (`run_id`, `body: {expected_revision, limits, resume?, reason?}`, `idempotency_key`). Requires `swarms:run`.
3. Recovery:
   - `limits_revision_conflict`: re-read `swarms_run_limits` and resubmit with the fresh `revision` and a new `idempotency_key`.
   - `limit_above_ceiling`: lower the requested value to or below the org/run ceiling.
   - `limit_still_reached`: when resuming a limit-paused run, raise the reached limit first (or set `resume: true` alongside the higher limit).

## 5. Pause, Resume, and Cancel

All control mutations require `swarms:control` and a fresh `idempotency_key`:
- `swarms_run_pause` (`run_id`, `idempotency_key`): pause active execution.
- `swarms_run_resume` (`run_id`, `idempotency_key`): resume a paused run (ensure any reached limit has been raised).
- `swarms_run_cancel` (`run_id`, `idempotency_key`): terminate the run; collect already-published outputs via `swarms_run_outputs`.

## 6. Continue From a Completed Run

To start follow-up work building on a finished run, pass `continue_from` in `swarms_run_preflight` and `swarms_run_launch`:
- The parent run must be terminal (`continue_from_not_terminal` otherwise).
- If retained parent inputs are unavailable (`continue_from_inputs_unavailable`), launch with explicit fresh `inputs`.

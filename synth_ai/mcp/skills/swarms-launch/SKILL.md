---
name: swarms-launch
description: Launch a Cloud Swarms run end-to-end — inspect launch choices, preflight, upload inputs, launch with launch_menu_revision and Idempotency-Key, wait, and collect results or outputs.
---

# Launching Cloud Swarms Runs

Follow this sequence to launch a run safely without wasted retries or stale-menu refusals.

## 1. Inspect Current Choices and Affordability

Call `swarms_launch_choices` (optional filters: `profile`, `maximum_charge`, `wall_time_seconds`, `parallel_workers`, `domicile_requirement`).

Retain:
- `menu_revision`: pass this as `launch_menu_revision` on preflight and launch.
- `affordability`, `roles`, `inference_profiles`, `sandbox_profiles`, and `exclusions`.

For budget floors, actor sizing, and staleness recovery, read `skill://swarms-launch/references/budget-and-choices.md`.

## 2. Upload Input Files (Optional)

- Small inline files: `swarms_upload_file` (`body: {name, media_type, content}`, `idempotency_key`).
- Larger files (up to 16 MiB): `swarms_upload_create` (`body: {name, media_type, size_bytes, digest_sha256}`, `idempotency_key`), upload bytes to the returned PUT URL, then call `swarms_upload_finalize` (`upload_id`, `idempotency_key`).
- Local stdio MCP only: when started with `--upload-root`, `swarms_upload_directory` uploads the granted directory with per-file retry custody.
- Reference returned `file_id` values in `body.inputs` when launching.

## 3. Structure Guidance for Mixed OEQ + Metric DEO Objectives (Optional)

Before attaching `body.guidance`, verify `supports_guidance == true` for your selected profile via `swarms_profiles_list` (supported on `swarms-v2`; refused with `guidance_unsupported_for_profile` on `fork-flush`).

Combine open-ended questions (`kind: "question"`, becoming OEQ objectives with exported answers) and directed empirical outcomes (`kind: "outcome"` with `metric`, becoming metric DEO objectives measured by signed rollout receipts). Each item carries `id`, `kind` (`"question"`, `"outcome"`, or `"any"`), `priority` (`"must"`, `"should"`, or `"nice"`), and `text`, plus optional `evidence`, `acceptance`, and `metric` (`{name, direction: "maximize"|"minimize", target, source: "rollout_score"}`):

```json
{
  "message": "Investigate why reward plateaus on seed 0 and improve mean rollout_score to >= 0.85.",
  "guidance": [
    {
      "id": "root_cause",
      "kind": "question",
      "priority": "must",
      "text": "Explain why the starter policy stalls on seed 0 with exact file/rollout evidence.",
      "evidence": "Cite exact rollout receipts and diffed policy paths."
    },
    {
      "id": "score_target",
      "kind": "outcome",
      "priority": "must",
      "text": "Reach mean rollout_score >= 0.85 across the pinned evaluation seeds.",
      "acceptance": "Verified by signed Rhodes rollout receipts.",
      "metric": {
        "name": "rollout_score",
        "direction": "maximize",
        "target": 0.85,
        "source": "rollout_score"
      }
    }
  ]
}
```

## 4. Preflight Before Spending

Call `swarms_run_preflight` with the exact `body` you intend to launch (`message`, `limits`, plus optional `profile`, `role_assignments`, `launch_menu_revision`, `inputs`, `guidance`, `resources`, `routing`, `domicile_requirement`, `labels`, `continue_from`).

- Check `admissible == true`.
- If `admissible == false`, fix every code in `refusals` before calling `swarms_run_launch`.

## 5. Launch with `launch_menu_revision` and `Idempotency-Key`

Call `swarms_run_launch` with:
- `idempotency_key`: unique caller-chosen key (1-128 ASCII chars, maps to `Idempotency-Key`).
- `body.message`: clear goal and acceptance criteria.
- `body.limits`: at minimum `maximum_charge` (`{amount, currency: "USD"}`) and `wall_time_seconds`; optionally `parallel_workers`.
- `body.launch_menu_revision`: the `menu_revision` from `swarms_launch_choices`.

Idempotency discipline:
- Replay the **same** `idempotency_key` only after an uncertain transport failure with the identical body.
- Never reuse a key with a modified body (`idempotency_key_reused`).
- After any server refusal (4xx), fix the cause and mint a **new** `idempotency_key`.

## 6. Wait and Collect Objectives, Answers, and Outputs

1. Poll with `swarms_run_wait` (`run_id`, optional `timeout_seconds`) or stream/poll `swarms.run.progress` via `events/stream` / `events/poll` (with optional `objective_id` and `kinds` filters). A timeout outcome means the run is still active — wait again or inspect via `swarms_run_get` / `swarms_run_events`.
2. Inspect structured objectives and guidance coverage via `swarms_run_objectives_list` (`run_id`) and the full verification trail (criteria, metric measurements, actor claims, independent reviewer verdicts, `verdict_history`, evidence receipts, and revision history) via `swarms_run_objective_get` (`run_id`, `objective_id`).
3. For OEQ or answered objectives, read the digest-verified answer and export state (`pending`, `available`, `superseded`, `absent`) via `swarms_run_objective_answer` (`run_id`, `objective_id`).
4. Once terminal, call `swarms_run_result` (`run_id`) for `status`, `answer`, `answer_output`, `accounting`, `charge`, `lineage`, and `attempt_tree`.
5. Enumerate files with `swarms_run_outputs` (`run_id`). Read bounded output bytes with `swarms_run_output_content` pinning `run_id`, `output_id`, `revision_id`, and `digest_sha256`.
6. If the run failed, inspect `swarms_run_report` (`run_id`).

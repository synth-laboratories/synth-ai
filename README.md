# synth-ai

Typed Python 3.11+ client for the Synth public API v1. The current published version is listed on [PyPI](https://pypi.org/project/synth-ai/). The SDK source declares its version in [`pyproject.toml`](https://github.com/synth-laboratories/synth-ai/blob/dev/pyproject.toml) and its Core contract pin in [`contracts/SOURCE.toml`](https://github.com/synth-laboratories/synth-ai/blob/dev/contracts/SOURCE.toml).

Only the latest release is supported; upgrade with `pip install -U synth-ai`.

Start with the [quickstart](https://github.com/synth-laboratories/synth-ai/blob/dev/docs/quickstart.md) (SDK, CLI and MCP) and the
[error guide](https://github.com/synth-laboratories/synth-ai/blob/dev/docs/errors.md).

1. Install the qualified package: `pip install synth-ai`.
2. Sign in: `synth login`.
3. Launch and wait for a run:

```python
from synth_ai import SynthClient

with SynthClient() as client:
    run = client.swarms.run("Compare retrieval methods", budget="2.00")
    print(run.run_id, run.state)
    result = client.swarms.result(run)  # the final answer, its source and the charge
    print(result.answer)
```

Set `SYNTH_API_KEY` and optionally `SYNTH_API_BASE_URL`.
`AsyncSynthClient` provides the same methods with `await`.

`pip install synth-ai[mcp]` adds the `synth-ai-mcp` stdio server.
The `synth` command line is documented in [docs/cli.md](https://github.com/synth-laboratories/synth-ai/blob/dev/docs/cli.md).

Upload a task file and include its immutable reference at launch:

```python
from synth_ai.models import InputFile, RunInputs

with SynthClient() as client:
    file = client.swarms.upload_file("task.md")
    run = client.swarms.run(
        "Follow the uploaded task", budget="2.00",
        inputs=RunInputs(files=[InputFile(
            file_id=file.file_id,
            revision_id=file.revision_id,
            digest_sha256=file.digest_sha256,
        )]),
    )
```

Uploads accept binary files with bounded ASCII media types, at most 16 MiB per
file and 64 MiB per launch, with at most 10,000 references. `upload_text` and MCP `swarms_upload_file`
accept up to 32 KiB inline. `synth upload task.md` uses
the full upload protocol. Pool resources use the public selector `pool`.
`upload_directory` preserves relative names through that same protocol; see
[directory uploads](https://github.com/synth-laboratories/synth-ai/blob/dev/docs/swarms.md#directory-uploads) for snapshot and recovery semantics.
`update_labels(run_id, labels, expected_revision=...)` refuses stale revisions.


Choose a published run profile. Omit `profile` to let Core use its default.

```python
with SynthClient() as client:
    print(client.swarms.profiles())
    run = client.swarms.run("Solve this task", budget="2.00", profile="swarms-v2")
```

```sh
synth profiles
synth run "Solve this task" --budget 2.00 --profile swarms-v2 --wait
synth profiles --research-task published-task
synth logs RUN_ID -f
synth download RUN_ID -o results/
```

The catalog reports each profile's description, revision, supported routing and
caller-specific availability. Research profiles require a published task and
its approval. Every run retains its exact resolved profile in `run.profile`.
New configurations are published profiles; arbitrary actor overrides are not
part of the public API.

See [Swarms](https://github.com/synth-laboratories/synth-ai/blob/dev/docs/swarms.md) for routing, lifecycle, `parallel_workers` (1..32), and transfer details.
Version 0.29.0 replaces the public `program`, `method` and `profile_overrides`
launch fields with `profile` and, for research profiles, `research_task`.

Research notebooks, interactive artifacts, multi-arm experiments, and run review
share the same typed OpenAPI 1.43.0 contract across SDK (`client.artifacts`,
`client.experiments`, `client.research_logs`, `client.swarms.review`), CLI
(`synth artifacts`, `synth experiments`, `synth research-log`,
`synth inspect RUN --view review`), and MCP (`swarms_artifact_*`,
`swarms_experiment_*`, `swarms_research_log_*`, `swarms_run_review`).
Notebook discovery and the Human Artifactory (typed preferences, hypotheses and
findings with revisions) are `client.notebooks` and `client.artifactory`,
`synth notebooks` and `synth artifactory`, and `swarms_notebooks_list` and
`swarms_artifactory_*`.
Metered usage records preserve `index_searches` when reported by Core.

Index search (`synth-index-search-v1`) is `client.index`, `synth index ...` and the
`index_*` MCP tools: Fast `search` (ranked hits with exact `ctr_`/`rev_` references),
Deep `start`/`get`/`result`/`wait`/`cancel`, and exact-source `contents`. Every POST
sends an Idempotency-Key; when you omit one the SDK mints a UUID and returns it as
`IndexKeyed.idempotency_key`, so resending with that key replays a lost reply. Money
is a decimal string, and a Deep `insufficient_evidence` result has `answer` None.
Each Fast highlight is an `IndexHighlight` whose `extent` (`IndexHighlightExtent`)
is `whole_chunk`, `window` (a bounded window inside a longer chunk: read the rest with
`contents`) or `unrecorded` (stored before extents were reported). A completed Deep
result carries `review_state`: `result` raises `IndexResultReviewPendingError` (a
not-ready refusal `wait` polls through) until the Monitor delivery review decides, then
answers or raises `IndexResultWithheldError` / `IndexResultReviewUnavailableError`.
An unknown `extent` or `review_state` raises `ResponseContractError`; nothing is dropped.
Keys need `index:read` (capabilities, status, result) and `index:search` (Fast, Deep,
cancel, contents); default-minted keys carry neither, so mint with
`scopes=[..., *synth_ai.INDEX_SCOPES]`. Direct Index charges appear in usage as
`by_source.index` and on each record's `index` object.
Refusals are typed (`IndexQuotaExceededError`, `IndexResultNotReadyError`,
`IndexResultUnavailableError`, ...). Until Core opens the Index exposure gate the
routes answer `index_not_available`. The legacy `/api/v1/index` API is retired
(`index_api_retired`); there is no compatibility client.

```python
with SynthClient() as client:
    fast = client.index.search("contrastive loss ablation", result_count=5)
    deep = client.index.start("Does section 4 support the claim?", maximum_charge="0.50")
    result = client.index.wait(deep.value.search_id)
    for hit in fast.value.result.hits:
        for highlight in hit.highlights:
            print(hit.rank, highlight.extent, highlight.text)
```

Since 0.31.0, the SDK uses strict, frozen records, named nested models, and enum values.
Use `CompletionMilestone.FINISHED` for a fully settled wait, `run.finished` to
inspect it, and `run.known_state` when a known state enum is useful. Unknown server
states remain available as `run.state`. See [typing and protocol standards](https://github.com/synth-laboratories/synth-ai/blob/dev/docs/protocols.md)
for migration details and the `ty`/Ruff checks.

To check the documented SDK, CLI and stdio MCP examples locally, use a Python
environment with the SDK's development dependencies and MCP extra:

```sh
python scripts/check_quickstart_examples.py --wheel PATH --wheel-sha256 SHA256 --output RECEIPT.json
```

Use the SHA-256 from the selected wheel's qualification receipt. The command
loads the wheel directly, checks its generated contract against this checkout,
and runs the examples and error checks against a loopback fixture.

For release qualification, `python scripts/quickstart_smoke.py --execute --fixture-org ORG_ID --cohort-file COHORT.json --output PATH`
exercises SDK, CLI and stdio MCP against an explicitly configured API. It has
three $4 run caps ($12 aggregate), retains mutation and cancellation identities,
and requires `--resume` with the same receipt after an interruption. Add
`--cancel-outstanding` to reconcile known runs without admitting new ones. A
launch with an unknown run ID must be reconciled using its retained key. Use a
dedicated test organization; uploaded fixtures require separate disposition.
The cohort file's digest binds the receipt but does not attest what is deployed.
Record the spend reservation and actual charges in the release ledger before and
after use. This opt-in smoke does not establish hosted MCP OAuth, provider-invoice
finality, load or capacity acceptance, and must not run automatically in CI without
shared budget admission.

Runnable workflows are in [examples](https://github.com/synth-laboratories/synth-ai/blob/dev/examples/README.md); [protocol details](https://github.com/synth-laboratories/synth-ai/blob/dev/docs/protocols.md) define compatibility, recovery, pagination and diagnostic guarantees.

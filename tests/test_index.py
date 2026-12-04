"""Index SDK: synth-backend goldens, keyed replay, Retry-After waits, typed refusals (SYN-6214)."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel, JsonValue

from synth_ai import (
    INDEX_SCOPES,
    IndexApiRetiredError,
    IndexBudgetError,
    IndexCapabilityRefusedError,
    IndexDeadlineExceededError,
    IndexDeepCapacityExhaustedError,
    IndexDeepCapacityRefusedError,
    IndexDeepDeadlineBelowMinimumError,
    IndexDeepMaxChargeBelowMinimumError,
    IndexDeepOrgShareExhaustedError,
    IndexDeepPausedError,
    IndexErrorCode,
    IndexIdempotencyConflictError,
    IndexMonitorUnavailableError,
    IndexNotAvailableError,
    IndexQuotaExceededError,
    IndexRequestRefusedError,
    IndexResultNotReadyError,
    IndexResultReviewPendingError,
    IndexResultReviewUnavailableError,
    IndexResultUnavailableError,
    IndexResultWithheldError,
    IndexRetrievalUnavailableError,
    IndexScopeMissingError,
    IndexSearchNotFoundError,
    IndexSourceNotFoundError,
    IndexSourceSupersededError,
    IndexUnavailableError,
    IndexUpstreamRefusedError,
    IndexWaitTimeoutError,
)
from synth_ai._generated.models import (
    IndexCapabilities,
    IndexContents,
    IndexDeepAnswered,
    IndexDeepInsufficientEvidence,
    IndexFastMatched,
    IndexFastNoMatch,
    IndexFastSearchResult,
    IndexSearchResult,
    IndexSearchStatus,
    Problem,
    ProblemOperationClass,
    ProblemRateWindow,
    ProblemUpstreamService,
    Scope,
    UsageIndex,
    UsageIndexClass,
    UsageSummaryBySource,
)
from synth_ai._generated.operations import GATED_OPERATIONS, OPERATIONS
from synth_ai._transport import RetryPolicy, Transport
from synth_ai.errors import (
    ForbiddenError,
    InvalidRequestError,
    RateLimitedError,
    ResponseContractError,
    SwarmsAPIError,
    UpstreamUnavailableError,
)
from synth_ai.index import AsyncIndex
from synth_ai.index_errors import IndexAPIError, index_error

GOLDEN = Path(__file__).parent / "fixtures" / "index_golden"
SEARCH_ID = "isr_AQIDBAUGBwgJCgsMDQ4PEA"
PLACEHOLDERS = {
    "TIME": "2026-12-02T05:00:00Z",
    "isr_ID": SEARCH_ID,
    "iop_ID": "iop_ERITFBUWFxgZGhscHR4fIA",
    "irc_ID": "irc_ISIjJCUmJygpKissLS4vMA",
}
SUCCESS_MODELS: dict[str, type[BaseModel]] = {
    "capabilities": IndexCapabilities,
    "capabilities_after_fast": IndexCapabilities,
    "contents": IndexContents,
    "deep_admitted_default_cap": IndexSearchStatus,
    "deep_admitted_held": IndexSearchStatus,
    "deep_cancelled_status": IndexSearchStatus,
    "deep_cancelling": IndexSearchStatus,
    "deep_failed_upstream_status": IndexSearchStatus,
    "deep_status_queued": IndexSearchStatus,
    "deep_answered": IndexSearchResult,
    "deep_no_answer_null_settled": IndexSearchResult,
    "fast_matched": IndexFastSearchResult,
    "fast_no_match_empty_hits": IndexFastSearchResult,
}
REFUSALS: dict[str, type[SwarmsAPIError]] = {
    "fast_quota_429": IndexQuotaExceededError,
    "deep_idempotency_conflict_409": IndexIdempotencyConflictError,
    "deep_result_not_ready_409": IndexResultNotReadyError,
    "deep_cancelled_result_410": IndexResultUnavailableError,
    "fast_failed_503": IndexUnavailableError,
    "scope_missing_403": IndexScopeMissingError,
    "search_not_found_404": IndexSearchNotFoundError,
    "idempotency_key_required_400": InvalidRequestError,
    "invalid_request_422": InvalidRequestError,
}


def _fill(value: JsonValue) -> JsonValue:
    if isinstance(value, dict):
        return {key: _fill(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_fill(item) for item in value]
    if isinstance(value, str):
        return PLACEHOLDERS.get(value, value)
    return value


def golden(name: str) -> tuple[int, dict[str, JsonValue]]:
    raw = json.loads((GOLDEN / f"{name}.json").read_text())
    body = _fill(raw["body"])
    status = raw["status_code"]
    assert isinstance(body, dict) and isinstance(status, int)
    return status, body


def index(
    handler,
    *,
    sleeps: list[float] | None = None,
    clock: list[float] | None = None,
    attempts: int = 1,
):
    now = clock if clock is not None else [0.0]

    async def fake_sleep(seconds: float) -> None:
        if sleeps is not None:
            sleeps.append(seconds)
        now[0] += seconds

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    transport = Transport(
        "https://example.test",
        "fixture",
        client=client,
        retry_policy=RetryPolicy(attempts=attempts),
        sleep=fake_sleep,
        clock=lambda: now[0],
    )
    return AsyncIndex(transport)


INDEX_OPERATION_IDS = frozenset(
    {
        "getIndexCapabilities",
        "searchIndex",
        "createIndexSearch",
        "getIndexSearch",
        "getIndexSearchByReceipt",
        "getIndexSearchByRequest",
        "getIndexSearchResult",
        "cancelIndexSearch",
        "readIndexContents",
    }
)


def test_the_nine_index_operations_are_implemented_not_gated():
    # Core contract 1.47.0 at the mcp-hosted head: the Index operations are
    # implemented (hosted /mcp lists them); exposure stays a server-side gate.
    assert not GATED_OPERATIONS
    assert set(OPERATIONS) >= INDEX_OPERATION_IDS
    keyed = {
        name for name in INDEX_OPERATION_IDS if OPERATIONS[name]["idempotency"] == "domain_key"
    }
    assert keyed == {"searchIndex", "createIndexSearch", "cancelIndexSearch", "readIndexContents"}


def test_every_golden_is_vendored_and_classified():
    names = {path.stem for path in GOLDEN.glob("*.json")}
    assert len(names) == 22
    assert names == set(SUCCESS_MODELS) | set(REFUSALS)


@pytest.mark.parametrize("name", sorted(SUCCESS_MODELS))
def test_golden_round_trips_through_sdk_model(name):
    status, body = golden(name)
    assert status in {200, 202}
    parsed = SUCCESS_MODELS[name].model_validate(body)
    # Optional fields the server omits (`superseded`) stay omitted; explicit nulls round-trip.
    assert parsed.model_dump(mode="json", exclude_unset=True) == body


def test_insufficient_evidence_answer_is_null_not_coerced():
    _, body = golden("deep_no_answer_null_settled")
    parsed = IndexSearchResult.model_validate(body)
    assert isinstance(parsed.result, IndexDeepInsufficientEvidence)
    assert parsed.result.answer is None
    assert parsed.result.citations == []
    assert parsed.receipt.customer_charge is not None
    assert parsed.receipt.customer_charge.amount == "0.00"


def test_answered_and_fast_union_members_are_exact():
    _, answered = golden("deep_answered")
    result = IndexSearchResult.model_validate(answered).result
    assert isinstance(result, IndexDeepAnswered)
    assert result.answer.claims[0].citations[0].text == "méthode"
    _, matched = golden("fast_matched")
    assert isinstance(IndexFastSearchResult.model_validate(matched).result, IndexFastMatched)
    _, empty = golden("fast_no_match_empty_hits")
    no_match = IndexFastSearchResult.model_validate(empty).result
    assert isinstance(no_match, IndexFastNoMatch)
    assert no_match.hits == []


def test_money_stays_a_decimal_string():
    _, body = golden("deep_admitted_default_cap")
    receipt = IndexSearchStatus.model_validate(body).receipt
    assert receipt.maximum_charge.amount == "0.50"
    assert isinstance(receipt.maximum_charge.amount, str)
    _, caps = golden("capabilities")
    prices = IndexCapabilities.model_validate(caps).prices
    assert prices.fast_search.amount == "0.004"
    assert prices.deep_supplier_multiplier == "1.5"


def test_capabilities_report_live_windows_per_class():
    _, before = golden("capabilities")
    _, after = golden("capabilities_after_fast")
    b = IndexCapabilities.model_validate(before)
    a = IndexCapabilities.model_validate(after)
    assert b.rate_usage.fast.minute.used == 0
    assert a.rate_usage.fast.minute.used == 1
    assert a.rate_usage.fast.minute.remaining == a.rate_limits.fast.minute - 1
    assert a.rate_usage.deep.day.used == 0
    assert a.rate_usage.fast.hour.reset_at == "2026-12-02T05:00:00Z"


async def test_search_mints_a_key_and_replays_it_after_a_lost_reply():
    _, body = golden("fast_matched")
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) == 1:
            raise httpx.ReadTimeout("reply lost", request=request)
        return httpx.Response(200, json=body)

    client = index(handle)
    with pytest.raises(SwarmsAPIError) as lost:
        await client.search("hello world", result_count=5)
    key = lost.value.idempotency_key
    assert key is not None and len(key) == 36
    replay = await client.search("hello world", result_count=5, idempotency_key=key)
    assert replay.idempotency_key == key
    assert [r.headers["Idempotency-Key"] for r in seen] == [key, key]
    assert json.loads(seen[1].content) == {"query": "hello world", "result_count": 5}
    assert seen[1].url.path == "/v1/index/search"
    assert isinstance(replay.value.result, IndexFastMatched)


async def test_start_sends_decimal_money_and_returns_the_key():
    _, body = golden("deep_admitted_held")
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(202, json=body, headers={"Location": "/v1/index/searches/x"})

    admitted = await index(handle).start("q", maximum_charge=Decimal("1.25"), deadline_seconds=150)
    assert admitted.value.receipt.hold_state == "held"
    assert seen[0].headers["Idempotency-Key"] == admitted.idempotency_key
    assert json.loads(seen[0].content) == {
        "query": "q",
        "limits": {
            "maximum_charge": {"amount": "1.25", "currency": "USD"},
            "deadline_seconds": 150,
        },
    }
    with pytest.raises(TypeError):
        await index(handle).start("q", maximum_charge=0.5)  # type: ignore[arg-type]


async def test_wait_honors_retry_after_then_returns_the_result():
    _, not_ready = golden("deep_result_not_ready_409")
    _, done = golden("deep_answered")
    replies = [(409, not_ready, {"Retry-After": "3"}), (409, not_ready, {}), (200, done, {})]
    paths: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        status, body, headers = replies.pop(0)
        return httpx.Response(status, json=body, headers=headers)

    sleeps: list[float] = []
    result = await index(handle, sleeps=sleeps).wait(SEARCH_ID, poll_seconds=1.5)
    assert isinstance(result.result, IndexDeepAnswered)
    assert sleeps == [3.0, 1.5]
    assert set(paths) == {f"/v1/index/searches/{SEARCH_ID}/result"}


async def test_wait_is_bounded_and_clamps_retry_after():
    _, not_ready = golden("deep_result_not_ready_409")

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(409, json=not_ready, headers={"Retry-After": "120"})

    sleeps: list[float] = []
    with pytest.raises(IndexWaitTimeoutError) as timed_out:
        await index(handle, sleeps=sleeps).wait(SEARCH_ID, timeout_seconds=70)
    assert timed_out.value.search_id == SEARCH_ID
    assert sleeps == [30.0, 30.0, 10.0]


async def test_wait_surfaces_410_unavailable():
    _, gone = golden("deep_cancelled_result_410")
    client = index(lambda request: httpx.Response(410, json=gone))
    with pytest.raises(IndexResultUnavailableError):
        await client.wait(SEARCH_ID)


@pytest.mark.parametrize("name", sorted(REFUSALS))
async def test_each_golden_refusal_raises_its_typed_error(name):
    status, body = golden(name)
    headers = {"Retry-After": "7"} if status in {409, 429} else {}
    client = index(lambda request: httpx.Response(status, json=body, headers=headers))
    with pytest.raises(REFUSALS[name]) as raised:
        await client.search("q", idempotency_key="caller-key")
    assert raised.value.code == body["code"]
    assert raised.value.idempotency_key == "caller-key"
    if name == "fast_quota_429":
        assert isinstance(raised.value, IndexQuotaExceededError)
        assert raised.value.retry_after_seconds == 7
        assert raised.value.operation_class is ProblemOperationClass.FAST
        assert raised.value.rate_window is ProblemRateWindow.MINUTE
    if name == "fast_failed_503":
        assert isinstance(raised.value, IndexUnavailableError)
        assert raised.value.search_id == SEARCH_ID


def _problem(status: int, code: str, **extra: JsonValue) -> dict[str, JsonValue]:
    return {
        "type": f"https://docs.usesynth.ai/errors/{code}",
        "title": code,
        "status": status,
        "detail": code,
        "instance": "urn:request:test",
        "code": code,
        "service": "synth-backend",
        "stage": "public_index_search",
        "outcome": "not_accepted",
        **extra,
    }


@pytest.mark.parametrize(
    ("status", "code", "extra", "kind"),
    [
        (410, "index_api_retired", {"successor": "/v1/index"}, IndexApiRetiredError),
        (402, "insufficient_credits", {}, IndexBudgetError),
        (404, "index_not_available", {}, IndexNotAvailableError),
        (404, "index_source_not_found", {}, IndexSourceNotFoundError),
        (410, "index_source_superseded", {}, IndexSourceSupersededError),
        (
            503,
            "index_deep_paused",
            {"operation_class": "deep", "retryable": True},
            IndexDeepPausedError,
        ),
        (
            503,
            "index_deep_capacity_exhausted",
            {"operation_class": "deep", "dimension": "in_flight", "retryable": True},
            IndexDeepCapacityExhaustedError,
        ),
        (
            429,
            "index_deep_org_share_exhausted",
            {"operation_class": "deep", "dimension": "org_in_flight", "retryable": True},
            IndexDeepOrgShareExhaustedError,
        ),
        (422, "index_deep_max_charge_below_minimum", {}, IndexDeepMaxChargeBelowMinimumError),
        (422, "index_deep_deadline_below_minimum", {}, IndexDeepDeadlineBelowMinimumError),
        (503, "index_scope_unavailable", {}, IndexUnavailableError),
        (
            503,
            "index_retrieval_unavailable",
            {
                "upstream_status": 503,
                "upstream_service": "synth_index",
                "upstream_code": "index_lexical_unavailable",
            },
            IndexRetrievalUnavailableError,
        ),
        (
            503,
            "index_monitor_unavailable",
            {
                "upstream_status": 503,
                "upstream_service": "openmonitor_broker",
                "upstream_code": "monitor_not_ready",
                "cause": "broker status 503",
                "retryable": True,
            },
            IndexMonitorUnavailableError,
        ),
        (
            502,
            "index_capability_refused",
            {
                "upstream_status": 401,
                "upstream_service": "synth_index",
                "upstream_code": "index_capability_expired",
            },
            IndexCapabilityRefusedError,
        ),
        (
            502,
            "index_request_refused",
            {"upstream_status": 422, "upstream_service": "synth_index", "upstream_code": "x"},
            IndexRequestRefusedError,
        ),
        (504, "index_deadline_exceeded", {"upstream_status": 504}, IndexDeadlineExceededError),
    ],
)
async def test_contract_only_refusals_are_typed(status, code, extra, kind):
    body = _problem(status, code, **extra)
    client = index(lambda request: httpx.Response(status, json=body))
    with pytest.raises(kind) as raised:
        await client.contents("ctr_" + "c" * 32, "rev_" + "d" * 32)
    if kind is IndexApiRetiredError:
        assert raised.value.successor == "/v1/index"
    if kind is IndexDeepCapacityExhaustedError:
        assert isinstance(raised.value, IndexDeepCapacityRefusedError)
        assert raised.value.operation_class == "deep"
        assert raised.value.dimension == "in_flight"
    if kind is IndexDeepOrgShareExhaustedError:
        assert isinstance(raised.value, IndexDeepCapacityRefusedError)
        assert isinstance(raised.value, RateLimitedError)
        assert raised.value.dimension == "org_in_flight"
    if kind in {IndexRetrievalUnavailableError, IndexMonitorUnavailableError}:
        assert isinstance(raised.value, IndexUnavailableError)
    if kind in {IndexCapabilityRefusedError, IndexRequestRefusedError}:
        assert isinstance(raised.value, IndexUpstreamRefusedError)
    if "upstream_service" in extra:
        assert raised.value.upstream_service is ProblemUpstreamService(extra["upstream_service"])
        assert raised.value.upstream_code == extra["upstream_code"]
    else:
        assert raised.value.upstream_service is None
        assert raised.value.upstream_code is None


def test_every_contract_index_code_is_an_index_error_code():
    """The vendored contract's Index Problem codes are a subset of the closed enum, and
    every enum member maps to its own typed refusal (no code falls back untyped).
    """
    import yaml

    document = yaml.safe_load(
        (Path(__file__).parents[1] / "contracts/synth-v1.openapi.yaml").read_text()
    )

    def codes(node: object) -> set[str]:
        if isinstance(node, dict):
            found = {
                value
                for key, value in node.items()
                if key == "code" and isinstance(value, str) and value.startswith("index_")
            }
            return found.union(*(codes(value) for value in node.values()))
        if isinstance(node, list):
            empty: set[str] = set()
            return empty.union(*(codes(value) for value in node))
        return set()

    contract = codes(document["components"])
    assert len(contract) >= 14
    assert contract <= {code.value for code in IndexErrorCode}
    for code in IndexErrorCode:
        problem = Problem.model_validate(_problem(503, code.value))
        typed = index_error(SwarmsAPIError(problem))
        assert isinstance(typed, IndexAPIError), code
        assert typed.code == code


def test_unknown_code_keeps_the_original_error():
    error = SwarmsAPIError(Problem.model_validate(_problem(500, "internal_error")))
    assert index_error(error) is error


def test_failed_search_names_its_upstream():
    _, body = golden("deep_failed_upstream_status")
    status = IndexSearchStatus.model_validate(body)
    assert status.failure_code == "agents_model_refused"
    assert status.failure_upstream_service == "agents"
    assert status.failure_upstream_status == 0
    assert status.failure_upstream_code == "model_refused"
    _, matched = golden("fast_matched")
    assert IndexFastSearchResult.model_validate(matched).failure_upstream_service is None


def test_index_scopes_split_read_from_search():
    assert INDEX_SCOPES == (Scope.INDEX_READ, Scope.INDEX_SEARCH)
    scopes = {op: OPERATIONS[op]["scope"] for op in INDEX_OPERATION_IDS}
    assert {op for op, scope in scopes.items() if scope == "index:read"} == {
        "getIndexCapabilities",
        "getIndexSearch",
        "getIndexSearchByReceipt",
        "getIndexSearchByRequest",
        "getIndexSearchResult",
    }
    assert set(scopes.values()) == {s.value for s in INDEX_SCOPES}


def test_usage_carries_the_index_source_and_record_operation():
    def totals(amount: str) -> dict[str, JsonValue]:
        money = {"amount": amount, "currency": "USD"}
        return {"charge": money, "input_tokens": 0, "output_tokens": 0, "records": 1}

    by_source = UsageSummaryBySource.model_validate(
        {k: totals("0.00") for k in ("runs", "sessions", "unattributed")}
        | {"index": totals("0.004")}
    )
    assert by_source.index.charge.amount == "0.004"
    with pytest.raises(ValueError, match="index"):
        UsageSummaryBySource.model_validate(
            {k: totals("0.00") for k in ("runs", "sessions", "unattributed")}
        )
    direct = UsageIndex.model_validate(
        {"class": "fast", "search_id": SEARCH_ID, "operation_id": None, "hosted": False}
    )
    assert direct.class_ is UsageIndexClass.FAST
    hosted = UsageIndex.model_validate(
        {"class": "source_read", "search_id": None, "operation_id": None, "hosted": True}
    )
    assert hosted.hosted


async def test_cancel_get_contents_and_capabilities_hit_the_contract_routes():
    routes = {
        ("GET", "/v1/index/capabilities"): golden("capabilities")[1],
        ("GET", f"/v1/index/searches/{SEARCH_ID}"): golden("deep_status_queued")[1],
        ("POST", f"/v1/index/searches/{SEARCH_ID}/cancel"): golden("deep_cancelling")[1],
        ("POST", "/v1/index/contents"): golden("contents")[1],
    }
    keys: dict[str, str | None] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        keys[request.url.path] = request.headers.get("Idempotency-Key")
        return httpx.Response(200, json=routes[(request.method, request.url.path)])

    client = index(handle)
    assert (await client.capabilities()).tariff_id == "index-tariff-2026-12-02"
    assert (await client.get(SEARCH_ID)).search_id == SEARCH_ID
    cancelled = await client.cancel(SEARCH_ID, idempotency_key="cancel-1")
    assert cancelled.idempotency_key == "cancel-1"
    read = await client.contents("ctr_" + "c" * 32, "rev_" + "d" * 32, max_bytes=64)
    assert (
        read.value.customer_charge.amount == "0.001"
    )  # recorded source-read tariff (synth-backend 0761ae32)
    assert keys["/v1/index/capabilities"] is None
    assert keys[f"/v1/index/searches/{SEARCH_ID}/cancel"] == "cancel-1"
    assert keys["/v1/index/contents"] == read.idempotency_key


def _review_pending() -> dict[str, JsonValue]:
    """The 202 body Core answers while the Monitor delivery review runs (SYN-6219)."""
    _, status = golden("deep_status_queued")
    return {
        **status,
        "status": "completed",
        "result_state": "available",
        "review_state": "review_pending",
        "code": "index_result_review_pending",
    }


async def test_result_202_review_pending_is_a_typed_not_ready_refusal():
    client = index(
        lambda request: httpx.Response(202, json=_review_pending(), headers={"Retry-After": "2"})
    )
    with pytest.raises(IndexResultReviewPendingError) as raised:
        await client.result(SEARCH_ID)
    assert isinstance(raised.value, IndexResultNotReadyError)
    assert raised.value.code == IndexErrorCode.RESULT_REVIEW_PENDING
    assert raised.value.retry_after_seconds == 2
    assert raised.value.review_state == "review_pending"
    assert raised.value.search_id == SEARCH_ID
    assert raised.value.problem.upstream_status == 202


@pytest.mark.parametrize(
    "body",
    [
        {key: value for key, value in _review_pending().items() if key != "code"},
        {**_review_pending(), "search_id": "not-a-search-id"},
    ],
    ids=["missing_code", "malformed_search_id"],
)
async def test_malformed_202_is_a_contract_error_not_a_result(body):
    client = index(lambda request: httpx.Response(202, json=body))
    with pytest.raises(ResponseContractError):
        await client.result(SEARCH_ID)


async def test_wait_polls_review_pending_then_returns_the_result():
    _, done = golden("deep_answered")
    done = {**done, "review_state": "available"}
    replies = [(202, _review_pending(), {"Retry-After": "2"}), (200, done, {})]

    def handle(request: httpx.Request) -> httpx.Response:
        status, body, headers = replies.pop(0)
        return httpx.Response(status, json=body, headers=headers)

    sleeps: list[float] = []
    result = await index(handle, sleeps=sleeps).wait(SEARCH_ID)
    assert isinstance(result.result, IndexDeepAnswered)
    assert result.review_state == "available"
    assert sleeps == [2.0]
    assert replies == []


@pytest.mark.parametrize(
    ("status", "code", "kind", "parents"),
    [
        (403, "index_result_withheld", IndexResultWithheldError, (ForbiddenError,)),
        (
            503,
            "index_result_review_unavailable",
            IndexResultReviewUnavailableError,
            (UpstreamUnavailableError,),
        ),
    ],
)
async def test_monitor_review_verdicts_are_final_typed_refusals(status, code, kind, parents):
    requests: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        return httpx.Response(status, json=_problem(status, code))

    client = index(handle, attempts=3)
    with pytest.raises(kind) as raised:
        await client.wait(SEARCH_ID)
    assert isinstance(raised.value, parents)
    assert not isinstance(raised.value, IndexResultNotReadyError)
    assert raised.value.code == code
    assert requests == [f"/v1/index/searches/{SEARCH_ID}/result"]


@pytest.mark.parametrize(
    ("status", "code", "kind"),
    [
        (403, "index_result_withheld", IndexResultWithheldError),
        (503, "index_result_review_unavailable", IndexResultReviewUnavailableError),
    ],
)
async def test_contents_monitor_review_refusals_are_typed(status, code, kind):
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/index/contents"
        return httpx.Response(status, json=_problem(status, code))

    with pytest.raises(kind) as raised:
        await index(handle).contents("ctr_" + "c" * 32, "rev_" + "d" * 32)
    assert raised.value.code == code

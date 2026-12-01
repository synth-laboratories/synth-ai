"""SYN-5695 J-refusal steps under load: overload (retryable 503, hosted admission
queue full) and the launch rate window.

Shares the loopback harness in journey_loopback.py; split from
test_journeys_refusals.py so each file stays under the 120 s pytest cap. The
clients honour each fixture's real `Retry-After`, so these cases wait on purpose.
"""

from __future__ import annotations

import pytest
from journey_loopback import SURFACES, example, launch_window, problem, run

from scripts.acceptance import journeys
from scripts.acceptance.journeys import Step, Verdict
from scripts.acceptance.surfaces import SurfaceName

pytestmark = pytest.mark.acceptance


@pytest.mark.parametrize("surface", SURFACES)
def test_overload_surfaces_retryable_after_bounded_retries(tmp_path, surface):
    def responder(method, path, _):
        return 503, problem("overloaded", 503, retryable=True), {"Retry-After": "1"}

    result, requests = run(surface, responder, tmp_path, Step.OVERLOAD_REFUSAL)
    assert result.verdict == Verdict.PASS, result
    assert len(requests) >= 2  # The client retried before surfacing the refusal.


ADMISSION_FULL = {"secrets": {"SYNTH_JOURNEY_OVERLOAD_MODE": "admission_queue_full"}}


@pytest.mark.parametrize("surface", SURFACES)
def test_hosted_overload_launch_refused_run_queue_full(tmp_path, surface):
    def responder(method, path, request):
        assert (method, path) == ("POST", "/v1/runs")
        # A budget below Core's call bound is refused 422 before admission.
        assert request["body"]["limits"]["maximum_charge"]["amount"] == "2.50"
        return 429, problem("run_queue_full", 429, retryable=True), {"Retry-After": "1"}

    result, requests = run(surface, responder, tmp_path, Step.OVERLOAD_REFUSAL, **ADMISSION_FULL)
    assert result.verdict == Verdict.PASS, result
    assert all(method == "POST" for method, _, _ in requests)


@pytest.mark.parametrize("surface", SURFACES)
def test_hosted_overload_uses_the_saturated_org_key(tmp_path, surface):
    def responder(method, path, request):
        assert request["bearer"] == "fixture-saturated"
        return 429, problem("run_queue_full", 429, retryable=True), {"Retry-After": "1"}

    options = {
        "secrets": {
            **ADMISSION_FULL["secrets"],
            "SYNTH_JOURNEY_OVERLOAD_API_KEY": "fixture-saturated",
        }
    }
    result, requests = run(surface, responder, tmp_path, Step.OVERLOAD_REFUSAL, **options)
    assert result.verdict == Verdict.PASS, result
    assert requests and {bearer for _, _, bearer in requests} == {"fixture-saturated"}


@pytest.mark.parametrize("surface", SURFACES)
def test_hosted_overload_rate_window_429_does_not_pass(tmp_path, surface):
    def responder(method, path, _):
        return 429, problem("rate_limit_exceeded", 429, retryable=True), {"Retry-After": "1"}

    result, _ = run(surface, responder, tmp_path, Step.OVERLOAD_REFUSAL, **ADMISSION_FULL)
    assert result.verdict == Verdict.FAIL, result
    assert result.cause == "refusal_code_unexpected"


@pytest.mark.parametrize("surface", SURFACES)
def test_hosted_overload_accepted_launch_fails_and_cancels(tmp_path, surface):
    contract = journeys.contract()
    launched = example(contract, "/v1/runs", "post", "202")
    cancel_path = next(p for p in contract["paths"] if p.endswith("/cancel") and "/runs/" in p)
    cancelled = example(contract, cancel_path, "post", "202")

    def responder(method, path, _):
        if path.endswith("/cancel"):
            return 202, cancelled, {}
        return 202, launched, {}

    result, requests = run(surface, responder, tmp_path, Step.OVERLOAD_REFUSAL, **ADMISSION_FULL)
    assert result.verdict == Verdict.FAIL, result
    assert result.cause == "refusal_expected_but_accepted"
    assert any(method == "POST" and path.endswith("/cancel") for method, path, _ in requests)


@pytest.mark.parametrize("surface", SURFACES)
def test_rate_limit_refusal_waits_retry_after_then_ends_on_pre_effect_refusal(tmp_path, surface):
    responder, state = launch_window(
        3, 2, then=(422, problem("optimizer_version_unavailable", 422), {})
    )
    result, _ = run(surface, responder, tmp_path, Step.RATE_LIMIT_REFUSAL)
    assert (result.verdict, result.cause) == (Verdict.PASS, ""), result
    probes = [at for at, body in state["posts"] if body != {}]
    reopens = state["reopens"]
    assert (
        reopens is not None and len(probes) >= 2 and probes[-1] >= reopens
    )  # retried only after reopening
    assert result.evidence[-1]["fill_statuses"] == [422, 422, 422, 429]


@pytest.mark.parametrize("surface", SURFACES)
def test_rate_limit_refusal_that_never_reopens_surfaces_typed_retryable_429(tmp_path, surface):
    responder, _ = launch_window(1, 600, then=(500, {}, {}))
    result, _ = run(surface, responder, tmp_path, Step.RATE_LIMIT_REFUSAL)
    assert result.verdict == Verdict.PASS, result
    assert result.evidence[0]["code"] == "rate_limit_exceeded"


def test_rate_limit_refusal_without_a_saturated_window_is_inconclusive(tmp_path):
    def responder(method, path, _):
        return 422, problem("invalid_launch_request", 422), {}

    result, requests = run(SurfaceName.SDK, responder, tmp_path, Step.RATE_LIMIT_REFUSAL)
    assert (result.verdict, result.cause) == (
        Verdict.INCONCLUSIVE,
        "precondition_not_met:launch_window_not_saturated",
    )
    assert len(requests) == 12

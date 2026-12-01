"""Hermetic SDK, CLI, and MCP tests for GET /v1/runs/{run_id}/services and /trial-comparisons."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import httpx
import pytest

if TYPE_CHECKING:
    from pathlib import Path

from synth_ai import (
    AsyncSynthClient,
    ChildTrialTerminalState,
    PrivateServiceAccountingState,
    PrivateServiceCustodyPhase,
    PrivateServiceInvocationState,
    PrivateServiceProbeHealth,
    PrivateServiceProviderAbsence,
    PrivateServiceTeardownState,
    RunServicesPage,
    RunTrialComparisonsPage,
    SynthClient,
    cli,
)
from synth_ai.mcp.dispatch import dispatch
from synth_ai.mcp.server import call_tool
from synth_ai.models import (
    ColdScorerReadyPayload,
    ColdScorerRefusedPayload,
    DirectSandboxPhase,
    DirectSandboxProvider,
    DirectSandboxScope,
    OwnerResourceRequest,
    RunAllocation,
    RunEvent,
    RunSandboxes,
    RunUsageAuthority,
    RunUsageCoverage,
    SandboxServiceInvokedPayload,
    SandboxServiceReadyPayload,
    SandboxServiceRefusedPayload,
    SandboxServiceRevokedPayload,
    SandboxServiceTornDownPayload,
    TrialChildReadyPayload,
    TrialChildRefusedPayload,
)

RUN_ID = "run_AAAAAAAAAAAAAAAAAAAAAA"
HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64
HEX_D = "d" * 64
SVC_1 = f"svcr_{HEX_A}"
SVC_2 = f"svcr_{HEX_B}"
TCR_1 = f"tcr_{HEX_A}"
TCR_2 = f"tcr_{HEX_B}"


def _service_payload(
    service_id: str,
    *,
    provider: str = "modal",
    custody_phase: str = "ready",
    accounting_final: bool = False,
    accounting_state: str = "pending",
    provider_absence: str = "present",
    teardown_state: str = "active",
    revoked_at: str | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "service_id": service_id,
        "resource_id": f"sbxr_{HEX_B}",
        "provider": provider,
        "owner_actor_id": "actor-planner",
        "name": "scorer",
        "port": 8080,
        "publication_status": "revoked" if revoked_at is not None else "published",
        "custody_phase": custody_phase,
        "probe_health": "unavailable" if revoked_at is not None else "unprobed",
        "accounting_final": accounting_final,
        "accounting_state": accounting_state,
        "provider_absence": provider_absence,
        "teardown_state": teardown_state,
        "created_at": "2026-12-01T10:00:00Z",
        "expires_at": "2026-12-01T10:30:00Z",
        "invocations": [
            {
                "invocation_id": f"svci_{HEX_C}",
                "service_id": service_id,
                "state": "completed",
                "result_ref": f"svrr_{HEX_D}",
                "admitted_at": "2026-12-01T10:06:00Z",
                "finished_at": "2026-12-01T10:06:02Z",
                "accounting_final": True,
                "accounting_state": "final",
            }
        ],
    }
    if revoked_at is not None:
        payload["revoked_at"] = revoked_at
    return payload


def _comparison_payload(
    comparison_id: str,
    *,
    terminal_state: str,
    total_cost_pico_usd: int | None,
    cost_used_usd: float | None,
    cost_unknown: bool,
    unknown_bound_pico_usd: int = 0,
    promoted: bool = False,
) -> dict[str, object]:
    return {
        "trial_id": comparison_id,
        "comparison_id": comparison_id,
        "parent_trial_id": "trial_pair_1",
        "parent_run_id": RUN_ID,
        "child_run_id": "trun_cand_1",
        "experiment_id": "exp-ar",
        "parent_status": "completed",
        "child_status": "failed" if cost_unknown else terminal_state,
        "terminal_state": terminal_state,
        "promotion_verdict": terminal_state,
        "promoted": promoted,
        "winner": "candidate" if promoted else None,
        "accounting_final": not cost_unknown,
        "cleanup_complete": True,
        "total_cost_pico_usd": total_cost_pico_usd,
        "cost_unknown": cost_unknown,
        "unknown_bound_pico_usd": unknown_bound_pico_usd,
        "baseline_cases": "20/20",
        "candidate_cases": "17/20",
        "objective": {"name": "reward", "direction": "maximize"},
        "limits": {"cost_used_usd": cost_used_usd, "cost_usd_max": 2.0},
        "retained_digests": {"parity_digest": HEX_A},
        "evidence_links": [
            {
                "kind": "evaluation",
                "id": "eval-1",
                "ref": "https://artifacts.example.test/e1",
                "digest_sha256": HEX_D,
            }
        ],
        "retained_at": "2026-12-01T10:15:00Z",
        "updated_at": "2026-12-01T10:15:00Z",
    }


def _service_pages_handler(seen: list[dict[str, str]]):
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(
            {
                "path": request.url.path,
                "resource_after": request.url.params.get("resource_after", ""),
                "limit": request.url.params.get("limit", ""),
            }
        )
        after = request.url.params.get("resource_after")
        if after == SVC_1:
            return httpx.Response(
                200,
                json={
                    "items": [
                        _service_payload(
                            SVC_2,
                            provider="boat",
                            custody_phase="destroyed",
                            accounting_final=True,
                            accounting_state="final",
                            provider_absence="confirmed_absent",
                            teardown_state="complete",
                            revoked_at="2026-12-01T10:20:00Z",
                        )
                    ],
                    "truncated": False,
                },
            )
        return httpx.Response(
            200,
            json={"items": [_service_payload(SVC_1)], "truncated": True, "next_after": SVC_1},
        )

    return handle


def _comparison_pages_handler(seen: list[dict[str, str]]):
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(
            {
                "path": request.url.path,
                "resource_after": request.url.params.get("resource_after", ""),
                "limit": request.url.params.get("limit", ""),
            }
        )
        after = request.url.params.get("resource_after")
        if after == TCR_1:
            return httpx.Response(
                200,
                json={
                    "items": [
                        _comparison_payload(
                            TCR_2,
                            terminal_state="unknown_charge",
                            total_cost_pico_usd=None,
                            cost_used_usd=None,
                            cost_unknown=True,
                            unknown_bound_pico_usd=750_000_000_000,
                        )
                    ],
                    "truncated": False,
                },
            )
        return httpx.Response(
            200,
            json={
                "items": [
                    _comparison_payload(
                        TCR_1,
                        terminal_state="no_improvement",
                        total_cost_pico_usd=0,
                        cost_used_usd=0.0,
                        cost_unknown=False,
                    )
                ],
                "truncated": True,
                "next_after": TCR_1,
            },
        )

    return handle


@pytest.mark.parametrize("synchronous", [False, True])
async def test_services_resource_after_pagination_and_states(synchronous: bool) -> None:
    seen: list[dict[str, str]] = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_service_pages_handler(seen))
    ) as http:
        if synchronous:
            with SynthClient(
                "fixture", base_url="https://example.test", http_client=http
            ) as client:
                page1 = client.swarms.services(RUN_ID, limit=1)
                assert page1.next_after == SVC_1
                page2 = client.swarms.services(RUN_ID, resource_after=page1.next_after, limit=1)
        else:
            async with AsyncSynthClient(
                "fixture", base_url="https://example.test", http_client=http
            ) as client:
                page1 = await client.swarms.services(RUN_ID, limit=1)
                assert page1.next_after == SVC_1
                page2 = await client.swarms.services(
                    RUN_ID, resource_after=page1.next_after, limit=1
                )

    assert isinstance(page1, RunServicesPage) and isinstance(page2, RunServicesPage)
    assert page1.truncated is True and page2.truncated is False and page2.next_after is None
    assert page1.items[0].custody_phase == PrivateServiceCustodyPhase.READY
    assert page1.items[0].probe_health == PrivateServiceProbeHealth.UNPROBED
    assert page1.items[0].accounting_state == PrivateServiceAccountingState.PENDING
    assert page1.items[0].invocations[0].state == PrivateServiceInvocationState.COMPLETED
    assert page2.items[0].provider_absence == PrivateServiceProviderAbsence.CONFIRMED_ABSENT
    assert page2.items[0].teardown_state == PrivateServiceTeardownState.COMPLETE
    assert seen == [
        {"path": f"/v1/runs/{RUN_ID}/services", "resource_after": "", "limit": "1"},
        {"path": f"/v1/runs/{RUN_ID}/services", "resource_after": SVC_1, "limit": "1"},
    ]


async def test_trial_comparisons_unknown_charge_keeps_null_cost_vs_measured_zero() -> None:
    seen: list[dict[str, str]] = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_comparison_pages_handler(seen))
    ) as http:
        async with AsyncSynthClient(
            "fixture", base_url="https://example.test", http_client=http
        ) as client:
            page1 = await client.swarms.trial_comparisons(RUN_ID, limit=1)
            page2 = await client.swarms.trial_comparisons(
                RUN_ID, resource_after=page1.next_after, limit=1
            )

    assert isinstance(page1, RunTrialComparisonsPage) and isinstance(page2, RunTrialComparisonsPage)
    zero_row = page1.items[0]
    assert zero_row.terminal_state == ChildTrialTerminalState.NO_IMPROVEMENT
    assert zero_row.cost_unknown is False
    assert zero_row.total_cost_pico_usd == 0
    assert zero_row.limits.cost_used_usd == 0.0

    unknown_row = page2.items[0]
    assert unknown_row.terminal_state == ChildTrialTerminalState.UNKNOWN_CHARGE
    assert unknown_row.cost_unknown is True
    assert unknown_row.total_cost_pico_usd is None
    assert unknown_row.limits.cost_used_usd is None
    assert unknown_row.unknown_bound_pico_usd == 750_000_000_000
    assert seen == [
        {"path": f"/v1/runs/{RUN_ID}/trial-comparisons", "resource_after": "", "limit": "1"},
        {"path": f"/v1/runs/{RUN_ID}/trial-comparisons", "resource_after": TCR_1, "limit": "1"},
    ]


def test_cli_inspect_services_and_trial_comparisons(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setenv("SYNTH_API_KEY", "fixture")
    monkeypatch.setenv("SYNTH_API_BASE_URL", "https://example.test")
    monkeypatch.setenv("SYNTH_AUTH_FILE", str(tmp_path / "credentials.json"))
    monkeypatch.setenv("SYNTH_STATE_DIR", str(tmp_path / "state"))

    svc_seen: list[dict[str, str]] = []
    http_svc = httpx.AsyncClient(transport=httpx.MockTransport(_service_pages_handler(svc_seen)))
    code = cli.main(
        [
            "inspect",
            RUN_ID,
            "--view",
            "services",
            "--resource-after",
            SVC_1,
            "--limit",
            "5",
            "--json",
        ],
        http_client=http_svc,
    )
    assert code == cli.EXIT_OK
    svc_json = json.loads(capsys.readouterr().out)
    assert svc_json["items"][0]["service_id"] == SVC_2
    assert svc_seen[-1] == {
        "path": f"/v1/runs/{RUN_ID}/services",
        "resource_after": SVC_1,
        "limit": "5",
    }

    cmp_seen: list[dict[str, str]] = []
    http_cmp = httpx.AsyncClient(transport=httpx.MockTransport(_comparison_pages_handler(cmp_seen)))
    code = cli.main(
        [
            "inspect",
            RUN_ID,
            "--view",
            "trial-comparisons",
            "--resource-after",
            TCR_1,
            "--limit",
            "2",
            "--json",
        ],
        http_client=http_cmp,
    )
    assert code == cli.EXIT_OK
    cmp_json = json.loads(capsys.readouterr().out)
    assert cmp_json["items"][0]["terminal_state"] == "unknown_charge"
    assert cmp_json["items"][0]["total_cost_pico_usd"] is None
    assert cmp_json["items"][0]["limits"]["cost_used_usd"] is None


async def test_mcp_dispatch_covers_services_and_trial_comparisons() -> None:
    async with (
        AsyncSynthClient(
            "fixture",
            base_url="https://example.test",
            http_client=httpx.AsyncClient(
                transport=httpx.MockTransport(_comparison_pages_handler([]))
            ),
        ) as mcp_cmp,
        AsyncSynthClient(
            "fixture",
            base_url="https://example.test",
            http_client=httpx.AsyncClient(
                transport=httpx.MockTransport(_service_pages_handler([]))
            ),
        ) as mcp_svc,
    ):
        dispatched = await dispatch(
            mcp_cmp,
            "listRunTrialComparisons",
            {"run_id": RUN_ID, "resource_after": TCR_1, "limit": 1},
        )
        assert isinstance(dispatched, RunTrialComparisonsPage)
        assert dispatched.items[0].total_cost_pico_usd is None
        dispatched_svc = await dispatch(
            mcp_svc,
            "listRunServices",
            {"run_id": RUN_ID, "resource_after": SVC_1, "limit": 1},
        )
        assert isinstance(dispatched_svc, RunServicesPage)
        assert dispatched_svc.items[0].service_id == SVC_2


def _sandboxes_pages_handler(seen: list[dict[str, str]], sbxr_1: str, sbxr_2: str):
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(
            {
                "path": request.url.path,
                "resource_after": request.url.params.get("resource_after", ""),
            }
        )
        after = request.url.params.get("resource_after")
        if after == sbxr_1:
            return httpx.Response(
                200,
                json={
                    "teardown": "complete",
                    "items": [],
                    "resources": {
                        "items": [
                            {
                                "resource_id": sbxr_2,
                                "provider": "modal",
                                "owner_actor_id": "actor-planner",
                                "scope": "run",
                                "phase": "destroyed",
                                "offer_id": "offer-2",
                                "created_at": "2026-12-01T10:00:00Z",
                                "expires_at": "2026-12-01T10:30:00Z",
                            }
                        ],
                        "truncated": False,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "teardown": "pending",
                "items": [],
                "resources": {
                    "items": [
                        {
                            "resource_id": sbxr_1,
                            "provider": "boat",
                            "owner_actor_id": "actor-planner",
                            "scope": "actor",
                            "phase": "ready",
                            "offer_id": "offer-1",
                        }
                    ],
                    "truncated": True,
                    "next_after": sbxr_1,
                },
            },
        )

    return handle


async def test_sandboxes_resource_after_and_direct_custody_sdk_and_mcp() -> None:
    sbxr_1 = f"sbxr_{HEX_A}"
    sbxr_2 = f"sbxr_{HEX_B}"
    seen: list[dict[str, str]] = []
    handle = _sandboxes_pages_handler(seen, sbxr_1, sbxr_2)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        with SynthClient("fixture", base_url="https://example.test", http_client=http) as sync_c:
            page1 = sync_c.swarms.sandboxes(RUN_ID)
            assert page1.resources is not None and page1.resources.next_after == sbxr_1
            assert page1.resources.items[0].provider == DirectSandboxProvider.BOAT
            assert page1.resources.items[0].scope == DirectSandboxScope.ACTOR
            assert page1.resources.items[0].phase == DirectSandboxPhase.READY
            page2 = sync_c.swarms.sandboxes(RUN_ID, resource_after=sbxr_1)
            assert page2.resources is not None and page2.resources.truncated is False
            assert page2.resources.items[0].provider == DirectSandboxProvider.MODAL

        async with AsyncSynthClient(
            "fixture", base_url="https://example.test", http_client=http
        ) as async_c:
            dispatched = await dispatch(
                async_c, "getRunSandboxes", {"run_id": RUN_ID, "resource_after": sbxr_1}
            )
            assert isinstance(dispatched, RunSandboxes)
            assert dispatched.resources is not None
            assert dispatched.resources.items[0].resource_id == sbxr_2

            tool_out = json.loads(
                await call_tool(
                    async_c, "swarms_run_sandboxes", {"run_id": RUN_ID, "resource_after": sbxr_1}
                )
            )
            assert tool_out["resources"]["items"][0]["resource_id"] == sbxr_2

    assert seen == [
        {"path": f"/v1/runs/{RUN_ID}/sandboxes", "resource_after": ""},
        {"path": f"/v1/runs/{RUN_ID}/sandboxes", "resource_after": sbxr_1},
        {"path": f"/v1/runs/{RUN_ID}/sandboxes", "resource_after": sbxr_1},
        {"path": f"/v1/runs/{RUN_ID}/sandboxes", "resource_after": sbxr_1},
    ]


def test_cli_inspect_sandboxes_resource_after(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    sbxr_1 = f"sbxr_{HEX_A}"
    sbxr_2 = f"sbxr_{HEX_B}"
    seen: list[dict[str, str]] = []
    monkeypatch.setenv("SYNTH_API_KEY", "fixture")
    monkeypatch.setenv("SYNTH_API_BASE_URL", "https://example.test")
    monkeypatch.setenv("SYNTH_AUTH_FILE", str(tmp_path / "credentials.json"))
    monkeypatch.setenv("SYNTH_STATE_DIR", str(tmp_path / "state"))
    http_cli = httpx.AsyncClient(
        transport=httpx.MockTransport(_sandboxes_pages_handler(seen, sbxr_1, sbxr_2))
    )
    code = cli.main(
        ["inspect", RUN_ID, "--view", "sandboxes", "--resource-after", sbxr_1, "--json"],
        http_client=http_cli,
    )
    assert code == cli.EXIT_OK
    cli_json = json.loads(capsys.readouterr().out)
    assert cli_json["resources"]["items"][0]["resource_id"] == sbxr_2
    assert seen == [{"path": f"/v1/runs/{RUN_ID}/sandboxes", "resource_after": sbxr_1}]


def test_allocation_usage_metadata_owner_resources_and_runtime_event_payloads() -> None:
    boat_req = OwnerResourceRequest.model_validate(
        {
            "plugin": "boat",
            "version": 1,
            "roles": ["worker"],
            "limits": {"spend_micros": 1_000_000, "boat_machine_seconds": 3600, "sandboxes": 2},
            "selection": {},
        }
    )
    modal_req = OwnerResourceRequest.model_validate(
        {
            "plugin": "modal",
            "version": 1,
            "roles": ["worker"],
            "limits": {"spend_micros": 2_000_000, "modal_sandbox_seconds": 1800, "calls": 10},
            "selection": {},
        }
    )
    assert boat_req.plugin == "boat" and modal_req.plugin == "modal"

    allocation = RunAllocation.model_validate(
        {
            "run_id": RUN_ID,
            "menu_revision": "menu_1",
            "final": True,
            "usage_authority": "settled",
            "usage_coverage": "known",
            "settled_as_of": "2026-12-01T10:30:00Z",
            "actors": [
                {
                    "actor_id": "actor-planner",
                    "role": "planner",
                    "launch": {
                        "inference": {
                            "state": "assigned",
                            "source": "explicit",
                            "profile_id": "default",
                        },
                        "sandbox": {"state": "planner_decides", "source": "explicit"},
                    },
                    "placements": [],
                    "replacements": 0,
                    "usage": {
                        "calls": 1,
                        "failed_calls": 0,
                        "charge": {"amount": "0.01", "currency": "USD"},
                        "subsidized": {"amount": "0.00", "currency": "USD"},
                        "input_tokens": 10,
                        "cached_input_tokens": 0,
                        "output_tokens": 5,
                        "reasoning_tokens": 0,
                        "model_time_ms": 120,
                    },
                    "usage_authority": "provisional_ingested",
                    "usage_coverage": "lagging_in_flight",
                    "usage_interval": {
                        "first_observed_at": "2026-12-01T10:00:00Z",
                        "last_observed_at": "2026-12-01T10:01:00Z",
                        "model_time_ms": 120,
                        "token_scope": "input_includes_cached_output_includes_reasoning",
                    },
                    "compute_metering": "metered",
                }
            ],
        }
    )
    assert allocation.usage_authority == RunUsageAuthority.SETTLED
    assert allocation.usage_coverage == RunUsageCoverage.KNOWN
    assert allocation.actors[0].usage_interval is not None
    assert allocation.actors[0].usage_interval.model_time_ms == 120

    evt_id = "evt_AAAAAAAAAAAAAAAAAAAAAA"
    event_cases: list[tuple[str, dict[str, object], type[object]]] = [
        (
            "sandbox_service.ready",
            {
                "service_id": SVC_1,
                "resource_id": f"sbxr_{HEX_B}",
                "provider": "modal",
                "owner_actor_id": "actor-planner",
                "service_name": "scorer",
                "port": 8080,
                "created_at": "2026-12-01T10:00:00Z",
                "expires_at": "2026-12-01T10:30:00Z",
            },
            SandboxServiceReadyPayload,
        ),
        (
            "sandbox_service.refused",
            {
                "operation": "create",
                "actor_id": "actor-planner",
                "refusal_code": "service_limit_exceeded",
                "refused_at": "2026-12-01T10:01:00Z",
            },
            SandboxServiceRefusedPayload,
        ),
        (
            "sandbox_service.invoked",
            {
                "service_id": SVC_1,
                "invocation_id": f"svci_{HEX_C}",
                "caller_actor_id": "actor-worker",
                "state": "completed",
                "result_ref": f"svrr_{HEX_D}",
                "admitted_at": "2026-12-01T10:02:00Z",
                "finished_at": "2026-12-01T10:02:01Z",
            },
            SandboxServiceInvokedPayload,
        ),
        (
            "sandbox_service.revoked",
            {
                "service_id": SVC_1,
                "resource_id": f"sbxr_{HEX_B}",
                "owner_actor_id": "actor-planner",
                "service_name": "scorer",
                "revoked_at": "2026-12-01T10:03:00Z",
            },
            SandboxServiceRevokedPayload,
        ),
        (
            "sandbox_service.torn_down",
            {
                "service_id": SVC_1,
                "resource_id": f"sbxr_{HEX_B}",
                "owner_actor_id": "actor-planner",
                "service_name": "scorer",
                "provider": "modal",
                "provider_absent": True,
                "settled": True,
                "torn_down_at": "2026-12-01T10:04:00Z",
            },
            SandboxServiceTornDownPayload,
        ),
        (
            "cold_scorer.ready",
            {
                "deployment_id": "dep-1",
                "pool_id": "pool-1",
                "task_id": "task-1",
                "deployment_revision": "rev-1",
                "build_digest": HEX_A,
                "package_digest": HEX_B,
                "ready_at": "2026-12-01T10:05:00Z",
            },
            ColdScorerReadyPayload,
        ),
        (
            "cold_scorer.refused",
            {
                "pool_id": "pool-1",
                "task_id": "task-1",
                "refusal_code": "build_failed",
                "stage": "package",
                "refused_at": "2026-12-01T10:06:00Z",
            },
            ColdScorerRefusedPayload,
        ),
        (
            "trial_child.ready",
            {
                "child_exec_id": f"tce_{HEX_A}",
                "parent_trial_id": "trial_pair_1",
                "experiment_id": "exp-1",
                "arm": "candidate",
                "start_receipt_id": "rcpt-1",
                "started_at": "2026-12-01T10:07:00Z",
            },
            TrialChildReadyPayload,
        ),
        (
            "trial_child.refused",
            {
                "child_exec_id": f"tce_{HEX_A}",
                "parent_trial_id": "trial_pair_1",
                "experiment_id": "exp-1",
                "arm": "baseline",
                "terminal_state": "refused",
                "refusal_code": "budget_exhausted",
                "refused_at": "2026-12-01T10:08:00Z",
            },
            TrialChildRefusedPayload,
        ),
    ]
    for idx, (kind, payload, expected_cls) in enumerate(event_cases, start=1):
        evt = RunEvent.model_validate(
            {
                "event_id": evt_id,
                "run_id": RUN_ID,
                "sequence": idx,
                "kind": kind,
                "original_kind": kind,
                "usage": None,
                "observed_at": "2026-12-01T10:00:00Z",
                "approval_id": None,
                "payload": payload,
            }
        )
        assert isinstance(evt.payload, expected_cls)

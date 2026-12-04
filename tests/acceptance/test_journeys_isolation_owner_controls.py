"""SYN-5737 owner-control and grant-revocation variants of the cross-org matrix.

The owner refuses, consumes or cannot reach its own fixture, or the foreign key holds
other scopes. Split from test_journeys_isolation_owner.py, which asserts on the
standard run, so each file stays under the 120 s cap.
"""

from __future__ import annotations

import pytest
from journey_loopback import problem, run
from journey_owner import MATRIX_SECRETS, OWNER_MUTATION_ROUTES, full_matrix_ids, staging_like

from scripts.acceptance.journeys import Secret, Step, Verdict
from scripts.acceptance.surfaces import SurfaceName

pytestmark = pytest.mark.acceptance


@pytest.mark.parametrize("surface", [SurfaceName.SDK, SurfaceName.CLI])
def test_an_owner_refusal_leaves_the_mutation_cell_unproven(contract, tmp_path, surface):
    ids = full_matrix_ids()
    result, _ = run(
        surface,
        staging_like(contract, ids, [], owner_answer=(404, problem("resource_not_found", 404), {})),
        tmp_path,
        Step.CROSS_ORG_404,
        secrets=MATRIX_SECRETS,
        foreign_ids=ids,
    )
    rows = {row["operation"]: row for row in result.evidence}
    for operation in OWNER_MUTATION_ROUTES:
        assert rows[operation]["result"] == "unproven:owner_control_resource_not_found"
        assert rows[operation]["owner_control"]["result"] == "refused"
    assert result.verdict == Verdict.INCONCLUSIVE and result.cause == "uncovered=4"


def test_a_consumed_owner_fixture_is_a_resolved_conflict(contract, tmp_path):
    ids = full_matrix_ids()
    result, _ = run(
        SurfaceName.SDK,
        staging_like(
            contract, ids, [], owner_answer=(409, problem("upload_session_closed", 409), {})
        ),
        tmp_path,
        Step.CROSS_ORG_404,
        secrets=MATRIX_SECRETS,
        foreign_ids=ids,
    )
    rows = {row["operation"]: row for row in result.evidence}
    assert rows["finalizeUpload"]["result"] == "pass"
    control = rows["finalizeUpload"]["owner_control"]
    assert control["result"] == "resolved_conflict:upload_session_closed"
    assert control["status"] == 409


def test_session_only_owner_control_without_an_owner_session_is_unproven(contract, tmp_path):
    ids = full_matrix_ids()
    secrets = {name: value for name, value in MATRIX_SECRETS.items() if name != Secret.SESSION}
    result, _ = run(
        SurfaceName.SDK,
        staging_like(contract, ids, []),
        tmp_path,
        Step.CROSS_ORG_404,
        secrets=secrets,
        foreign_ids=ids,
    )
    rows = {row["operation"]: row for row in result.evidence}
    assert rows["updateApiKey"]["result"] == "unproven:owner_session_absent"
    assert rows["updateRunLabels"]["result"] == "pass"
    assert result.verdict == Verdict.INCONCLUSIVE


def test_a_scoped_foreign_key_refused_by_grant_revocation_is_a_contract_deviation(
    contract, tmp_path
):
    ids = full_matrix_ids()
    result, _ = run(
        SurfaceName.SDK,
        staging_like(contract, ids, []),
        tmp_path,
        Step.CROSS_ORG_404,
        secrets=MATRIX_SECRETS,
        foreign_ids=ids,
        foreign_scopes=("account:write",),
    )
    row = {row["operation"]: row for row in result.evidence}["revokeOAuthGrant"]
    assert row["result"] == "pass" and row["actor_credential"] == "clerk_session"
    assert row["foreign"]["status"] == 404
    assert row["api_key_observation"] == {
        "status": 403,
        "code": "session_required",
        "required_scope": "account:write",
        "key_holds_required_scope": True,
        "finding": "contract_deviation:scoped_user_bound_api_key_refused",
        "api_key_scheme": "not_proven",
    }


def test_grant_revocation_refused_to_a_key_alone_never_passes(contract, tmp_path):
    ids = full_matrix_ids()
    secrets = {Secret.FOREIGN.value: "fixture-org-b"}
    result, _ = run(
        SurfaceName.SDK,
        staging_like(contract, ids, []),
        tmp_path,
        Step.CROSS_ORG_404,
        secrets=secrets,
        foreign_ids=ids,
    )
    row = {row["operation"]: row for row in result.evidence}["revokeOAuthGrant"]
    assert row["result"] == "unproven:uniform_403" and "api_key_observation" not in row
    assert result.verdict == Verdict.INCONCLUSIVE

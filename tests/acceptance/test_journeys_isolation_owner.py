"""SYN-5737 owner-mutation and grant-revocation cells of the standard cross-org matrix.

Shares the loopback harness in journey_loopback.py. Each driver runs the standard
staging-like matrix once per module; the owner-mutation and grant-revocation tests
assert on that one run, since both read rows of the same matrix answered by the
same responder. The variants with other answers are in
test_journeys_isolation_owner_controls.py, so each file stays under the 120 s cap.
"""

from __future__ import annotations

import pytest
from journey_loopback import SURFACES, run
from journey_owner import MATRIX_SECRETS, OWNER_MUTATION_ROUTES, full_matrix_ids, staging_like

from scripts.acceptance import journeys
from scripts.acceptance.journeys import Step, Verdict

pytestmark = pytest.mark.acceptance


@pytest.fixture(scope="module")
def standard_matrix(contract, tmp_path_factory):
    """One standard matrix run per driver: (result, owner control calls)."""
    runs = {}

    def matrix(surface):
        if surface not in runs:
            ids = {**full_matrix_ids(), "key_version": "4", "labels_revision": "9"}
            owner_calls = []
            result, _ = run(
                surface,
                staging_like(contract, ids, owner_calls),
                tmp_path_factory.mktemp(f"owner-{surface.value}"),
                Step.CROSS_ORG_404,
                secrets=MATRIX_SECRETS,
                foreign_ids=ids,
            )
            runs[surface] = (result, tuple(owner_calls))
        return runs[surface]

    return matrix


@pytest.mark.parametrize("surface", SURFACES)
def test_owner_mutations_are_covered_with_the_owner_positive_control(standard_matrix, surface):
    result, owner_calls = standard_matrix(surface)
    rows = {row["operation"]: row for row in result.evidence}
    for operation in OWNER_MUTATION_ROUTES:
        assert rows[operation]["result"] == "pass", rows[operation]
        assert rows[operation]["owner_control"]["result"] == "accepted"
        assert rows[operation]["foreign"]["status"] == 404
    assert rows["updateApiKey"]["owner_control"]["credential"] == "clerk_session"
    assert rows["finalizeUpload"]["owner_control"]["credential"] == "api_key"
    # Org A's control runs once per mutation, with the pinned concurrency values.
    assert sorted(operation for operation, _, _ in owner_calls) == sorted(OWNER_MUTATION_ROUTES)
    bodies = {operation: (bearer, body) for operation, bearer, body in owner_calls}
    assert bodies["updateApiKey"][0] == "fixture-session-a"
    assert bodies["updateApiKey"][1]["expected_version"] == 4
    assert bodies["updateRunLabels"][1]["expected_revision"] == 9
    # Denominator: every ID-bearing contract operation passes on every driver.
    results = [row["result"] for row in result.evidence]
    assert results.count("pass") == len(journeys.matrix_operations()) == 61, results
    assert result.verdict == Verdict.PASS, result.cause


@pytest.mark.parametrize("surface", SURFACES)
def test_grant_revocation_is_proven_by_session_and_the_key_refusal_is_recorded(
    standard_matrix, surface
):
    result, _ = standard_matrix(surface)
    row = {row["operation"]: row for row in result.evidence}["revokeOAuthGrant"]
    assert row["result"] == "pass" and row["actor_credential"] == "clerk_session"
    assert row["foreign"]["status"] == 404
    assert row["api_key_observation"] == {
        "status": 403,
        "code": "session_required",
        "required_scope": "account:write",
        "key_holds_required_scope": False,
        "finding": "key_lacks_required_scope",
        "api_key_scheme": "not_proven",
    }

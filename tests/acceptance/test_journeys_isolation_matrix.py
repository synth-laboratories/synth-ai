"""SYN-5695 cross-org isolation: the full ID-bearing matrix classified on every driver.

Shares the loopback harness in journey_loopback.py; split from
test_journeys_isolation.py so each file stays under the 120 s pytest cap. The CLI
case spawns one real `synth` child process per call.
"""

from __future__ import annotations

import pytest
from journey_loopback import SURFACES, matrix_ids, problem, run

from scripts.acceptance.journeys import Secret, Step, Verdict
from scripts.acceptance.surfaces import SurfaceName

pytestmark = pytest.mark.acceptance


@pytest.mark.parametrize("surface", SURFACES)
def test_cross_org_matrix_classifies_every_surface(tmp_path, surface):
    ids = matrix_ids()

    def responder(method, path, _):
        if path.startswith("/v1/api-keys"):
            return 403, problem("insufficient_scope", 403), {}  # Session-only routes.
        return 404, problem("resource_not_found", 404), {}

    result, _ = run(
        surface,
        responder,
        tmp_path,
        Step.CROSS_ORG_404,
        secrets={Secret.FOREIGN.value: "fixture-org-b"},
        foreign_ids=ids,
    )
    results = {row.get("operation"): row.get("result") for row in result.evidence}
    assert "leak" not in results.values() and "differs" not in results.values()
    assert results["getRun"] == "pass"
    assert result.verdict == Verdict.INCONCLUSIVE
    if surface != SurfaceName.CLI:
        assert results["revokeApiKey"] == "unproven:uniform_403"
    if surface == SurfaceName.MCP_STDIO:
        assert results["getRunOutputContent"] == "uncovered:output_pin_missing_or_invalid"

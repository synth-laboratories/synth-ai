"""Owner-mutation fixtures shared by the SYN-5737 owner isolation test files."""

from __future__ import annotations

from urllib.parse import urlsplit

from journey_loopback import example, matrix_ids, problem

from scripts.acceptance.journeys import Secret

# SYN-5737: the standard matrix covers the owner mutations on every driver. Org B's
# refusal counts only next to org A's own call (the positive control), and a refused
# API key is an observation, never a pass of the contract's apiKey scheme.
OWNER_MUTATION_ROUTES = {
    "updateApiKey": ("PATCH", "/v1/api-keys/{key_id}", "patch"),
    "updateRunLabels": ("PATCH", "/v1/runs/{run_id}/labels", "patch"),
    "finalizeUpload": ("POST", "/v1/uploads/{upload_id}/finalize", "post"),
    "withdrawPlanRequest": ("DELETE", "/v1/plan-requests/{request_id}", "delete"),
}
MATRIX_SECRETS = {
    Secret.FOREIGN.value: "fixture-org-b",
    Secret.FOREIGN_SESSION.value: "fixture-session-b",
    Secret.SESSION.value: "fixture-session-a",
}


def full_matrix_ids():
    return {
        **matrix_ids(),
        "message_id": "msg_" + "F" * 22,
        "output_revision_id": "rev_fixture",
        "output_digest_sha256": "a" * 64,
    }


def owner_mutation(contract, ids, method, path):
    for operation, (verb, template, _) in OWNER_MUTATION_ROUTES.items():
        if verb == method and urlsplit(path).path == template.format(**ids):
            return operation
    return None


def staging_like(contract, ids, owner_calls, *, owner_answer=None):
    """Org B: 404s by session, 403 session_required by key on session-gated routes."""

    def responder(method, path, request):
        bearer = request["bearer"]
        operation = owner_mutation(contract, ids, method, path)
        if bearer in {"fixture-admin", "fixture-session-a"}:
            assert operation is not None, f"owner called {method} {path}"
            owner_calls.append((operation, bearer, request["body"]))
            if owner_answer is not None:
                return owner_answer
            _, template, verb = OWNER_MUTATION_ROUTES[operation]
            return 200, example(contract, template, verb), {}
        if bearer == "fixture-org-b" and path.startswith(("/v1/api-keys", "/mcp/oauth/grants")):
            return 403, problem("session_required", 403), {}
        return 404, problem("resource_not_found", 404), {}

    return responder

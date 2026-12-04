import re
from pathlib import Path

import httpx
import pytest

from synth_ai import errors


@pytest.mark.parametrize(
    ("code", "status", "kind"),
    re.findall(
        r"\| `([^`]+)` \| (\d+) \| `([^`]+)` \|",
        (Path(__file__).parents[1] / "docs/errors.md").read_text(),
    ),
)
def test_documented_problem_codes_keep_typed_fields(code, status, kind):
    problem = {
        "type": "about:blank",
        "title": code,
        "status": int(status),
        "detail": code,
        "instance": "urn:request:test",
        "code": code,
        "service": "synth-backend",
        "stage": "admission",
        "outcome": "not_accepted",
    }
    response = httpx.Response(
        int(status), json=problem, request=httpx.Request("POST", "https://example.test/v1/runs")
    )
    with pytest.raises(getattr(errors, kind)) as caught:
        errors.raise_for_response(response)
    assert caught.value.problem.model_dump(exclude_unset=True) == problem


UPGRADE_PROBLEM = {
    "type": "https://docs.usesynth.ai/errors/client_upgrade_required",
    "title": "Upgrade Required",
    "status": 426,
    "detail": "synth-ai 0.31.0 is no longer supported; upgrade to 0.32.0 or newer",
    "instance": "urn:request:test",
    "code": "client_upgrade_required",
    "service": "synth-backend",
    "stage": "public_client_version",
    "outcome": "not_accepted",
    "retryable": False,
    "minimum_version": "0.32.0",
    "client_version": "0.31.0",
}


def test_upgrade_required_is_typed_and_carries_versions():
    response = httpx.Response(
        426, json=UPGRADE_PROBLEM, request=httpx.Request("GET", "https://example.test/v1/account")
    )
    with pytest.raises(errors.UpgradeRequiredError) as caught:
        errors.raise_for_response(response)
    error = caught.value
    assert isinstance(error, errors.SwarmsAPIError)
    assert not isinstance(error, errors.InvalidRequestError)
    assert error.code == "client_upgrade_required" and error.status == 426
    assert error.minimum_version == "0.32.0" and error.client_version == "0.31.0"
    assert error.problem.retryable is False


def test_upgrade_required_code_wins_without_version_members():
    problem = {
        k: v for k, v in UPGRADE_PROBLEM.items() if k not in {"minimum_version", "client_version"}
    }
    with pytest.raises(errors.UpgradeRequiredError) as caught:
        errors.raise_problem(errors.Problem.model_validate(problem))
    assert caught.value.minimum_version is None


def test_upgrade_required_is_never_retried():
    from synth_ai._retry import stream_refusal_retryable

    assert stream_refusal_retryable(errors.Problem.model_validate(UPGRADE_PROBLEM)) is False


def key_problem(code, **extra):
    return {
        "type": f"https://docs.usesynth.ai/errors/{code}",
        "title": "unauthenticated",
        "status": 401,
        "detail": "The API key was refused.",
        "instance": "urn:request:test",
        "code": code,
        "service": "synth-backend",
        "stage": "public",
        "outcome": "not_accepted",
        **extra,
    }


@pytest.mark.parametrize(
    ("code", "extra", "kind"),
    [
        ("api_key_invalid", {}, errors.ApiKeyInvalidError),
        (
            "api_key_expired",
            {
                "key_last4": "a1b2",
                "credential_name": "ci",
                "expired_at": "2026-11-30T00:00:00Z",
                "next_action": "mint a new key",
            },
            errors.ApiKeyExpiredError,
        ),
        (
            "api_key_revoked",
            {"key_last4": "c3d4", "next_action": "use the replacement key"},
            errors.ApiKeyRevokedError,
        ),
    ],
)
def test_each_api_key_refusal_code_has_its_own_unauthenticated_class(code, extra, kind):
    response = httpx.Response(
        401,
        json=key_problem(code, **extra),
        request=httpx.Request("GET", "https://example.test/v1/account"),
    )
    with pytest.raises(errors.UnauthenticatedError) as caught:
        errors.raise_for_response(response)
    error = caught.value
    assert type(error) is kind and error.code == code and error.status == 401
    others = {errors.ApiKeyInvalidError, errors.ApiKeyExpiredError, errors.ApiKeyRevokedError}
    assert not any(isinstance(error, other) for other in others - {kind})
    if isinstance(error, errors.ApiKeyRefusedError):
        assert error.key_last4 == extra["key_last4"]
        assert error.credential_name == extra.get("credential_name")
        assert error.next_action == extra["next_action"]
    else:
        assert error.problem.key_last4 is None
    if isinstance(error, errors.ApiKeyExpiredError):
        assert error.expired_at == "2026-11-30T00:00:00Z"

"""scripts/qualify_release.py binds one exact artifact and writes a receipt on failure too."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "qualify_release", ROOT / "scripts/qualify_release.py"
)
assert spec is not None and spec.loader is not None
qualify = importlib.util.module_from_spec(spec)
sys.modules["qualify_release"] = qualify  # dataclasses resolve their module
spec.loader.exec_module(qualify)


def test_substituted_wheel_fails_at_identity_and_skips_the_rest(tmp_path):
    wheel = tmp_path / "synth_ai-0.0.0-py3-none-any.whl"
    wheel.write_bytes(b"not the qualified bytes")
    out = tmp_path / "receipt"
    code = qualify.main(
        [
            "--core-checkout",
            str(tmp_path),
            "--core-revision",
            "0" * 40,
            "--out",
            str(out),
            "--wheel",
            str(wheel),
            "--expect-sha256",
            "406b5a3cfa2c5333c09212046352a79d2dcc0777d9957b5ab5bd7ef791b1c305",
        ]
    )
    receipt = json.loads((out / "qualification.json").read_text())
    assert code == 1 and receipt["verdict"] == "fail"
    assert [(s["name"], s["status"]) for s in receipt["steps"]] == [
        ("artifact_identity", "fail"),
        ("generation_and_parity", "skipped"),
        ("quality_checks", "skipped"),
        ("cohort", "skipped"),
        *((name, "skipped") for name, _ in qualify.RELEASE_TEST_STEPS),
        ("package", "skipped"),
        ("identity_after_install", "skipped"),
    ]
    assert receipt["published"] is False and receipt["tagged"] is False


def test_an_exact_wheel_requires_its_digest(tmp_path):
    with pytest.raises(SystemExit):
        qualify.main(
            [
                "--core-checkout",
                ".",
                "--core-revision",
                "x",
                "--out",
                str(tmp_path / "o"),
                "--wheel",
                str(tmp_path / "w.whl"),
            ]
        )


def test_release_test_cap_stays_the_workspace_cap():
    assert qualify.TEST_CAP_SECONDS == 120


def test_each_release_test_step_names_exactly_one_existing_file():
    names = [name for name, _ in qualify.RELEASE_TEST_STEPS]
    assert len(names) == len(set(names))
    for name, files in qualify.RELEASE_TEST_STEPS:
        assert len(files) == 1, f"{name} runs {len(files)} files under one cap"
        assert (ROOT / files[0]).is_file(), files[0]
    assert [f for _, files in qualify.RELEASE_TEST_STEPS for f in files] == list(
        qualify.RELEASE_TESTS
    )


class ScriptedRun(qualify.Qualification):
    """Only the parts tests() reads: a scripted clock and a pytest that passes."""

    def __init__(self, seconds):
        self.ticks = iter([0.0, seconds])

    def clock(self):
        return next(self.ticks)

    def run(self, step, argv, **_):
        return "1 passed\n"


def test_a_release_test_step_over_the_cap_fails():
    run = ScriptedRun(qualify.TEST_CAP_SECONDS + 1.0)
    step = qualify.Step("release_tests:test_x")
    with pytest.raises(qualify.StepFailed, match="over the 120 s cap"):
        run.tests(("tests/test_x.py",), step)
    assert step.detail["over_cap"] is True and step.detail["files"] == ["tests/test_x.py"]


def test_staging_canary_flag_appends_step_when_enabled(tmp_path):
    wheel = tmp_path / "synth_ai-0.0.0-py3-none-any.whl"
    wheel.write_bytes(b"wrong bytes")
    out = tmp_path / "receipt"
    code = qualify.main(
        [
            "--core-checkout",
            str(tmp_path),
            "--core-revision",
            "0" * 40,
            "--out",
            str(out),
            "--wheel",
            str(wheel),
            "--expect-sha256",
            "0" * 64,
            "--staging-canary",
        ]
    )
    receipt = json.loads((out / "qualification.json").read_text())
    assert code == 1 and receipt["verdict"] == "fail"
    assert receipt["steps"][-1]["name"] == "staging_canary"
    assert receipt["steps"][-1]["status"] == "skipped"
    assert receipt["staging_canary"] is None


class FakeCanaryQualification(qualify.Qualification):
    """Runs staging_canary() with synthetic 4-way hosted_journey outputs."""

    def __init__(self, out: Path, *, diverge_driver: str | None = None, origin: str | None = None):
        import argparse

        args = argparse.Namespace(
            core_checkout=out,
            core_revision="0" * 40,
            out=out,
            wheel=None,
            expect_sha256=None,
            sdk_checkout=ROOT,
            staging_canary=True,
            staging_origin=origin or "https://core-api-staging-staging-acef.up.railway.app",
            staging_mcp_url="https://core-api-staging-staging-acef.up.railway.app/mcp",
            staging_steps="off_whitelist_sku_refusal,unknown_topology_refusal",
            staging_run_id="run_test123",
        )
        super().__init__(args)
        self.diverge_driver = diverge_driver
        self.invocations: list[tuple[list[str], dict[str, str] | None]] = []

    def run(self, step, argv, *, cwd=None, env=None):
        self.invocations.append((argv, env))
        step.commands.append(argv)
        driver = argv[argv.index("--driver") + 1]
        receipt_dir = Path(argv[argv.index("--receipt-dir") + 1])
        receipt_dir.mkdir(parents=True, exist_ok=True)
        (receipt_dir / "driver-receipt.json").write_text(
            json.dumps(
                {
                    "schema": "synth.journeys.steps.v1",
                    "driver": driver,
                    "verdict": "Pass",
                    "steps": [
                        {
                            "step": "off_whitelist_sku_refusal",
                            "driver": driver,
                            "verdict": "Pass",
                        },
                        {
                            "step": "unknown_topology_refusal",
                            "driver": driver,
                            "verdict": "Pass",
                        },
                    ],
                },
                sort_keys=True,
            )
        )
        (receipt_dir / "parity_view.json").write_text(
            json.dumps(
                {
                    "schema": qualify.PARITY_VIEW_SCHEMA,
                    "driver": driver,
                    "run_id": "run_test123",
                    "state": "failed" if driver == self.diverge_driver else "completed",
                    "charge_usd": "0.50",
                    "execution_closed": True,
                    "accounting_final": True,
                    "cleanup_complete": True,
                    "attempts": [],
                },
                sort_keys=True,
            )
        )
        return json.dumps({"driver": driver, "verdict": "Pass"}) + "\n"


def test_staging_canary_verifies_four_way_parity_and_records_digest(tmp_path):
    q = FakeCanaryQualification(tmp_path)
    step = qualify.Step("staging_canary")
    q.staging_canary(step)

    drivers_invoked = [argv[argv.index("--driver") + 1] for argv, _ in q.invocations]
    assert drivers_invoked == list(qualify.STAGING_CANARY_DRIVERS)
    for argv, env in q.invocations:
        driver = argv[argv.index("--driver") + 1]
        assert ("--mcp-url" in argv) == (driver == "mcp_hosted")
        assert env is not None
        assert env["SYNTH_STAGING_API_BASE_URL"] == (
            "https://core-api-staging-staging-acef.up.railway.app"
        )

    aggregate = tmp_path / "staging-canary" / "parity_receipt.json"
    assert aggregate.is_file()
    expected_digest = qualify.sha256(aggregate)
    assert step.detail["receipt_sha256"] == expected_digest
    assert step.detail["parity_views_checked"] == 4
    assert q.staging_canary_receipt is not None
    assert q.staging_canary_receipt["receipt_sha256"] == expected_digest
    assert set(q.staging_canary_receipt["driver_receipt_sha256s"]) == set(
        qualify.STAGING_CANARY_DRIVERS
    )
    assert set(q.staging_canary_receipt["parity_view_sha256s"]) == set(
        qualify.STAGING_CANARY_DRIVERS
    )


def test_staging_canary_fails_closed_on_parity_mismatch_or_insecure_origin(tmp_path):
    diverged = FakeCanaryQualification(tmp_path / "div", diverge_driver="mcp_hosted")
    with pytest.raises(qualify.StepFailed, match="parity_view mismatch"):
        diverged.staging_canary(qualify.Step("staging_canary"))

    insecure = FakeCanaryQualification(tmp_path / "http", origin="http://127.0.0.1:8092")
    with pytest.raises(qualify.StepFailed, match="origin must use https"):
        insecure.staging_canary(qualify.Step("staging_canary"))

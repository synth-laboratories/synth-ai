"""Qualify one exact SDK artifact locally and write a receipt (pass or fail).

    uv run --extra mcp python scripts/qualify_release.py --core-checkout <core repo> \
        --core-revision <frozen sha> --out <empty receipt dir> \
        [--wheel <candidate.whl> --expect-sha256 <hex>] [--sdk-checkout <source at the wheel's commit>]

Steps, in order; the first failure stops the run and every later step is recorded
as skipped:

1. artifact identity: with --wheel, the file's SHA-256 must equal --expect-sha256
   (a substituted wheel fails here). Without --wheel, build once into an empty
   owned directory under --out and hash what was built.
2. generated-code freshness and parity: check_surface_parity, gen_contract,
   gen_sync and gen_file_limits --check from the checkout root.
3. cohort: check_cohort.py against the frozen Core revision; both `aligned` and
   `provenance_verified` must be true.
4. targeted tests: the release set (contract, public surface, stdio MCP, offline
   journeys). Its wall time is recorded against the 120 s workspace cap; the
   recorded 0.41.0 candidate took 178 s, so `over_cap` stays visible in the
   receipt rather than shortening the set.
5. package: twine check, then check_package.py --wheel on the exact file (source
   budget measured from the wheel's own contents, isolated SDK/CLI/MCP install).
6. identity after install: the wheel's SHA-256 is unchanged.

A later publisher must compare its upload bytes with `artifact.sha256`; the
current tag workflow rebuilds. This command never tags, uploads or publishes.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from collections.abc import Callable

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "synth-ai.release-qualification.v1"
STAGING_CANARY_SCHEMA = "synth-ai.staging-canary.v1"
PARITY_VIEW_SCHEMA = "synth.j1.parity_view.v1"
STAGING_CANARY_DRIVERS = ("sdk", "cli", "mcp_stdio", "mcp_hosted")
STAGING_CANARY_DEFAULT_ORIGIN = "https://core-api-staging-staging-acef.up.railway.app"
STAGING_CANARY_DEFAULT_STEPS = (
    "off_whitelist_sku_refusal",
    "unknown_topology_refusal",
    "unknown_topology_version_refusal",
)
PARITY_CANONICAL_FIELDS = (
    "run_id",
    "state",
    "charge_usd",
    "execution_closed",
    "accounting_final",
    "cleanup_complete",
    "attempts",
)
TEST_CAP_SECONDS = 120
RELEASE_TESTS = (
    "tests/test_contract.py",
    "tests/test_public_surface.py",
    "tests/test_mcp_stdio.py",
    "tests/acceptance/test_journeys_access.py",
    "tests/acceptance/test_journeys_isolation.py",
    "tests/acceptance/test_journeys_isolation_matrix.py",
    "tests/acceptance/test_journeys_isolation_owner.py",
    "tests/acceptance/test_journeys_isolation_owner_controls.py",
    "tests/acceptance/test_journeys_money.py",
    "tests/acceptance/test_journeys_refusals.py",
    "tests/acceptance/test_journeys_refusals_overload.py",
)
# One pytest step per test file, each under its own TEST_CAP_SECONDS: a step
# that ran several files would let their sum pass one cap unnoticed.
RELEASE_TEST_STEPS = tuple((f"release_tests:{Path(path).stem}", (path,)) for path in RELEASE_TESTS)
GENERATION_CHECKS = (
    ("surface_parity", ["scripts/check_surface_parity.py"]),
    ("gen_contract", ["scripts/gen_contract.py", "--check"]),
    ("gen_catalog", ["scripts/gen_catalog.py", "--check"]),
    ("gen_sync", ["scripts/gen_sync.py", "--check"]),
    ("gen_file_limits", ["scripts/gen_file_limits.py", "--check"]),
)
QUALITY_CHECKS = (
    ("ruff_check", ["ruff", "check", "synth_ai", "scripts", "tests", "examples", "typing_tests"]),
    (
        "ruff_format",
        ["ruff", "format", "--check", "synth_ai", "scripts", "tests", "examples", "typing_tests"],
    ),
    ("ty_check", ["ty", "check"]),
    ("lint_standards", [sys.executable, "scripts/lint_standards.py"]),
    ("type_contracts", [sys.executable, "scripts/check_type_contracts.py"]),
)


class StepFailed(Exception):
    pass


@dataclass
class Step:
    name: str
    status: str = "skipped"
    seconds: float = 0.0
    commands: list[list[str]] = field(default_factory=list)
    detail: dict[str, object] = field(default_factory=dict)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*arguments: str, cwd: Path = ROOT) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


class Qualification:
    # The release-test wall clock; tests substitute a scripted clock.
    clock: Callable[[], float] = staticmethod(time.monotonic)

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.out: Path = args.out
        self.steps: list[Step] = []
        self.wheel: Path | None = args.wheel
        self.wheel_sha256 = ""
        self.staging_canary_receipt: dict[str, object] | None = None
        # The source the artifact was built from; checks run there (python -m puts it first on sys.path).
        self.checkout: Path = args.sdk_checkout.resolve()

    def run(
        self,
        step: Step,
        argv: list[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> str:
        step.commands.append(argv)
        done = subprocess.run(
            argv,
            cwd=cwd or self.checkout,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            step.detail["exit"] = done.returncode
            step.detail["output_tail"] = (done.stdout + done.stderr)[-1500:]
            raise StepFailed(f"{step.name}: exit {done.returncode}")
        return done.stdout

    def identity(self, step: Step) -> None:
        if self.wheel is None:
            dist = self.out / "dist"
            dist.mkdir()
            self.run(step, ["uv", "build", "--out-dir", str(dist)])
            [self.wheel] = sorted(dist.glob("synth_ai-*.whl"))
        self.wheel_sha256 = sha256(self.wheel)
        step.detail.update(
            wheel=self.wheel.name, bytes=self.wheel.stat().st_size, sha256=self.wheel_sha256
        )
        expected = self.args.expect_sha256
        if expected is not None and expected != self.wheel_sha256:
            step.detail["expected_sha256"] = expected
            raise StepFailed("artifact_identity: wheel sha256 differs from the qualified digest")

    def generation(self, step: Step) -> None:
        for name, argv in GENERATION_CHECKS:
            self.run(step, [sys.executable, *argv])
            step.detail[name] = "pass"

    def quality(self, step: Step) -> None:
        for name, argv in QUALITY_CHECKS:
            executable = (
                str(Path(sys.executable).parent / argv[0]) if argv[0] in {"ruff", "ty"} else argv[0]
            )
            self.run(step, [executable, *argv[1:]])
            step.detail[name] = "pass"

    def cohort(self, step: Step) -> None:
        report = json.loads(
            self.run(
                step,
                [
                    sys.executable,
                    "scripts/check_cohort.py",
                    "--core-checkout",
                    str(self.args.core_checkout),
                    "--core-revision",
                    self.args.core_revision,
                ],
            )
        )
        step.detail["report"] = report
        if report.get("aligned") is not True or report.get("provenance_verified") is not True:
            raise StepFailed("cohort: aligned and provenance_verified must both be true")

    def tests(self, files: tuple[str, ...], step: Step) -> None:
        started = self.clock()
        output = self.run(step, [sys.executable, "-m", "pytest", "-q", *files])
        elapsed = round(self.clock() - started, 1)
        summary = output.strip().splitlines()[-1] if output.strip() else ""
        step.detail.update(
            files=list(files),
            summary=summary,
            wall_seconds=elapsed,
            cap_seconds=TEST_CAP_SECONDS,
            over_cap=elapsed > TEST_CAP_SECONDS,
        )
        if elapsed > TEST_CAP_SECONDS:
            raise StepFailed(f"{step.name}: {elapsed} s over the {TEST_CAP_SECONDS} s cap")

    def package(self, step: Step) -> None:
        assert self.wheel is not None
        self.run(step, ["uvx", "twine", "check", str(self.wheel)])
        # This maintained check_package (exact-wheel mode), whatever the candidate's checkout carries.
        output = self.run(
            step,
            [sys.executable, str(ROOT / "scripts/check_package.py"), "--wheel", str(self.wheel)],
            cwd=ROOT,
        )
        step.detail["check_package"] = output.strip().splitlines()[-1] if output.strip() else ""

    def identity_after(self, step: Step) -> None:
        assert self.wheel is not None
        after = sha256(self.wheel)
        step.detail["sha256"] = after
        if after != self.wheel_sha256:
            raise StepFailed("identity_after_install: wheel bytes changed during qualification")

    def staging_canary(self, step: Step) -> None:
        origin = (
            getattr(self.args, "staging_origin", None)
            or os.environ.get("SYNTH_STAGING_API_BASE_URL")
            or STAGING_CANARY_DEFAULT_ORIGIN
        ).rstrip("/")
        if urlsplit(origin).scheme != "https":
            raise StepFailed("staging_canary: origin must use https")
        mcp_url = (
            getattr(self.args, "staging_mcp_url", None)
            or os.environ.get("SYNTH_STAGING_MCP_URL")
            or f"{origin}/mcp"
        )
        if urlsplit(mcp_url).scheme != "https":
            raise StepFailed("staging_canary: mcp_url must use https")
        raw_steps = getattr(self.args, "staging_steps", None) or ",".join(
            STAGING_CANARY_DEFAULT_STEPS
        )
        selected_steps = tuple(s.strip() for s in raw_steps.split(",") if s.strip())
        if not selected_steps:
            raise StepFailed("staging_canary: at least one staging step is required")
        steps_csv = ",".join(selected_steps)
        raw_run_id = getattr(self.args, "staging_run_id", None)
        run_id = str(raw_run_id) if raw_run_id is not None else None

        canary_root = self.out / "staging-canary"
        canary_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        child_env = {**os.environ, "SYNTH_STAGING_API_BASE_URL": origin}

        drivers_record: dict[str, dict[str, object]] = {}
        driver_receipt_digests: dict[str, str] = {}
        parity_view_digests: dict[str, str] = {}
        parity_baselines: list[tuple[str, dict[str, object]]] = []
        step_verdict_baselines: list[tuple[str, dict[str, str]]] = []

        for driver in STAGING_CANARY_DRIVERS:
            driver_dir = canary_root / driver
            argv = [
                sys.executable,
                "-m",
                "scripts.acceptance.hosted_journey",
                "--journey",
                "steps",
                "--environment",
                "staging",
                "--origin",
                origin,
                "--driver",
                driver,
                "--steps",
                steps_csv,
                "--receipt-dir",
                str(driver_dir),
                "--execute",
            ]
            if driver == "mcp_hosted":
                argv.extend(["--mcp-url", mcp_url])
            if run_id is not None:
                argv.extend(["--run-id", run_id])
            self.run(step, argv, env=child_env)

            receipt_file = driver_dir / "driver-receipt.json"
            if not receipt_file.is_file():
                raise StepFailed(f"staging_canary: missing {driver}/driver-receipt.json")
            driver_digest = sha256(receipt_file)
            driver_payload = json.loads(receipt_file.read_text())
            verdict = driver_payload.get("verdict")
            if verdict != "Pass":
                raise StepFailed(f"staging_canary: driver {driver} verdict was {verdict!r}")
            step_verdicts = {
                str(item["step"]): str(item["verdict"])
                for item in driver_payload.get("steps", [])
                if isinstance(item, dict) and "step" in item and "verdict" in item
            }
            step_verdict_baselines.append((driver, step_verdicts))

            parity_file = driver_dir / "parity_view.json"
            parity_digest: str | None = None
            if parity_file.is_file():
                parity_digest = sha256(parity_file)
                parity_payload = json.loads(parity_file.read_text())
                if parity_payload.get("schema") != PARITY_VIEW_SCHEMA:
                    raise StepFailed(
                        f"staging_canary: unexpected parity_view schema for {driver}: "
                        f"{parity_payload.get('schema')!r}"
                    )
                canonical = {k: parity_payload.get(k) for k in PARITY_CANONICAL_FIELDS}
                parity_baselines.append((driver, canonical))
                parity_view_digests[driver] = parity_digest

            driver_receipt_digests[driver] = driver_digest
            drivers_record[driver] = {
                "verdict": verdict,
                "driver_receipt_path": str(receipt_file),
                "driver_receipt_sha256": driver_digest,
                "parity_view_path": str(parity_file) if parity_digest is not None else None,
                "parity_view_sha256": parity_digest,
            }

        # Verify 4-way cross-driver step verdict parity.
        first_driver, first_verdicts = step_verdict_baselines[0]
        for driver, verdicts in step_verdict_baselines[1:]:
            if verdicts != first_verdicts:
                raise StepFailed(
                    f"staging_canary: step verdict mismatch between {first_driver} and {driver}"
                )

        # Verify canonical parity_view.json agreement whenever emitted.
        if parity_baselines:
            base_driver, base_view = parity_baselines[0]
            for driver, view in parity_baselines[1:]:
                if view != base_view:
                    raise StepFailed(
                        f"staging_canary: parity_view mismatch between {base_driver} and {driver}"
                    )

        aggregate_path = canary_root / "parity_receipt.json"
        aggregate_payload = {
            "schema": STAGING_CANARY_SCHEMA,
            "origin": origin,
            "drivers": drivers_record,
            "steps": list(selected_steps),
            "parity_views_checked": len(parity_baselines),
            "parity_verified": True,
        }
        aggregate_path.write_text(json.dumps(aggregate_payload, indent=2, sort_keys=True) + "\n")
        aggregate_path.chmod(0o600)
        aggregate_digest = sha256(aggregate_path)

        step.detail.update(
            origin=origin,
            drivers=list(STAGING_CANARY_DRIVERS),
            steps=list(selected_steps),
            receipt_path=str(aggregate_path),
            receipt_sha256=aggregate_digest,
            driver_receipt_sha256s=driver_receipt_digests,
            parity_view_sha256s=parity_view_digests,
            parity_views_checked=len(parity_baselines),
        )
        self.staging_canary_receipt = {
            "enabled": True,
            "origin": origin,
            "drivers": list(STAGING_CANARY_DRIVERS),
            "steps": list(selected_steps),
            "receipt_path": str(aggregate_path),
            "receipt_sha256": aggregate_digest,
            "driver_receipt_sha256s": driver_receipt_digests,
            "parity_view_sha256s": parity_view_digests,
        }

    def execute(self) -> dict[str, object]:
        plan: list[tuple[str, Callable[[Step], None]]] = [
            ("artifact_identity", self.identity),
            ("generation_and_parity", self.generation),
            ("quality_checks", self.quality),
            ("cohort", self.cohort),
            *((name, functools.partial(self.tests, files)) for name, files in RELEASE_TEST_STEPS),
            ("package", self.package),
            ("identity_after_install", self.identity_after),
        ]
        if getattr(self.args, "staging_canary", False):
            plan.append(("staging_canary", self.staging_canary))
        failure = ""
        for name, action in plan:
            step = Step(name)
            self.steps.append(step)
            if failure:
                step.detail["reason"] = "prior step failed"
                continue
            started = time.monotonic()
            try:
                action(step)
                step.status = "pass"
            except (StepFailed, OSError, ValueError, subprocess.SubprocessError) as error:
                step.status = "fail"
                failure = str(error)
            step.seconds = round(time.monotonic() - started, 1)
        return {
            "schema": SCHEMA,
            "verdict": "fail" if failure else "pass",
            "failure": failure or None,
            "sdk_commit": git("rev-parse", "HEAD", cwd=self.checkout),
            "sdk_tree_clean": git(
                "status", "--porcelain", "--untracked-files=no", cwd=self.checkout
            )
            == "",
            "qualifier_commit": git("rev-parse", "HEAD"),
            "core_checkout": str(self.args.core_checkout),
            "core_revision": self.args.core_revision,
            "python": platform.python_version(),
            "artifact": {
                "path": str(self.wheel) if self.wheel else None,
                "name": self.wheel.name if self.wheel else None,
                "sha256": self.wheel_sha256 or None,
                "bytes": self.wheel.stat().st_size if self.wheel and self.wheel.exists() else None,
            },
            "steps": [asdict(step) for step in self.steps],
            "staging_canary": self.staging_canary_receipt,
            "published": False,
            "tagged": False,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-checkout", type=Path, required=True)
    parser.add_argument("--core-revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--expect-sha256")
    parser.add_argument("--sdk-checkout", type=Path, default=ROOT)
    parser.add_argument(
        "--staging-canary",
        action="store_true",
        help="Run 4-way SDK/CLI/MCP staging parity check and record its receipt digest.",
    )
    parser.add_argument("--staging-origin", default=None)
    parser.add_argument("--staging-mcp-url", default=None)
    parser.add_argument("--staging-steps", default=",".join(STAGING_CANARY_DEFAULT_STEPS))
    parser.add_argument("--staging-run-id", default=None)
    args = parser.parse_args(argv)
    if args.wheel is not None and args.expect_sha256 is None:
        parser.error("--wheel requires --expect-sha256: qualification binds one exact artifact")
    if args.wheel is not None:
        args.wheel = args.wheel.resolve()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    receipt = Qualification(args).execute()
    (args.out / "qualification.json").write_text(json.dumps(receipt, indent=2, sort_keys=True))
    print(json.dumps({k: receipt[k] for k in ("verdict", "failure", "artifact")}, sort_keys=True))
    return 0 if receipt["verdict"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

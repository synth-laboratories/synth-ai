"""Type-only consumer contracts. These functions are checked, never executed."""

from collections.abc import AsyncGenerator, Iterator
from contextlib import aclosing
from typing import assert_type

from pydantic import JsonValue

from synth_ai import (
    AsyncSynthClient,
    BundleMount,
    CompletionMilestone,
    CredentialPurpose,
    Image,
    RegistryCredential,
    RunServicesPage,
    RunState,
    RunTrialComparisonsPage,
    SandboxEnvironmentImage,
    SandboxVolume,
    SynthClient,
    Volume,
    VolumeMount,
)
from synth_ai._generated.models import Balance, File, RunEvent, RunSnapshot
from synth_ai.diagnostics import OperationDiagnostic
from synth_ai.errors import WaitTimeoutError
from synth_ai.models import InputFile, RunInputs, RunProfileCatalog, StreamCheckpoint


def synchronous(client: SynthClient) -> None:
    inputs = RunInputs(
        files=[InputFile(file_id="file", revision_id="revision", digest_sha256="a" * 64)]
    )
    assert inputs.files is not None
    assert_type(inputs.files[0], InputFile)
    run = client.swarms.run(
        "Solve the task",
        budget="1",
        inputs=inputs,
        optimizer="auto",
        until=CompletionMilestone.FINISHED,
    )
    assert_type(run, RunSnapshot)
    assert_type(run.known_state, RunState | None)
    assert_type(run.metadata, dict[str, JsonValue])
    assert_type(client.swarms.profiles(), RunProfileCatalog)
    assert_type(client.swarms.upload_text("task"), File)
    assert_type(client.swarms.services(run.run_id, limit=1), RunServicesPage)
    assert_type(client.swarms.trial_comparisons(run.run_id, limit=1), RunTrialComparisonsPage)
    assert_type(client.swarms.iter_events(run.run_id), Iterator[RunEvent])
    assert_type(client.swarms.follow(run.run_id, checkpoint=StreamCheckpoint()), Iterator[RunEvent])
    try:
        client.swarms.wait(run.run_id)
    except WaitTimeoutError as error:
        assert_type(error.snapshot, RunSnapshot | None)


async def asynchronous(client: AsyncSynthClient) -> None:
    assert_type(
        await client.swarms.launch("Solve the task", budget="1", optimizer="auto"), RunSnapshot
    )
    assert_type(await client.swarms.run("Solve the task", budget="1"), RunSnapshot)
    assert_type(await client.swarms.profiles(), RunProfileCatalog)
    assert_type(await client.swarms.services("run", resource_after=None), RunServicesPage)
    assert_type(
        await client.swarms.trial_comparisons("run", resource_after=None), RunTrialComparisonsPage
    )
    assert_type(await client.billing.balance(), Balance)
    assert_type(client.swarms.follow("run"), AsyncGenerator[RunEvent, None])
    async for event in client.swarms.iter_events("run"):
        assert_type(event, RunEvent)


async def managed_observation() -> None:
    checkpoint = StreamCheckpoint()
    assert_type(StreamCheckpoint.from_dict(checkpoint.to_dict()), StreamCheckpoint)
    async with (
        AsyncSynthClient("fixture") as client,
        aclosing(client.swarms.follow("run", checkpoint=StreamCheckpoint())) as events,
    ):
        async for event in events:
            assert_type(event, RunEvent)
            break


def managed_sync_client() -> None:
    with SynthClient("fixture") as client:
        assert_type(client.swarms.wait("run"), RunSnapshot)


def diagnostic_consumer(event: OperationDiagnostic) -> None:
    assert_type(event.attempts, int)
    assert_type(event.request_correlation, str | None)


async def typed_iterators(client: AsyncSynthClient) -> None:
    async for snapshot in client.swarms.iter_runs():
        assert_type(snapshot, RunSnapshot)
    async for file in client.swarms.iter_files():
        assert_type(file, File)


async def sandbox_primitives_contract(
    async_client: AsyncSynthClient, sync_client: SynthClient
) -> None:
    img = (
        Image.from_base("ubuntu:24.04")
        .apt_install("git")
        .pip_install("numpy==2.1.3")
        .uv_install("pytest==8.3.4")
        .add_bundle("art_1", "rev_1", "/workspace/data")
        .run_commands("python3 --version")
        .env({"ALPHA": "1"})
    )
    assert_type(img, Image)
    assert_type(await img.build(async_client), SandboxEnvironmentImage)
    assert_type(
        await async_client.registry_credentials.create_registry_pull("ghcr", "robot", "pw"),
        RegistryCredential,
    )
    assert_type(
        (
            await async_client.registry_credentials.list(purpose=CredentialPurpose.REGISTRY_PULL)
        ).items,
        list[RegistryCredential],
    )
    vol = await Volume.create(async_client, "scratch")
    assert_type(vol.mount("/data", read_only=True), VolumeMount)
    assert_type(BundleMount.from_artifact("art_1", "rev_1", "/opt/data"), BundleMount)
    assert_type(sync_client.volumes.create("sync-scratch"), SandboxVolume)

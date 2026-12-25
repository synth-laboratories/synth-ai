"""One transport for generated operations, with bounded same-identity retries."""

from __future__ import annotations

import asyncio
import math
import time
from contextlib import aclosing, asynccontextmanager
from typing import TYPE_CHECKING, TypeVar
from urllib.parse import quote
from uuid import uuid4

import httpx
from pydantic import BaseModel, JsonValue, RootModel, ValidationError

from ._event_stream import decode_events, validate_stream_response
from ._file_source import FileIO
from ._generated.models import RunEvent, RunMilestone, RunSnapshot, UploadGrant
from ._generated.operations import CONTRACT_MAJOR, CONTRACT_VERSION, OPERATIONS
from ._http_errors import raise_stream_error
from ._operations import OperationExecutor, OperationResult
from ._retry import SETTLEMENT_PENDING_CODE, refusal_advice, stream_refusal_retryable
from ._retry import RetryPolicy as RetryPolicy
from ._retry import retry_delay as retry_delay
from ._stream import StreamCheckpoint
from ._transfers import ArtifactTransfer
from ._validation import require_non_empty, validate_http_origin
from ._version import __version__
from ._warnings import observe_version_warnings
from .errors import (
    ClientClosedError,
    ResponseContractError,
    SwarmsAPIError,
    SynthError,
    TransportFailureError,
    local_problem,
    stream_interrupted,
)

if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        AsyncIterable,
        AsyncIterator,
        Awaitable,
        Callable,
        Mapping,
    )
    from pathlib import Path

    from .diagnostics import DiagnosticHook

T = TypeVar("T", bound=BaseModel)


def _client_channel(version: str) -> str:
    return "nightly" if ".dev" in version else "stable"


class Transport:
    def __init__(
        self,
        base_url: str,
        token: str | None,
        *,
        client: httpx.AsyncClient | None = None,
        timeout: float = 30,
        retries: int = 2,
        retry_policy: RetryPolicy | None = None,
        diagnostic_hook: DiagnosticHook | None = None,
        auth: httpx.Auth | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.base_url = validate_http_origin(base_url, allow_http_loopback=True)
        if type(retries) is not int or retries < 0 or retries > 5:
            raise ValueError("retries must be between 0 and 5")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        self.diagnostic_hook = diagnostic_hook
        # The admission-pending send retry waits through these; tests inject fakes.
        self.sleep = sleep
        self.clock = clock
        self.timeout = timeout
        self.retry_policy = retry_policy or RetryPolicy(
            attempts=retries + 1, deadline_seconds=timeout * (retries + 1)
        )
        self.token = token
        # A stored sign-in renews its token here; a key stays as `headers` sets it.
        self.auth = auth if auth is not None else httpx.Auth()
        self.client = client or httpx.AsyncClient(timeout=timeout, follow_redirects=False)
        self.owned = client is None
        self.file_io = FileIO()
        self._closed = False

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.owned:
            await self.client.aclose()

    def headers(self, auth: bool = True) -> dict[str, str]:
        if self._closed:
            raise ClientClosedError("client is closed")
        headers = {
            "Accept": "application/json",
            "User-Agent": "synth-ai/" + __version__,
            "Synth-API-Version": CONTRACT_VERSION,
            "Synth-API-Major": str(CONTRACT_MAJOR),
            "X-Synth-Client": (
                f"synth-ai/{__version__}; contract={CONTRACT_VERSION}; "
                f"channel={_client_channel(__version__)}; capabilities=allocation-v2"
            ),
            "X-Request-Id": str(uuid4()),
        }
        if auth:
            if (
                self.token is None
                or not self.token.strip()
                or any(c in self.token for c in "\r\n\0")
            ):
                raise SynthError("Set SYNTH_API_KEY or run synth login")
            headers["Authorization"] = "Bearer " + self.token
        return headers

    async def invoke(
        self,
        operation_id: str,
        *,
        path: Mapping[str, str] | None = None,
        query: Mapping[str, str | int | float | bool | list[str] | None] | None = None,
        body: BaseModel | Mapping[str, JsonValue] | None = None,
        idempotency_key: str | None = None,
    ) -> BaseModel | bytes | None:
        result = await self._invoke_result(
            operation_id, path=path, query=query, body=body, idempotency_key=idempotency_key
        )
        return result.value

    async def _invoke_result(
        self,
        operation_id: str,
        *,
        path: Mapping[str, str] | None,
        query: Mapping[str, str | int | float | bool | list[str] | None] | None,
        body: BaseModel | Mapping[str, JsonValue] | None,
        idempotency_key: str | None,
    ) -> OperationResult:
        return await OperationExecutor(
            self.client,
            self.base_url,
            self.timeout,
            self.retry_policy,
            self.headers,
            self.diagnostic_hook,
            auth=self.auth,
            sleep=self.sleep,
            clock=self.clock,
        ).invoke(operation_id, path=path, query=query, body=body, idempotency_key=idempotency_key)

    def _transfers(self) -> ArtifactTransfer:
        return ArtifactTransfer(
            self.client,
            self.base_url,
            self.timeout,
            self.retry_policy,
            self.headers,
            self.file_io,
            auth=self.auth,
        )

    async def put_upload(
        self, grant: UploadGrant, content: bytes | AsyncIterable[bytes], *, idempotency_key: str
    ) -> None:
        await self._transfers().put_upload(grant, content, idempotency_key=idempotency_key)

    async def download(
        self,
        operation_id: str,
        *,
        path: Mapping[str, str],
        query: Mapping[str, str],
        max_bytes: int,
    ) -> tuple[bytes, str]:
        """Read a bounded binary operation into memory with its served media type."""
        if operation_id != "getRunOutputContent":
            raise ValueError("bounded download supports getRunOutputContent only")
        return await self._transfers().read_output(
            path["run_id"],
            path["output_id"],
            revision_id=query["revision_id"],
            digest_sha256=query["digest_sha256"],
            max_bytes=max_bytes,
        )

    async def download_output(
        self,
        run_id: str,
        output_id: str,
        destination: Path,
        *,
        revision_id: str,
        digest_sha256: str,
        max_bytes: int,
        expected_bytes: int | None = None,
    ) -> None:
        await self._transfers().download_output(
            run_id,
            output_id,
            destination,
            revision_id=revision_id,
            digest_sha256=digest_sha256,
            max_bytes=max_bytes,
            expected_bytes=expected_bytes,
        )

    async def request(
        self,
        operation_id: str,
        model: type[T],
        *,
        path: Mapping[str, str] | None = None,
        query: Mapping[str, str | int | float | bool | list[str] | None] | None = None,
        body: BaseModel | Mapping[str, JsonValue] | None = None,
        idempotency_key: str | None = None,
        on_replay: Callable[[T], Awaitable[T]] | None = None,
    ) -> T:
        response = await self._invoke_result(
            operation_id, path=path, query=query, body=body, idempotency_key=idempotency_key
        )
        result = response.value
        if isinstance(result, RootModel) and not isinstance(result, model):
            # A read that answers one of several views: the caller names its view.
            result = result.root
        if not isinstance(result, model):
            raise SynthError("Unexpected response model for " + operation_id)
        if response.replayed and on_replay is not None:
            return await on_replay(result)
        return result

    @asynccontextmanager
    async def subscribe_events(
        self, run_id: str, state: StreamCheckpoint
    ) -> AsyncGenerator[AsyncIterator[RunEvent | RunMilestone], None]:
        """Open the durable feed before an observer performs its authoritative read."""
        run_id = require_non_empty("run_id", run_id)
        state.bind(run_id)
        state.__post_init__()
        headers = self.headers()
        headers["Accept"] = "text/event-stream"
        headers["Accept-Encoding"] = "identity"
        if state.last_event_id is not None:
            headers["Last-Event-ID"] = state.last_event_id
        route = OPERATIONS["listRunEvents"]["path"].replace("{run_id}", quote(run_id, safe=""))
        try:
            async with self.client.stream(
                "GET",
                self.base_url + route,
                headers=headers,
                auth=self.auth,
                timeout=self.timeout,
                follow_redirects=False,
            ) as response:
                if not response.is_success:
                    await raise_stream_error(response)
                observe_version_warnings(response, "listRunEvents")
                validate_stream_response(response)
                async with aclosing(decode_events(response, run_id, state)) as events:
                    yield events
        except SwarmsAPIError as error:
            error.checkpoint = state
            raise
        except (ValueError, ValidationError) as cause:
            error = ResponseContractError(local_problem("event_stream_invalid", "listRunEvents"))
            error.checkpoint = state
            raise error from cause

    async def _stream_feed(
        self,
        run_id: str,
        *,
        include_milestones: bool,
        last_event_id: str | None = None,
        checkpoint: StreamCheckpoint | None = None,
        timeout: float | None = None,
    ) -> AsyncGenerator[RunEvent | RunMilestone, None]:
        if timeout is not None and (
            type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0
        ):
            raise ValueError("stream timeout must be finite and positive")
        run_id = require_non_empty("run_id", run_id)
        state = checkpoint if checkpoint is not None else StreamCheckpoint()
        state.bind(run_id)
        if last_event_id is not None:
            if state.last_event_id is not None and state.last_event_id != last_event_id:
                raise ValueError("conflicting stream resume identities")
            state.last_event_id = last_event_id
        state.__post_init__()
        try:
            async with asyncio.timeout(timeout):
                attempts = self.retry_policy.attempts
                snapshot: RunSnapshot | None = None
                cause: Exception | None = None
                settling: SwarmsAPIError | None = None
                for attempt in range(attempts):
                    disconnected = False
                    saw_final_milestone = False
                    advice: str | None = None
                    settling = None
                    try:
                        async with self.subscribe_events(run_id, state) as events:
                            async for item in events:
                                if isinstance(item, RunMilestone):
                                    if include_milestones:
                                        yield item
                                    if item.final:
                                        saw_final_milestone = True
                                        if include_milestones:
                                            return
                                else:
                                    yield item
                    except httpx.TransportError as error:
                        disconnected, cause = True, error
                    except SwarmsAPIError as refusal:
                        # Only a refusal the server marks retryable reconnects; the
                        # checkpoint's Last-Event-ID suppresses already-delivered events.
                        if not stream_refusal_retryable(refusal.problem):
                            raise
                        disconnected, cause = True, refusal
                        # The server's delay (body retry_after_ms, else Retry-After) bounds
                        # the reconnect from below; an in-stream error frame has no header.
                        advice = refusal_advice(refusal.retry_after_seconds, refusal.problem)
                        if refusal.problem.code == SETTLEMENT_PENDING_CODE:
                            settling = refusal
                    if not disconnected:
                        if saw_final_milestone:
                            return
                        snapshot = await self.request(
                            "getRun", RunSnapshot, path={"run_id": run_id}
                        )
                        if snapshot.execution_closed:
                            return
                    if attempt + 1 < attempts:
                        delay = self.retry_policy.delay(advice, attempt)
                        if settling is not None and (
                            delay is None or delay > self.retry_policy.deadline_seconds
                        ):
                            # Past the RetryPolicy deadline: surface the typed refusal
                            # with its delay instead of sleeping.
                            raise settling
                        if self.sleep is asyncio.sleep:
                            await asyncio.sleep(delay or 0)
                        else:
                            await self.sleep(delay or 0)
                if settling is not None:
                    # The last attempt was refused while Orchestra settles: keep the code
                    # and delay instead of a generic interruption.
                    raise settling
                raise stream_interrupted(attempts, state, snapshot) from cause
        except SwarmsAPIError as api_error:
            api_error.checkpoint = state
            raise
        except (ValueError, ValidationError) as invalid_frame:
            contract_error = ResponseContractError(
                local_problem("event_stream_invalid", "listRunEvents")
            )
            contract_error.checkpoint = state
            raise contract_error from invalid_frame
        except TimeoutError as cause:
            error = TransportFailureError(local_problem("event_stream_timeout", "listRunEvents"))
            error.checkpoint = state
            raise error from cause

    async def stream_events(
        self,
        run_id: str,
        *,
        last_event_id: str | None = None,
        checkpoint: StreamCheckpoint | None = None,
        timeout: float | None = None,
    ) -> AsyncGenerator[RunEvent, None]:
        async with aclosing(
            self._stream_feed(
                run_id,
                include_milestones=False,
                last_event_id=last_event_id,
                checkpoint=checkpoint,
                timeout=timeout,
            )
        ) as items:
            async for item in items:
                if isinstance(item, RunEvent):
                    yield item

    async def stream_watch(
        self,
        run_id: str,
        *,
        last_event_id: str | None = None,
        checkpoint: StreamCheckpoint | None = None,
        timeout: float | None = None,
    ) -> AsyncGenerator[RunEvent | RunMilestone, None]:
        async with aclosing(
            self._stream_feed(
                run_id,
                include_milestones=True,
                last_event_id=last_event_id,
                checkpoint=checkpoint,
                timeout=timeout,
            )
        ) as items:
            async for item in items:
                yield item

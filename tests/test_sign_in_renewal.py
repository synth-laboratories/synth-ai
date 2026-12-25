"""A stored sign-in lives on while a client waits, streams or runs beside another process.

A local server stands in for Core and its OAuth routes, with Core's two hard rules: an access
token ends, and a refresh token that comes back a second time ends the whole sign-in.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest
from pydantic import JsonValue
from typing_extensions import override

from synth_ai import AsyncSynthClient, SynthClient, auth
from synth_ai._auth_models import CredentialRecord
from synth_ai._credential_lock import LOCK_SUFFIX, credential_lock
from synth_ai.errors import SynthError, UnauthenticatedError
from tests.test_index import golden

SEARCH = "isr_" + "0" * 32
POLL = 0.05
PROCESSES = 6
REFUSED: dict[str, JsonValue] = {
    **golden("deep_result_not_ready_409")[1],  # Core's Problem has the same members for each code
    "title": "Unauthorized",
    "status": 401,
    "detail": "The OAuth access token is invalid, revoked or expired.",
    "code": "oauth_token_invalid",
    "stage": "authenticate",
    "outcome": "not_accepted",
}


class Core:
    """`live` is the one good access token; `polls` counts the reads until the result exists."""

    def __init__(self) -> None:
        self.live, self.spent, self.ended = "access-0", 0, False
        self.polls, self.refuse_from, self.always_refuse = 3, 0, False
        self.renewing, self.release = threading.Event(), threading.Event()
        self.renewal_status = 200
        self.hold = 0.0  # how long a renewal waits for `release`
        self.refusal = REFUSED
        self.on_poll = lambda: None
        self.seen: list[tuple[str, str, str | None, bytes]] = []
        self.guard = threading.Lock()
        core = self

        class Handler(BaseHTTPRequestHandler):
            def _reply(self, status: int, body: object) -> None:
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _serve(self) -> None:
                content = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path.startswith("/.well-known/"):
                    names = ("token_endpoint", "revocation_endpoint")
                    self._reply(
                        200,
                        {
                            "issuer": core.url,
                            "code_challenge_methods_supported": ["S256"],
                            **{name: f"{core.url}/{name}" for name in names},
                        },
                    )
                elif self.path == "/token_endpoint":
                    self._reply(*core.renew(parse_qs(content.decode())["refresh_token"][0]))
                elif self.path == "/revocation_endpoint":
                    core.ended = True
                    self._reply(200, {})
                else:
                    self._reply(*core.answer(self.command, self.headers, content))

            do_GET = do_POST = _serve

            @override
            def log_message(self, format: str, *args: object) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def renew(self, refresh_token: str) -> tuple[int, object]:
        self.renewing.set()
        self.release.wait(self.hold)
        if self.renewal_status != 200:
            return self.renewal_status, {}
        with self.guard:
            if self.ended or refresh_token != f"refresh-{self.spent}":
                self.ended = True  # as Core does when a used refresh token comes back
                return 400, {"error": "invalid_grant"}
            self.spent += 1
            self.live = f"access-{self.spent}"
            return 200, {
                "access_token": self.live,
                "refresh_token": f"refresh-{self.spent}",
                "expires_in": 600,
            }

    def answer(self, method: str, headers: Message, content: bytes) -> tuple[int, object]:
        token = str(headers.get("Authorization")).removeprefix("Bearer ")
        self.seen.append((method, token, headers.get("Idempotency-Key"), content))
        self.on_poll()
        if self.ended or self.always_refuse or token != self.live:
            return 401, self.refusal
        if method == "POST":
            return golden("fast_matched")
        self.polls -= 1
        return golden("deep_result_not_ready_409" if self.polls > 0 else "deep_answered")


@pytest.fixture
def core(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Core]:
    monkeypatch.setenv("SYNTH_AUTH_FILE", str(tmp_path / "credentials.json"))
    for name in ("SYNTH_API_KEY", "SYNTH_OAUTH_BASE_URL", "SYNTH_API_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    stand_in = Core()
    yield stand_in
    stand_in.server.shutdown()
    stand_in.server.server_close()


def switch_account(core: Core, sign_in_id: str | None) -> None:
    """Another person signs in at the same program: the same client id, other tokens."""
    core.live, core.spent = "access-of-another", 100
    sign_in(core, sign_in_id=sign_in_id)


def sign_in(core: Core, *, lasts: float = 600, sign_in_id: str | None = "one") -> None:
    record = CredentialRecord(
        access_token=core.live,
        refresh_token=f"refresh-{core.spent}",
        client_id="cli",
        expires_at=time.time() + lasts,
        with_index=True,
        sign_in_id=sign_in_id,
    )
    auth.save_tokens({core.url: record, "https://other.example.test": record})


def end_token(core: Core) -> None:
    """The access token ends at the server although the stored expiry says otherwise."""
    core.live = "ended"


async def wait(core: Core) -> str:
    async with AsyncSynthClient(base_url=core.url) as client:
        return (await client.index.wait(SEARCH, timeout_seconds=20, poll_seconds=POLL)).outcome


async def test_a_wait_renews_shortly_before_the_token_ends(core: Core) -> None:
    sign_in(core, lasts=auth.RENEW_MARGIN_SECONDS + 0.3)
    core.polls = 12
    assert await wait(core) == "answered"
    assert core.spent == 1, "one renewal, and no request with a token that had ended"
    assert {token for _, token, _, _ in core.seen} == {"access-0", "access-1"}
    kept = auth.read_tokens()
    assert kept[core.url].refresh_token == "refresh-1"
    assert kept[core.url].with_index and kept[core.url].sign_in_id == "one"
    assert kept["https://other.example.test"].access_token == "access-0"


async def test_a_wait_goes_on_after_the_server_refuses_the_token(core: Core) -> None:
    sign_in(core)

    def ends_at_the_second_poll() -> None:
        if len(core.seen) == 2:
            end_token(core)

    core.on_poll = ends_at_the_second_poll
    assert await wait(core) == "answered"
    assert core.spent == 1


def test_the_synchronous_client_renews_too(core: Core) -> None:
    sign_in(core)
    with SynthClient(base_url=core.url) as client:
        end_token(core)
        result = client.index.wait(SEARCH, timeout_seconds=20, poll_seconds=POLL)
    assert result.outcome == "answered"


async def test_a_refused_search_is_sent_again_once_with_its_key_and_body(core: Core) -> None:
    sign_in(core)
    async with AsyncSynthClient(base_url=core.url) as client:
        end_token(core)
        await client.index.search("q")
    first, second = core.seen
    assert first[1] == "access-0" and second[1] == "access-1"
    assert first[2:] == second[2:] and first[2] is not None


async def test_a_second_refusal_is_raised_as_it_is(core: Core) -> None:
    sign_in(core)
    core.always_refuse = True
    with pytest.raises(UnauthenticatedError):
        await wait(core)
    assert len(core.seen) == 2 and core.spent == 1


async def test_another_401_spends_no_refresh_token(core: Core) -> None:
    sign_in(core)
    core.always_refuse, core.refusal = True, {**REFUSED, "code": "unauthenticated"}
    with pytest.raises(UnauthenticatedError):
        await wait(core)
    assert len(core.seen) == 1 and core.spent == 0


@pytest.mark.parametrize("given", ["argument", "environment"])
async def test_a_key_is_never_renewed(
    core: Core, monkeypatch: pytest.MonkeyPatch, given: str
) -> None:
    sign_in(core)
    if given == "environment":
        monkeypatch.setenv("SYNTH_API_KEY", "key")
    async with AsyncSynthClient(
        "key" if given == "argument" else None, base_url=core.url
    ) as client:
        with pytest.raises(UnauthenticatedError):
            await client.index.result(SEARCH)
    assert [token for _, token, _, _ in core.seen] == ["key"] and core.spent == 0


async def test_a_logout_during_a_wait_stops_it_and_stays_a_logout(core: Core) -> None:
    sign_in(core)
    core.polls = 1000
    polled = threading.Event()
    core.on_poll = polled.set
    waiting = asyncio.create_task(wait(core))
    assert await asyncio.to_thread(polled.wait, 10)
    await asyncio.to_thread(auth.logout, core.url)
    with pytest.raises(SynthError, match="Signed out"):
        await waiting
    assert core.url not in auth.read_tokens()


async def test_a_logout_by_a_program_without_the_lock_is_not_undone(core: Core) -> None:
    sign_in(core, lasts=0)
    core.hold = 10
    renewing = asyncio.create_task(asyncio.to_thread(auth.credentials, core.url))
    assert await asyncio.to_thread(core.renewing.wait, 10)
    auth.save_tokens({})
    core.release.set()
    assert await renewing == (core.url, None)
    assert auth.read_tokens() == {}


@pytest.mark.parametrize(
    ("mine", "stored", "may_read"),
    [
        ("one", "two", False),
        (None, "two", False),
        ("from:a", "two", False),
        ("one", None, True),
        (None, None, True),
        ("one", "from:b", True),
        (None, "from:b", True),
        ("from:a", "from:b", True),
    ],
)
async def test_a_client_never_pays_under_another_sign_in(
    core: Core, mine: str | None, stored: str | None, may_read: bool
) -> None:
    sign_in(core, sign_in_id=mine)
    core.polls = 0
    async with AsyncSynthClient(base_url=core.url) as client:
        switch_account(core, stored)
        if may_read:
            await client.index.result(SEARCH)
        else:
            with pytest.raises(SynthError, match="start it again"):
                await client.index.result(SEARCH)
        with pytest.raises(SynthError, match="start it again"):
            await client.index.search("q")
    assert [method for method, *_ in core.seen] == (["GET"] if may_read else [])


def set_the_id(core: Core, sign_in_id: str | None) -> None:
    records = auth.read_tokens()
    records[core.url] = records[core.url].model_validate(
        {**records[core.url].model_dump(), "sign_in_id": sign_in_id}
    )
    auth.save_tokens(records)


def drop_the_id(core: Core) -> None:
    """What Synth Code 0.0.7 does when it writes the file: the fields it lacks are gone."""
    set_the_id(core, None)


@pytest.mark.parametrize("renewed_by_another", [False, True])
async def test_a_client_pays_on_when_an_older_program_drops_the_id(
    core: Core, renewed_by_another: bool
) -> None:
    sign_in(core)
    async with AsyncSynthClient(base_url=core.url) as client:
        await client.index.search("q")
        for _ in range(2):
            drop_the_id(core)
            if renewed_by_another:
                end_token(core)
                async with AsyncSynthClient(base_url=core.url) as other:
                    await other.index.search("q")
            await client.index.search("q")
            end_token(core)
            await client.index.search("q")
    assert not core.ended


async def test_a_client_knows_its_id_again_when_a_program_puts_it_back(core: Core) -> None:
    sign_in(core)
    async with (
        AsyncSynthClient(base_url=core.url) as client,
        AsyncSynthClient(base_url=core.url) as other,
    ):
        drop_the_id(core)
        await client.index.search("q")
        await other.index.search("q")
        set_the_id(core, "one")
        end_token(core)
        await other.index.search("q")  # renews: other tokens now, under the old id
        await client.index.search("q")
    assert core.spent == 1


async def test_a_renewal_is_kept_when_an_older_program_drops_the_id_meanwhile(
    core: Core,
) -> None:
    sign_in(core, lasts=0)
    core.hold = 10
    renewing = asyncio.create_task(asyncio.to_thread(auth.credentials, core.url))
    assert await asyncio.to_thread(core.renewing.wait, 10)
    drop_the_id(core)
    core.release.set()
    assert await renewing == (core.url, "access-1")
    kept = auth.read_tokens()[core.url]
    assert (kept.refresh_token, kept.sign_in_id) == ("refresh-1", "one")


async def test_two_sign_ins_that_cannot_renew_are_not_the_same(core: Core) -> None:
    def store(token: str) -> None:
        core.live = token
        lasts = time.time() + 600
        auth.save_tokens({core.url: CredentialRecord(access_token=token, expires_at=lasts)})

    store("access-of-one")
    async with AsyncSynthClient(base_url=core.url) as client:
        await client.index.search("q")
        store("access-of-another")
        with pytest.raises(SynthError, match="start it again"):
            await client.index.search("q")


async def test_programs_that_share_a_sign_in_without_an_id_both_pay_on(core: Core) -> None:
    sign_in(core, sign_in_id=None)
    async with (
        AsyncSynthClient(base_url=core.url) as one,
        AsyncSynthClient(base_url=core.url) as other,
    ):
        for client in (one, other, one, other):
            end_token(core)
            await client.index.search("q")
    assert core.spent == 4
    name = "from:" + hashlib.sha256(b"refresh-0").hexdigest()
    assert auth.read_tokens()[core.url].sign_in_id == name, "Synth Code derives the same name"


async def test_a_linked_credential_file_stays_a_link(
    core: Core, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = tmp_path / "link.json"
    link.symlink_to(tmp_path / "credentials.json")
    monkeypatch.setenv("SYNTH_AUTH_FILE", str(link))
    sign_in(core, lasts=0)
    assert auth.credentials(core.url) == (core.url, "access-1")
    assert link.is_symlink()
    assert "refresh-1" in (tmp_path / "credentials.json").read_text()
    assert not (tmp_path / ("link.json" + LOCK_SUFFIX)).exists()


@pytest.mark.parametrize(
    ("status", "advice"),
    [(400, "sign in again"), (429, "try again"), (502, "try again"), (503, "try again")],
)
def test_only_a_refused_renewal_asks_for_a_new_sign_in(
    core: Core, status: int, advice: str
) -> None:
    sign_in(core, lasts=0)
    core.renewal_status = status
    with pytest.raises(SynthError, match=advice):
        auth.credentials(core.url)
    assert auth.read_tokens()[core.url].refresh_token == "refresh-0"
    core.renewal_status = 200
    assert auth.credentials(core.url) == (core.url, "access-1"), "the next try may succeed"


def test_ctrl_c_during_a_renewal_keeps_the_new_token(core: Core) -> None:
    sign_in(core, lasts=0)
    core.hold = 10
    code = "import sys; from synth_ai import auth; auth.credentials(sys.argv[1])"
    process = subprocess.Popen(
        [sys.executable, "-c", code, core.url], stderr=subprocess.DEVNULL, env=dict(os.environ)
    )
    assert core.renewing.wait(20)
    process.send_signal(signal.SIGINT)
    core.release.set()
    assert process.wait(20) != 0
    assert auth.read_tokens()[core.url].refresh_token == "refresh-1"


FORKS = """
import fcntl, os, signal, sys
from pathlib import Path
from synth_ai._credential_lock import LOCK_SUFFIX, credential_lock
path = Path(sys.argv[1])
with credential_lock(path):
    child = os.fork()
    if child == 0:
        signal.pause()
try:
    with open(str(path) + LOCK_SUFFIX) as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
finally:
    os.kill(child, signal.SIGKILL)
"""


def test_a_forked_child_does_not_keep_the_lock(tmp_path: Path) -> None:
    path = str(tmp_path / "credentials.json")
    subprocess.run([sys.executable, "-c", FORKS, path], check=True, timeout=30)


async def test_requests_at_once_renew_once(core: Core) -> None:
    sign_in(core)
    core.polls = 0
    async with AsyncSynthClient(base_url=core.url) as client:
        end_token(core)
        await asyncio.gather(*(client.index.result(SEARCH) for _ in range(8)))
    assert core.spent == 1 and not core.ended


def test_processes_at_once_do_not_sign_the_person_out(core: Core) -> None:
    sign_in(core, lasts=0)
    core.hold = 0.3  # long enough that the renewals would overlap
    code = "import sys; from synth_ai import auth; print(auth.credentials(sys.argv[1])[1])"
    running = [
        subprocess.Popen(
            [sys.executable, "-c", code, core.url],
            stdout=subprocess.PIPE,
            text=True,
            env=dict(os.environ),
        )
        for _ in range(PROCESSES)
    ]
    assert [process.communicate(timeout=60)[0].strip() for process in running] == (
        ["access-1"] * PROCESSES
    )
    assert core.spent == 1 and not core.ended


def test_the_lock_is_the_one_synth_code_takes_and_follows_no_link(tmp_path: Path) -> None:
    path = tmp_path / "credentials.json"
    with credential_lock(path):
        lock = tmp_path / "credentials.json.synth-code.lock"
        assert lock.name == path.name + LOCK_SUFFIX and lock.stat().st_mode & 0o077 == 0
    lock.unlink()
    lock.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(SynthError, match="cannot be opened"), credential_lock(path):
        pass
    assert not (tmp_path / "elsewhere").exists()


async def test_a_stream_renews_when_it_opens_and_a_token_goes_only_with_credentials(
    core: Core,
) -> None:
    sign_in(core)
    signed = auth.stored_sign_in(core.url)
    assert signed is not None
    core.polls = 0
    end_token(core)
    async with httpx.AsyncClient() as client:
        async with client.stream(
            "GET", core.url + "/v1/x", headers={"Authorization": "Bearer access-0"}, auth=signed
        ) as response:
            assert response.status_code == 200
        await client.get(core.url + "/v1/x", auth=signed)
    assert [token for _, token, _, _ in core.seen] == ["access-0", "access-1", "None"]

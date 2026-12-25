"""Environment credentials, discovery-based OAuth PKCE, and RFC 8628 device sign-in.

PKCE registers its own client; device sign-in uses the server's first-party CLI client.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import secrets
import tempfile
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
from pydantic import JsonValue, TypeAdapter, ValidationError
from typing_extensions import override

from ._auth_models import (
    AuthStatus,
    ClientRegistration,
    CredentialRecord,
    CredentialSource,
    DeviceAuthorization,
    OAuthMetadata,
    OAuthToken,
)
from ._credential_lock import credential_lock
from ._generated.models import Problem
from ._generated.policy import SDK_OAUTH_SCOPES
from ._validation import validate_http_origin
from .errors import SynthError

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Mapping

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_OAUTH_BASE_URL",
    "DEVICE_CLIENT_ID",
    "DEVICE_GRANT_TYPE",
    "StoredSignIn",
    "callback_result",
    "credentials",
    "discover",
    "endpoint",
    "login",
    "login_device",
    "logout",
    "oauth_base",
    "read_tokens",
    "save_tokens",
    "status",
    "stored_sign_in",
    "token_path",
]

DEFAULT_BASE_URL = "https://api.usesynth.ai"
RENEW_MARGIN_SECONDS = 30
OAUTH_LOOKUP_SECONDS = 5.0
RENEW_REPLY_SECONDS = 20.0
"""Generous on purpose: Core has spent the refresh token even when its reply comes too late."""
DERIVED_ID = "from:"
READING = frozenset({"GET", "HEAD"})
TOKEN_REFUSED_CODE = "oauth_token_invalid"  # noqa: S105
"""Core's 401 for an access token that ended or was revoked."""
DEFAULT_OAUTH_BASE_URL = "https://mcp.usesynth.ai"
# The server's verified first-party client: the only one it lets start a device sign-in.
DEVICE_CLIENT_ID = "synth-ai-cli"
DEVICE_GRANT_TYPE = "urn:ietf:params:oauth:grant-type:device_code"


def _resolve_origin(raw: str) -> str:
    try:
        return validate_http_origin(raw, allow_http_loopback=True)
    except ValueError as error:
        raise SynthError(str(error)) from error


def _resolve_base(base_url: str | None) -> str:
    if base_url is not None:
        return _resolve_origin(base_url)
    env_url = os.getenv("SYNTH_API_BASE_URL")
    return _resolve_origin(env_url) if env_url is not None and env_url != "" else DEFAULT_BASE_URL


def token_path() -> Path:
    """The credential file itself: a link is followed, or a write would replace the link."""
    configured = os.getenv("SYNTH_AUTH_FILE")
    return (
        Path(configured).expanduser()
        if configured is not None and configured != ""
        else Path.home() / ".config" / "synth" / "credentials.json"
    ).resolve()


def read_tokens() -> dict[str, CredentialRecord]:
    path = token_path()
    if not path.exists():
        return {}
    if path.stat().st_mode & 0o077:
        raise SynthError("Credential file must have permissions 0600")
    try:
        value = json.loads(path.read_text())
        if not isinstance(value, dict):
            raise ValueError("expected object")
        return TypeAdapter(dict[str, CredentialRecord]).validate_python(value, strict=True)
    except (OSError, ValueError) as error:
        raise SynthError("Credential file cannot be read") from error


def save_tokens(records: Mapping[str, CredentialRecord | dict[str, JsonValue]]) -> None:
    validated = TypeAdapter(dict[str, CredentialRecord]).validate_python(dict(records), strict=True)
    path = token_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".credentials-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(
                {key: record.model_dump(exclude_none=True) for key, record in validated.items()},
                stream,
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _store(base: str, record: CredentialRecord) -> None:
    """Keep a new sign-in; the others in the file stay as they are."""
    with credential_lock(token_path()):
        records = read_tokens()
        records[base] = record
        save_tokens(records)


def oauth_base(base: str) -> str:
    """The OAuth origin for an API base. Production signs in on the MCP host; every
    other stack serves both from one origin. Tokens stay stored under the API base.
    """
    override = os.getenv("SYNTH_OAUTH_BASE_URL")
    if override is not None and override != "":
        return _resolve_origin(override)
    return DEFAULT_OAUTH_BASE_URL if base == DEFAULT_BASE_URL else base


def _api_key(api_key: str | None) -> str | None:
    """The key that the caller or the environment gives; it wins over a stored sign-in."""
    return api_key or os.getenv("SYNTH_API_KEY") or None


def credentials(base_url: str | None = None, api_key: str | None = None) -> tuple[str, str | None]:
    base = _resolve_base(base_url)
    key = _api_key(api_key)
    if key is not None:
        return base, key
    # Ctrl-C reaches the main thread only. In its own thread a renewal that began is also
    # stored; otherwise the file would keep a refresh token that Core has already spent.
    with ThreadPoolExecutor(1) as renewal:
        record = renewal.submit(_live_record, base).result()
    return base, None if record is None else record.access_token


def _usable(record: CredentialRecord, refused: str | None) -> bool:
    return record.access_token != refused and record.expires_at > time.time() + RENEW_MARGIN_SECONDS


def _derived_id(record: CredentialRecord) -> str | None:
    """The name of a sign-in without an id, after the refresh token its renewal spends.
    Whoever holds the record from before that renewal knows the sign-in again by it.
    """
    if record.refresh_token is None:
        return None
    return DERIVED_ID + hashlib.sha256(record.refresh_token.encode()).hexdigest()


def _same_tokens(one: CredentialRecord, other: CredentialRecord) -> bool:
    """Not the whole record: an older program that writes the file drops the fields it lacks."""
    return (one.access_token, one.refresh_token) == (other.access_token, other.refresh_token)


def _live_record(base: str, *, refused: str | None = None) -> CredentialRecord | None:
    """The stored sign-in with a usable token, renewed if need be; None when signed out.

    `refused` is an access token that the server no longer takes, whatever its expiry says.
    """
    record = read_tokens().get(base)
    if record is None or _usable(record, refused):
        return record
    with credential_lock(token_path()):
        record = read_tokens().get(base)  # another process may have renewed it meanwhile
        if record is None or _usable(record, refused):
            return record
        renewed = _renew(base, record)
        records = read_tokens()
        latest = records.get(base)
        if latest is None or not _same_tokens(latest, record):
            # Signed out, or in again, by a program that does not take the lock: that stands.
            return latest
        records[base] = renewed
        save_tokens(records)
        return renewed


def _renew(base: str, record: CredentialRecord) -> CredentialRecord:
    """Spend the refresh token of `record`. Only under the lock: it works once."""
    if record.client_id is None or record.refresh_token is None:
        raise SynthError("Stored credential cannot be refreshed; sign in again")
    with httpx.Client(timeout=OAUTH_LOOKUP_SECONDS, follow_redirects=False) as client:
        oauth = oauth_base(base)
        metadata = discover(client, oauth)
        try:
            response = client.post(
                endpoint(metadata, "token_endpoint", oauth),
                data={
                    "grant_type": "refresh_token",
                    "client_id": record.client_id,
                    "refresh_token": record.refresh_token,
                    "resource": oauth + "/mcp",
                },
                timeout=RENEW_REPLY_SECONDS,
            )
        except httpx.TransportError as error:
            raise SynthError("OAuth refresh failed; check network connectivity") from error
        if response.status_code in {httpx.codes.BAD_REQUEST, httpx.codes.UNAUTHORIZED}:
            raise SynthError("OAuth refresh refused; sign in again")
        if not response.is_success:
            raise SynthError(f"OAuth refresh failed: HTTP {response.status_code}; try again")
        try:
            token = OAuthToken.model_validate_json(response.content)
        except ValidationError as error:
            raise SynthError("OAuth refresh response invalid") from error
    return CredentialRecord(
        access_token=token.access_token,
        refresh_token=token.refresh_token or record.refresh_token,
        client_id=record.client_id,
        expires_at=time.time() + token.expires_in,
        with_index=record.with_index,
        sign_in_id=record.sign_in_id or _derived_id(record),
    )


class StoredSignIn(httpx.Auth):
    """Puts the live token of one stored sign-in on each request of a client.

    An access token lives for minutes, a client for as long as a wait or a stream. So each
    request reads the stored sign-in, renews it shortly before it ends, and once more when
    the server refuses the token. That refusal comes before any work, so the same request,
    with its idempotency key, is sent again once.
    """

    def __init__(self, base: str, record: CredentialRecord) -> None:
        self._base = base
        self._turn = threading.Lock()
        self._names: set[str] = set()
        self._keep(record)

    def _keep(self, record: CredentialRecord) -> None:
        """`record` is surely this client's sign-in, so each name it goes by is one too. The
        names add up: an older program drops the id, and a newer one may put it back.
        """
        self._record = record
        self._names |= {
            name for name in (record.sign_in_id, _derived_id(record)) if name is not None
        }

    def _token(self, method: str, refused: str | None = None) -> str:
        with self._turn:
            record = _live_record(self._base, refused=refused)
            if record is None:
                raise SynthError("Signed out while the client was in use; run synth login")
            name = record.sign_in_id
            if _same_tokens(self._record, record) or (name is not None and name in self._names):
                self._keep(record)
                return record.access_token
            # Perhaps another person or organization, who would pay and see this one's work.
            # An older program drops the id, so without one, or with one derived since, it may
            # as well be the same sign-in: then the client may read, not start or pay.
            unproven = name is None or name.startswith(DERIVED_ID)
            if not unproven or method not in READING:
                raise SynthError(
                    "The stored sign-in was replaced while this program ran; start it again"
                )
            return record.access_token

    @override
    async def async_auth_flow(
        self, request: httpx.Request
    ) -> AsyncGenerator[httpx.Request, httpx.Response]:
        if "Authorization" not in request.headers:  # an operation without credentials
            yield request
            return
        token = await asyncio.to_thread(self._token, request.method)
        request.headers["Authorization"] = "Bearer " + token
        response = yield request
        if response.status_code != httpx.codes.UNAUTHORIZED:
            return
        if not _token_refused(await response.aread()):
            return
        token = await asyncio.to_thread(self._token, request.method, token)
        request.headers["Authorization"] = "Bearer " + token
        yield request


def _token_refused(body: bytes) -> bool:
    try:
        return Problem.model_validate_json(body).code == TOKEN_REFUSED_CODE
    except ValidationError:
        return False


def stored_sign_in(base_url: str | None = None, api_key: str | None = None) -> StoredSignIn | None:
    """The stored sign-in that `credentials` would use, or None when a key wins over it."""
    base = _resolve_base(base_url)
    record = None if _api_key(api_key) is not None else read_tokens().get(base)
    return None if record is None else StoredSignIn(base, record)


def endpoint(metadata: OAuthMetadata | Mapping[str, JsonValue], name: str, base: str) -> str:
    metadata = OAuthMetadata.model_validate(metadata)
    value = getattr(metadata, name, None)
    if not isinstance(value, str):
        raise SynthError("OAuth metadata missing " + name)
    url = urlparse(value)
    origin = urlparse(base)
    if (
        (url.scheme, url.netloc) != (origin.scheme, origin.netloc)
        or url.username is not None
        or url.password is not None
        or url.fragment != ""
    ):
        raise SynthError("OAuth endpoint origin mismatch")
    return value


def discover(client: httpx.Client, base: str) -> OAuthMetadata:
    base = _resolve_origin(base)
    try:
        response = client.get(base + "/.well-known/oauth-authorization-server")
    except httpx.TransportError as error:
        raise SynthError("OAuth discovery request failed") from error
    if not response.is_success:
        raise SynthError(f"OAuth discovery refused: HTTP {response.status_code}")
    try:
        value = OAuthMetadata.model_validate_json(response.content)
    except ValidationError as error:
        raise SynthError("OAuth metadata response is invalid") from error
    if value.issuer is None or value.issuer.rstrip("/") != base:
        raise SynthError("OAuth issuer mismatch")
    if "S256" not in value.code_challenge_methods_supported:
        raise SynthError("OAuth server lacks PKCE S256")
    return value


def callback_result(location: str, *, state: str, issuer: str) -> dict[str, str] | None:
    """The authorization response at a loopback redirect, or None when it is not ours.

    Accepts the request path or the full redirect URL pasted from a browser.
    """
    parsed = urlparse(location.strip())
    query = parse_qs(parsed.query)
    if (
        parsed.path != "/callback"
        or parsed.hostname not in {None, "127.0.0.1"}
        or query.get("state") != [state]
        or query.get("iss") != [issuer + "/"]
    ):
        return None
    result: dict[str, str] = {}
    for key in ["code", "error"]:
        values = query.get(key, [])
        if len(values) == 1:
            result[key] = values[0]
    return result


def login(
    base_url: str | None = None,
    *,
    timeout: float = 180,
    open_browser: bool = True,
    redirect_source: Callable[[str], str] | None = None,
) -> None:
    """Sign in with OAuth PKCE.

    With ``open_browser=False`` the authorization URL goes to ``redirect_source``,
    which returns the redirect URL the browser reached; no new server route is used.
    """
    if (
        type(timeout) not in (int, float)
        or isinstance(timeout, bool)
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("timeout must be finite and positive")
    if not open_browser and redirect_source is None:
        raise ValueError("open_browser=False requires redirect_source")
    base = _resolve_base(base_url)
    oauth = oauth_base(base)
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(64)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    )
    result: dict[str, str] = {}

    class Callback(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            received = callback_result(self.path, state=state, issuer=oauth)
            if received is None:
                self.send_response(400)
                self.end_headers()
                return
            result.update(received)
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"Sign-in complete. You can close this window.")

        @override
        def log_message(self, format: str, *args: object) -> None:
            pass

    with (
        HTTPServer(("127.0.0.1", 0), Callback) as server,
        httpx.Client(timeout=30, follow_redirects=False) as client,
    ):
        redirect = f"http://127.0.0.1:{server.server_port}/callback"
        metadata = discover(client, oauth)
        try:
            response = client.post(
                endpoint(metadata, "registration_endpoint", oauth),
                json={
                    "client_name": "Synth CLI",
                    "redirect_uris": [redirect],
                    "grant_types": ["authorization_code", "refresh_token"],
                    "response_types": ["code"],
                    "token_endpoint_auth_method": "none",
                },
            )
        except httpx.TransportError as error:
            raise SynthError("OAuth client registration failed") from error
        if not response.is_success:
            raise SynthError("OAuth client registration refused: " + _oauth_error(response))
        try:
            client_id = ClientRegistration.model_validate_json(response.content).client_id
        except ValidationError as error:
            raise SynthError("OAuth client registration response invalid") from error
        authorization = (
            endpoint(metadata, "authorization_endpoint", oauth)
            + "?"
            + urlencode(
                {
                    "client_id": client_id,
                    "redirect_uri": redirect,
                    "response_type": "code",
                    "code_challenge": challenge,
                    "code_challenge_method": "S256",
                    "state": state,
                    "resource": oauth + "/mcp",
                    "scope": " ".join(SDK_OAUTH_SCOPES),
                }
            )
        )
        if redirect_source is not None and not open_browser:
            received = callback_result(redirect_source(authorization), state=state, issuer=oauth)
            if received is None:
                raise SynthError("OAuth redirect does not match this sign-in")
            result.update(received)
        else:
            if not webbrowser.open(authorization):
                raise SynthError("Browser could not open OAuth authorization")
            deadline = time.monotonic() + timeout
            server.timeout = 1
            while not result and time.monotonic() < deadline:
                server.handle_request()
        if "error" in result:
            raise SynthError("OAuth authorization refused: " + result["error"])
        if "code" not in result:
            raise SynthError("OAuth authorization denied or timed out")
        try:
            response = client.post(
                endpoint(metadata, "token_endpoint", oauth),
                data={
                    "grant_type": "authorization_code",
                    "client_id": client_id,
                    "code": result["code"],
                    "code_verifier": verifier,
                    "redirect_uri": redirect,
                    "resource": oauth + "/mcp",
                },
            )
        except httpx.TransportError as error:
            raise SynthError("OAuth token exchange failed") from error
        if not response.is_success:
            raise SynthError("OAuth token exchange refused: " + _oauth_error(response))
        try:
            response_token = OAuthToken.model_validate_json(response.content)
        except ValidationError as error:
            raise SynthError("OAuth token response invalid") from error
        token = CredentialRecord(
            access_token=response_token.access_token,
            refresh_token=response_token.refresh_token,
            client_id=client_id,
            expires_at=time.time() + response_token.expires_in,
            sign_in_id=secrets.token_hex(8),
        )
        _store(base, token)


def login_device(
    base_url: str | None = None,
    *,
    show: Callable[[DeviceAuthorization], None],
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Sign in with the OAuth device authorization grant (RFC 8628), for a machine
    without a browser. ``show`` receives the verification URI and user code to tell
    the person; this polls the token endpoint until they approve, deny or the code
    expires. The device code is never shown.
    """
    base = _resolve_base(base_url)
    oauth = oauth_base(base)
    with httpx.Client(timeout=30, follow_redirects=False) as client:
        metadata = discover(client, oauth)
        if metadata.device_authorization_endpoint is None:
            raise SynthError("This server does not offer device sign-in; use synth login")
        try:
            response = client.post(
                endpoint(metadata, "device_authorization_endpoint", oauth),
                data={
                    "client_id": DEVICE_CLIENT_ID,
                    "scope": " ".join(SDK_OAUTH_SCOPES),
                    "resource": oauth + "/mcp",
                },
            )
        except httpx.TransportError as error:
            raise SynthError("Device sign-in request failed") from error
        if not response.is_success:
            raise SynthError("Device sign-in refused: " + _oauth_error(response))
        try:
            device = DeviceAuthorization.model_validate_json(response.content)
        except ValidationError as error:
            raise SynthError("Device sign-in response invalid") from error
        show(device)
        token_url = endpoint(metadata, "token_endpoint", oauth)
        interval = float(device.interval)
        deadline = clock() + device.expires_in
        max_polls = max(256, math.ceil(device.expires_in / max(interval, 0.001)) + 16)
        for _ in range(max_polls):
            sleep(interval)
            if clock() >= deadline:
                raise SynthError("Device sign-in code expired; run synth login --device again")
            try:
                response = client.post(
                    token_url,
                    data={
                        "grant_type": DEVICE_GRANT_TYPE,
                        "client_id": DEVICE_CLIENT_ID,
                        "device_code": device.device_code,
                        "resource": oauth + "/mcp",
                    },
                )
            except httpx.TransportError as error:
                raise SynthError("Device sign-in poll failed") from error
            if response.is_success:
                break
            error = _oauth_error(response)
            if error == "authorization_pending":
                continue
            if error == "slow_down":
                interval += 5
                continue
            if error == "access_denied":
                raise SynthError("Device sign-in denied")
            if error == "expired_token":
                raise SynthError("Device sign-in code expired; run synth login --device again")
            raise SynthError("Device sign-in failed: " + error)
        else:
            raise SynthError("Device sign-in exceeded maximum poll attempts")
        try:
            response_token = OAuthToken.model_validate_json(response.content)
        except ValidationError as error:
            raise SynthError("Device token response invalid") from error
        token = CredentialRecord(
            access_token=response_token.access_token,
            refresh_token=response_token.refresh_token,
            client_id=DEVICE_CLIENT_ID,
            expires_at=time.time() + response_token.expires_in,
            sign_in_id=secrets.token_hex(8),
        )
        _store(base, token)


def _oauth_error(response: httpx.Response) -> str:
    """The RFC 6749 error code of a refused OAuth response, or its HTTP status."""
    try:
        value = TypeAdapter(dict[str, JsonValue]).validate_json(response.content)
    except ValueError:
        return f"http_{response.status_code}"
    error = value.get("error")
    return error if isinstance(error, str) and error != "" else f"http_{response.status_code}"


def logout(base_url: str | None = None) -> None:
    base = _resolve_base(base_url)
    # Under the lock: a renewal in between would leave a live sign-in behind.
    with credential_lock(token_path()):
        records = read_tokens()
        record = records.get(base)
        if record:
            with httpx.Client(timeout=30, follow_redirects=False) as client:
                oauth = oauth_base(base)
                metadata = discover(client, oauth)
                try:
                    response = client.post(
                        endpoint(metadata, "revocation_endpoint", oauth),
                        data={
                            "token": record.refresh_token or record.access_token,
                            "client_id": record.client_id,
                        },
                    )
                except httpx.TransportError as error:
                    raise SynthError("OAuth logout request failed") from error
                if not response.is_success:
                    raise SynthError(f"OAuth revocation refused: HTTP {response.status_code}")
            records.pop(base)
            save_tokens(records)


def status(base_url: str | None = None) -> AuthStatus:
    base = _resolve_base(base_url)
    record = read_tokens().get(base)
    environment = bool(os.getenv("SYNTH_API_KEY"))
    return AuthStatus(
        base_url=base,
        authenticated=environment or record is not None,
        source=CredentialSource.ENVIRONMENT
        if environment
        else CredentialSource.OAUTH
        if record is not None
        else CredentialSource.NONE,
        expires_at=record.expires_at if record is not None else None,
    )

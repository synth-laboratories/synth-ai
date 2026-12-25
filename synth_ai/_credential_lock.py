"""One lock for the stored sign-ins, shared by every process that renews or replaces one.

A refresh token works once: Core revokes the whole sign-in when one comes back a second
time. Two processes that renew at once would therefore sign the person out. Synth Code
keeps its sign-in in the same file and takes the same lock, so the name is fixed.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

from .errors import SynthError

if sys.platform != "win32":
    import fcntl

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

LOCK_SUFFIX = ".synth-code.lock"
LOCK_WAIT_SECONDS = 60.0
"""A renewal is two OAuth calls; a holder that needs longer than this is stuck."""
LOCK_POLL_SECONDS = 0.05
_BUSY = "Another process holds the stored sign-in; try again"
_THREADS = threading.Lock()


@contextmanager
def credential_lock(path: Path) -> Generator[None]:
    """Hold the lock of the credential file `path`. Not reentrant; it blocks the thread."""
    deadline = time.monotonic() + LOCK_WAIT_SECONDS
    if not _THREADS.acquire(timeout=LOCK_WAIT_SECONDS):
        raise SynthError(_BUSY)
    try:
        if sys.platform == "win32":  # no flock: only the threads of this process take turns
            yield
            return
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            descriptor = os.open(
                path.with_name(path.name + LOCK_SUFFIX),
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                0o600,
            )
        except OSError as error:
            raise SynthError("The lock of the stored sign-in cannot be opened") from error
        try:
            while True:
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError as error:
                    if time.monotonic() >= deadline:
                        raise SynthError(_BUSY) from error
                    time.sleep(LOCK_POLL_SECONDS)
            try:
                yield
            finally:
                # Explicitly: a child forked meanwhile holds the descriptor too.
                fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)
    finally:
        _THREADS.release()

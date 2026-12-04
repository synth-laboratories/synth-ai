"""Typed refusals for a run whose replay history Orchestra has not settled (SYN-6124).

Core answers objective and event reads of such a run with one of two Problems:

- 503 `run_replay_settlement_pending`: Orchestra is still settling; read again after
  Core's delay (retryable).
- 422 `run_replay_epoch_unsettled`: no replay epoch the current code knows reproduces the
  run's stored history. Final: `retryable` is false and rereading answers the same.

`synth_ai.errors` re-exports both classes and maps their codes; import them from there.
"""

from __future__ import annotations

from typing import Final

from .errors import InvalidRequestError, UpstreamUnavailableError

__all__ = [
    "EPOCH_UNSETTLED_CODE",
    "RunReplayEpochUnsettledError",
    "RunReplaySettlementPendingError",
]

EPOCH_UNSETTLED_CODE: Final = "run_replay_epoch_unsettled"


class RunReplaySettlementPendingError(UpstreamUnavailableError):
    """503 on objective and event reads: Orchestra is settling the run's replay epoch (retryable)."""

    @property
    def retry_after_ms(self) -> int | None:
        """Core's delay: body `retry_after_ms`, else the `Retry-After` header."""
        seconds = self.retry_after_seconds
        return self.problem.retry_after_ms or (None if seconds is None else seconds * 1000)


class RunReplayEpochUnsettledError(InvalidRequestError):
    """422 on objective and event reads: no known replay epoch reproduces the run (final).

    Never retried: SDK retry loops, objective waits and event follow/watch/wait stop at
    once. `replay_epoch_candidates` names the epochs Orchestra tried, when it sent them.
    """

    @property
    def replay_epoch_candidates(self) -> tuple[str, ...]:
        """The replay epochs Orchestra tried; empty when it named none."""
        return tuple(self.problem.replay_epoch_candidates or ())

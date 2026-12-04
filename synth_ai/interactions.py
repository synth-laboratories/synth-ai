"""Typed client for run human-in-the-loop approvals and clarification questions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._generated.models import (
    RunApprovalCreateRequest,
    RunApprovalRequestReceipt,
    RunQuestionCancelReceipt,
    RunQuestionCancelRequest,
    RunQuestionPage,
    RunQuestionReplyReceipt,
    RunQuestionReplyRequest,
)

if TYPE_CHECKING:
    from ._transport import Transport

__all__ = ["AsyncRunInteractions"]


class AsyncRunInteractions:
    """Async client for run approval creation and actor clarification questions."""

    def __init__(self, transport: Transport) -> None:
        self._transport = transport

    async def create_approval(
        self,
        run_id: str,
        request: RunApprovalCreateRequest,
        *,
        idempotency_key: str | None = None,
    ) -> RunApprovalRequestReceipt:
        """Create an idempotent native approval wait on a running run."""
        return await self._transport.request(
            "createRunApproval",
            RunApprovalRequestReceipt,
            path={"run_id": run_id},
            body=request,
            idempotency_key=idempotency_key,
        )

    async def questions(
        self,
        run_id: str,
        *,
        status: str | None = None,
        cursor: str | None = None,
        limit: int = 20,
    ) -> RunQuestionPage:
        """Read one cursor page of actor clarification questions for a run."""
        query = {"status": status, "cursor": cursor, "limit": limit}
        return await self._transport.request(
            "listRunQuestions", RunQuestionPage, path={"run_id": run_id}, query=query
        )

    async def reply_question(
        self,
        run_id: str,
        question_id: str,
        reply: RunQuestionReplyRequest,
        *,
        idempotency_key: str | None = None,
    ) -> RunQuestionReplyReceipt:
        """Record an idempotent reply on an open run clarification question."""
        return await self._transport.request(
            "replyRunQuestion",
            RunQuestionReplyReceipt,
            path={"run_id": run_id, "question_id": question_id},
            body=reply,
            idempotency_key=idempotency_key,
        )

    async def cancel_question(
        self,
        run_id: str,
        question_id: str,
        request: RunQuestionCancelRequest,
        *,
        idempotency_key: str | None = None,
    ) -> RunQuestionCancelReceipt:
        """Cancel an open run clarification question idempotently."""
        return await self._transport.request(
            "cancelRunQuestion",
            RunQuestionCancelReceipt,
            path={"run_id": run_id, "question_id": question_id},
            body=request,
            idempotency_key=idempotency_key,
        )

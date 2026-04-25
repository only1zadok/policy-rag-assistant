from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

# Keep the demo layer isolated so it can be deleted without changing the core RAG modules.
if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.rag_app.main_direct import (
        generate_direct_answer,
        get_direct_answer_chain,
        validate_startup as validate_direct_startup,
    )
    from src.rag_app.billing_service import (
        BillingRecordMismatchError,
        BillingService,
        InvalidRefundAmountError,
    )
    from src.rag_app.context_service import ContextService
    from src.rag_app.models import (
        ApprovalTicket,
        RefundIssueResponse,
        RefundQuoteResponse,
    )
    from src.rag_app.qa_chain import FALLBACK_ANSWER, format_documents, get_answer_chain
    from src.rag_app.repositories import (
        CustomerRepository,
        InvoiceNotFoundError,
        InvoiceRepository,
        OrderNotFoundError,
        OrderRepository,
    )
    from src.rag_app.retriever import get_retriever
    from src.rag_app.settings import CHROMA_DIR, OPENAI_API_KEY, POLICY_FILE_PATH
    from src.rag_app.support_chat import (
        InMemorySupportSessionStore,
        SupportChatRequest,
        SupportChatResponse,
        SupportChatSessionService,
        SupportSessionNotFoundError,
    )
    from src.rag_app.support_orchestrator import SupportOrchestrator
else:
    from .main_direct import (
        generate_direct_answer,
        get_direct_answer_chain,
        validate_startup as validate_direct_startup,
    )
    from .billing_service import (
        BillingRecordMismatchError,
        BillingService,
        InvalidRefundAmountError,
    )
    from .context_service import ContextService
    from .models import ApprovalTicket, RefundIssueResponse, RefundQuoteResponse
    from .qa_chain import FALLBACK_ANSWER, format_documents, get_answer_chain
    from .repositories import (
        CustomerRepository,
        InvoiceNotFoundError,
        InvoiceRepository,
        OrderNotFoundError,
        OrderRepository,
    )
    from .retriever import get_retriever
    from .settings import CHROMA_DIR, OPENAI_API_KEY, POLICY_FILE_PATH
    from .support_chat import (
        InMemorySupportSessionStore,
        SupportChatRequest,
        SupportChatResponse,
        SupportChatSessionService,
        SupportSessionNotFoundError,
    )
    from .support_orchestrator import SupportOrchestrator


FRONTEND_PATH = Path(__file__).resolve().parent / "demo_frontend" / "index.html"

app = FastAPI(title="RAG Demo API", version="0.1.0")
support_chat_service = SupportChatSessionService(
    session_store=InMemorySupportSessionStore(),
    context_service=ContextService(
        customer_repository=CustomerRepository(),
        order_repository=OrderRepository(),
        invoice_repository=InvoiceRepository(),
    ),
    support_orchestrator=SupportOrchestrator(),
)
billing_service = BillingService(
    order_repository=OrderRepository(),
    invoice_repository=InvoiceRepository(),
)
BILLING_HTTP_ERRORS = (
    BillingRecordMismatchError,
    InvalidRefundAmountError,
    OrderNotFoundError,
    InvoiceNotFoundError,
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=20)


class SourcePreview(BaseModel):
    document_name: str
    chunk_index: int | str
    start_index: int | str
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourcePreview]


class RefundQuoteRequest(BaseModel):
    order_id: str = Field(..., min_length=1)
    invoice_id: str = Field(..., min_length=1)
    requested_amount_usd: Decimal = Field(..., gt=Decimal("0"))


class RefundIssueRequest(BaseModel):
    order_id: str = Field(..., min_length=1)
    invoice_id: str = Field(..., min_length=1)
    amount_usd: Decimal = Field(..., gt=Decimal("0"))


class ApprovalTicketRequest(BaseModel):
    order_id: str = Field(..., min_length=1)
    requested_amount_usd: Decimal = Field(..., gt=Decimal("0"))
    reason: str = Field(..., min_length=3, max_length=500)


def validate_demo_startup() -> None:
    """Check the local prerequisites the temporary web demo depends on."""
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is missing. Add it to your .env file first.")

    if not POLICY_FILE_PATH.exists():
        raise FileNotFoundError(
            f"Source document not found at {POLICY_FILE_PATH.resolve()}. "
            "Restore the configured text file, then rerun Phase 2 and Phase 3."
        )

    if not CHROMA_DIR.exists():
        raise FileNotFoundError(
            f"Chroma index not found at {CHROMA_DIR.resolve()}. "
            "Run Phase 3 indexing before starting the demo API."
        )

    if not FRONTEND_PATH.exists():
        raise FileNotFoundError(
            f"Demo frontend not found at {FRONTEND_PATH.resolve()}."
        )


def build_source_preview(source_document: Any) -> SourcePreview:
    """Convert a retrieved LangChain document into a compact UI-friendly source object."""
    compact_text = " ".join(source_document.page_content.split())
    snippet = compact_text[:140] + ("..." if len(compact_text) > 140 else "")

    return SourcePreview(
        document_name=str(source_document.metadata.get("document_name", "document")),
        chunk_index=source_document.metadata.get("chunk_index", "unknown"),
        start_index=source_document.metadata.get("start_index", "unknown"),
        snippet=snippet,
    )


def generate_demo_answer(question: str, k: int = 5) -> AskResponse:
    """Retrieve context first, then run the QA chain over that retrieved context."""
    retriever = get_retriever(k=k)
    source_documents = retriever.invoke(question)

    if not source_documents:
        return AskResponse(answer=FALLBACK_ANSWER, sources=[])

    context = format_documents(source_documents)
    answer = get_answer_chain().invoke(
        {
            "question": question,
            "context": context,
        }
    )

    return AskResponse(
        answer=answer,
        sources=[build_source_preview(document) for document in source_documents],
    )


def build_sse_event(event: str, payload: dict[str, Any]) -> str:
    """Encode one server-sent event message."""
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def stream_demo_answer(question: str, k: int = 5) -> Iterator[str]:
    """Stream the answer token-by-token after retrieval completes."""
    try:
        retriever = get_retriever(k=k)
        source_documents = retriever.invoke(question)
        source_previews = [
            build_source_preview(document).model_dump() for document in source_documents
        ]

        yield build_sse_event("sources", {"sources": source_previews})

        if not source_documents:
            yield build_sse_event("token", {"text": FALLBACK_ANSWER})
            yield build_sse_event("done", {"source_count": 0})
            return

        context = format_documents(source_documents)
        answer_chain = get_answer_chain()

        for text_chunk in answer_chain.stream(
            {
                "question": question,
                "context": context,
            }
        ):
            if text_chunk:
                yield build_sse_event("token", {"text": text_chunk})

        yield build_sse_event("done", {"source_count": len(source_documents)})
    except Exception as exc:
        yield build_sse_event("error", {"message": str(exc)})


def generate_direct_demo_answer(question: str) -> AskResponse:
    """Run the direct no-retrieval mode for API consumers."""
    answer = generate_direct_answer(question)
    return AskResponse(answer=answer, sources=[])


def raise_billing_http_error(exc: Exception) -> None:
    """Map known service/repository failures into explicit HTTP errors."""
    if isinstance(exc, (OrderNotFoundError, InvoiceNotFoundError)):
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if isinstance(exc, (BillingRecordMismatchError, InvalidRefundAmountError)):
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    raise exc


def stream_direct_demo_answer(question: str) -> Iterator[str]:
    """Stream a direct non-grounded answer without retrieval or sources."""
    try:
        yield build_sse_event("sources", {"sources": []})

        direct_chain = get_direct_answer_chain()
        for text_chunk in direct_chain.stream({"question": question}):
            if text_chunk:
                yield build_sse_event("token", {"text": text_chunk})

        yield build_sse_event("done", {"source_count": 0})
    except Exception as exc:
        yield build_sse_event("error", {"message": str(exc)})


@app.get("/")
def serve_demo_frontend() -> FileResponse:
    """Serve the temporary single-page demo UI."""
    validate_demo_startup()
    return FileResponse(FRONTEND_PATH)


@app.get("/health")
def healthcheck() -> dict[str, str]:
    """Small health endpoint for manual testing."""
    validate_demo_startup()
    return {"status": "ok"}


@app.post("/api/support/chat", response_model=SupportChatResponse)
def support_chat(payload: SupportChatRequest) -> SupportChatResponse:
    """Create or resume a support session and collect customer email first."""
    try:
        return support_chat_service.handle_turn(
            message=payload.message,
            session_id=payload.session_id,
        )
    except SupportSessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/billing/refund/quote", response_model=RefundQuoteResponse)
def quote_refund(payload: RefundQuoteRequest) -> RefundQuoteResponse:
    """Quote the policy-limited refund amount without issuing money."""
    try:
        return billing_service.quote_refund(
            order_id=payload.order_id,
            invoice_id=payload.invoice_id,
            requested_amount_usd=payload.requested_amount_usd,
        )
    except BILLING_HTTP_ERRORS as exc:
        raise_billing_http_error(exc)


@app.post("/api/billing/refund/issue", response_model=RefundIssueResponse)
def issue_refund(payload: RefundIssueRequest) -> RefundIssueResponse:
    """Issue a refund only from explicit order, invoice, and amount parameters."""
    try:
        return billing_service.issue_refund(
            order_id=payload.order_id,
            invoice_id=payload.invoice_id,
            amount_usd=payload.amount_usd,
        )
    except BILLING_HTTP_ERRORS as exc:
        raise_billing_http_error(exc)


@app.post("/api/billing/approval-ticket", response_model=ApprovalTicket)
def create_approval_ticket(payload: ApprovalTicketRequest) -> ApprovalTicket:
    """Create a deterministic manager-approval ticket for a requested refund."""
    try:
        return billing_service.create_approval_ticket(
            order_id=payload.order_id,
            requested_amount_usd=payload.requested_amount_usd,
            reason=payload.reason,
        )
    except BILLING_HTTP_ERRORS as exc:
        raise_billing_http_error(exc)


@app.post("/api/ask", response_model=AskResponse)
def ask_question(payload: AskRequest) -> AskResponse:
    """Accept a question from the demo UI and return the grounded answer plus sources."""
    try:
        validate_demo_startup()
        return generate_demo_answer(payload.question.strip(), k=payload.k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unexpected server error: {exc}") from exc


@app.post("/api/ask/stream")
def ask_question_stream(payload: AskRequest) -> StreamingResponse:
    """Stream the grounded answer so the frontend can render tokens incrementally."""
    try:
        validate_demo_startup()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return StreamingResponse(
        stream_demo_answer(payload.question.strip(), k=payload.k),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/direct/ask", response_model=AskResponse)
def ask_question_direct(payload: AskRequest) -> AskResponse:
    """Answer directly from the model without retrieval or source grounding."""
    try:
        validate_direct_startup()
        return generate_direct_demo_answer(payload.question.strip())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unexpected server error: {exc}") from exc


@app.post("/api/direct/ask/stream")
def ask_question_direct_stream(payload: AskRequest) -> StreamingResponse:
    """Stream a direct no-retrieval answer from a separate API namespace."""
    try:
        validate_direct_startup()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return StreamingResponse(
        stream_direct_demo_answer(payload.question.strip()),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

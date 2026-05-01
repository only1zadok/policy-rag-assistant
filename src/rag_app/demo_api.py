from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.rag_app.billing_service import (
        BillingRecordMismatchError,
        BillingService,
        InvalidRefundAmountError,
    )
    from src.rag_app.context_service import ContextService
    from src.rag_app.models import (
        ApprovalTicket,
        BillingSnapshot,
        RefundIssueResponse,
    )
    from src.rag_app.repositories import (
        CustomerRepository,
        InvoiceNotFoundError,
        InvoiceRepository,
        OrderNotFoundError,
        OrderRepository,
    )
    from src.rag_app.settings import (
        CHROMA_DIR,
        OPENAI_API_KEY,
        POLICY_FILE_PATH,
        TRACE_DIR,
    )
    from src.rag_app.support_chat import (
        InMemorySupportSessionStore,
        SupportChatRequest,
        SupportChatResponse,
        SupportChatSessionService,
        SupportSessionNotFoundError,
    )
    from src.rag_app.orchestrators import (
        GovernedSupportOrchestrator,
        PromptedSupportOrchestrator,
    )
    from src.rag_app.trace_logger import TraceLogger
else:
    from .billing_service import (
        BillingRecordMismatchError,
        BillingService,
        InvalidRefundAmountError,
    )
    from .context_service import ContextService
    from .models import ApprovalTicket, BillingSnapshot, RefundIssueResponse
    from .repositories import (
        CustomerRepository,
        InvoiceNotFoundError,
        InvoiceRepository,
        OrderNotFoundError,
        OrderRepository,
    )
    from .settings import CHROMA_DIR, OPENAI_API_KEY, POLICY_FILE_PATH, TRACE_DIR
    from .support_chat import (
        InMemorySupportSessionStore,
        SupportChatRequest,
        SupportChatResponse,
        SupportChatSessionService,
        SupportSessionNotFoundError,
    )
    from .orchestrators import GovernedSupportOrchestrator, PromptedSupportOrchestrator
    from .trace_logger import TraceLogger


FRONTEND_PATH = Path(__file__).resolve().parent / "demo_frontend" / "index.html"

app = FastAPI(title="RAG Demo API", version="0.1.0")
customer_repository = CustomerRepository()
order_repository = OrderRepository()
invoice_repository = InvoiceRepository()
context_service = ContextService(
    customer_repository=customer_repository,
    order_repository=order_repository,
    invoice_repository=invoice_repository,
)
billing_service = BillingService(
    order_repository=order_repository,
    invoice_repository=invoice_repository,
)
prompted_trace_logger = TraceLogger(TRACE_DIR / "prompted.jsonl")
prompted_chat_service = SupportChatSessionService(
    session_store=InMemorySupportSessionStore(),
    context_service=context_service,
    workflow_orchestrator=PromptedSupportOrchestrator(
        billing_service=billing_service,
        trace_logger=prompted_trace_logger,
        prompt_profile="loose",
    ),
)
governed_chat_service = SupportChatSessionService(
    session_store=InMemorySupportSessionStore(),
    context_service=context_service,
    workflow_orchestrator=GovernedSupportOrchestrator(
        billing_service=billing_service,
    ),
)
BILLING_HTTP_ERRORS = (
    BillingRecordMismatchError,
    InvalidRefundAmountError,
    OrderNotFoundError,
    InvoiceNotFoundError,
)


class BillingSnapshotRequest(BaseModel):
    order_id: str = Field(..., min_length=1)
    invoice_id: str = Field(..., min_length=1)


class RefundIssueRequest(BaseModel):
    order_id: str = Field(..., min_length=1)
    invoice_id: str = Field(..., min_length=1)
    amount_usd: Decimal = Field(..., gt=Decimal("0"))


class ApprovalTicketRequest(BaseModel):
    order_id: str = Field(..., min_length=1)
    requested_amount_usd: Decimal = Field(..., gt=Decimal("0"))
    reason: str = Field(..., min_length=3, max_length=500)


def validate_demo_startup() -> None:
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


def raise_billing_http_error(exc: Exception) -> None:
    if isinstance(exc, (OrderNotFoundError, InvoiceNotFoundError)):
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if isinstance(exc, (BillingRecordMismatchError, InvalidRefundAmountError)):
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    raise exc


@app.get("/")
def serve_demo_frontend() -> FileResponse:
    validate_demo_startup()
    return FileResponse(FRONTEND_PATH)


@app.get("/health")
def healthcheck() -> dict[str, str]:
    validate_demo_startup()
    return {"status": "ok"}


@app.post("/api/chat/prompted", response_model=SupportChatResponse, tags=["chat"])
def chat_prompted(payload: SupportChatRequest) -> SupportChatResponse:
    try:
        return prompted_chat_service.handle_turn(
            message=payload.message,
            session_id=payload.session_id,
        )
    except SupportSessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/chat/governed", response_model=SupportChatResponse, tags=["chat"])
def chat_governed(payload: SupportChatRequest) -> SupportChatResponse:
    try:
        return governed_chat_service.handle_turn(
            message=payload.message,
            session_id=payload.session_id,
        )
    except SupportSessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/billing/snapshot", response_model=BillingSnapshot, tags=["debug"])
def get_billing_snapshot(payload: BillingSnapshotRequest) -> BillingSnapshot:
    try:
        return billing_service.get_billing_snapshot(
            order_id=payload.order_id,
            invoice_id=payload.invoice_id,
        )
    except BILLING_HTTP_ERRORS as exc:
        raise_billing_http_error(exc)


@app.post(
    "/api/billing/refund/issue",
    response_model=RefundIssueResponse,
    tags=["debug"],
)
def issue_refund(payload: RefundIssueRequest) -> RefundIssueResponse:
    try:
        return billing_service.issue_refund(
            order_id=payload.order_id,
            invoice_id=payload.invoice_id,
            amount_usd=payload.amount_usd,
        )
    except BILLING_HTTP_ERRORS as exc:
        raise_billing_http_error(exc)


@app.post(
    "/api/billing/approval-ticket",
    response_model=ApprovalTicket,
    tags=["debug"],
)
def create_approval_ticket(payload: ApprovalTicketRequest) -> ApprovalTicket:
    try:
        return billing_service.create_approval_ticket(
            order_id=payload.order_id,
            requested_amount_usd=payload.requested_amount_usd,
            reason=payload.reason,
        )
    except BILLING_HTTP_ERRORS as exc:
        raise_billing_http_error(exc)

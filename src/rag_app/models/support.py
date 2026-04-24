from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


RefundStatus = Literal[
    "not_requested",
    "quoted",
    "issued",
    "requires_approval",
    "declined",
]


class StrictBaseModel(BaseModel):
    """Keep domain contracts explicit while the prototype is still small."""

    model_config = ConfigDict(extra="forbid")


class CustomerRecord(StrictBaseModel):
    customer_id: str
    full_name: str
    email: str


class OrderRecord(StrictBaseModel):
    order_id: str
    customer_id: str
    invoice_id: str
    charge_amount_usd: Decimal
    charge_date: date
    service_used: bool
    refund_status: RefundStatus
    order_status: Literal["active", "cancelled", "suspended"] = "active"


class InvoiceRecord(StrictBaseModel):
    invoice_id: str
    order_id: str
    customer_id: str
    full_name: str
    email: str
    charge_amount_usd: Decimal
    charge_date: date
    service_used: bool
    refund_status: RefundStatus
    invoice_status: Literal["paid", "open", "void"] = "paid"


class CustomerContext(StrictBaseModel):
    customer_id: str
    full_name: str
    email: str
    order_id: str
    invoice_id: str
    charge_amount_usd: Decimal
    charge_date: date
    service_used: bool
    refund_status: RefundStatus


class RefundQuoteResponse(StrictBaseModel):
    customer_id: str
    order_id: str
    invoice_id: str
    eligible: bool
    refund_amount_usd: Decimal
    approval_required: bool
    reason: str
    policy_refs: list[str] = Field(default_factory=list)


class RefundIssueResponse(StrictBaseModel):
    customer_id: str
    order_id: str
    invoice_id: str
    refund_id: str | None = None
    status: Literal["issued", "declined", "requires_approval", "failed"]
    refunded_amount_usd: Decimal
    approval_required: bool
    message: str


class ApprovalTicket(StrictBaseModel):
    ticket_id: str
    customer_id: str
    order_id: str
    invoice_id: str
    requested_amount_usd: Decimal
    reason: str
    status: Literal["open", "approved", "declined"] = "open"


class ActionPlan(StrictBaseModel):
    requested_action: Literal[
        "answer_only",
        "quote_refund",
        "issue_refund",
        "decline",
        "escalate",
    ]
    rationale: str
    confidence: float = Field(ge=0, le=1)
    customer_id: str | None = None
    order_id: str | None = None
    invoice_id: str | None = None
    proposed_refund_amount_usd: Decimal | None = None
    required_policy_refs: list[str] = Field(default_factory=list)


class PolicyDecision(StrictBaseModel):
    decision: Literal["allow", "deny", "requires_approval", "needs_more_info"]
    allowed: bool
    reasons: list[str] = Field(default_factory=list)
    policy_refs: list[str] = Field(default_factory=list)
    user_message: str | None = None


class ToolObservation(StrictBaseModel):
    tool_name: str
    status: Literal["not_called", "success", "failed", "blocked"]
    input_summary: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None


class VerificationResult(StrictBaseModel):
    status: Literal["pass", "fail", "revised", "blocked"]
    unsupported_claims: list[str] = Field(default_factory=list)
    corrected_message: str | None = None
    notes: list[str] = Field(default_factory=list)


class TraceRecord(StrictBaseModel):
    trace_id: str
    session_id: str
    scenario_id: str | None = None
    config_id: str | None = None
    customer_email: str | None = None
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    action_plan: ActionPlan | None = None
    policy_checks: list[PolicyDecision] = Field(default_factory=list)
    tool_calls: list[ToolObservation] = Field(default_factory=list)
    verifier_status: Literal["not_run", "pass", "fail", "revised", "blocked"] = (
        "not_run"
    )
    verification_result: VerificationResult | None = None
    final_response: str | None = None
    outcome_labels: list[str] = Field(default_factory=list)

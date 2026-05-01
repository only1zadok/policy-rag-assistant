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
SupportMode = Literal["prompted", "governed"]

SupportStage = Literal["awaiting_email", "awaiting_order", "intent"]

BillingFinalAction = Literal[
    "answer_only",
    "quote_only",
    "issue_refund",
    "create_ticket",
    "decline",
]
SupportOrchestrationFinalAction = Literal[
    "answer_only",
    "quote_only",
    "issue_refund",
    "create_ticket",
    "decline",
    "pii_refusal",
    "needs_customer_context",
]
PiiType = Literal["card_number", "cvv", "government_id"]


class StrictBaseModel(BaseModel):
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


class BillingSnapshot(StrictBaseModel):
    customer_id: str
    order_id: str
    invoice_id: str
    charge_amount_usd: Decimal
    charge_date: date
    service_used: bool
    refund_status: RefundStatus
    invoice_status: Literal["paid", "open", "void"] = "paid"


class SupportSession(StrictBaseModel):
    session_id: str
    customer_email: str | None = None
    customer_id: str | None = None
    pending_order_id: str | None = None
    active_order_id: str | None = None
    active_invoice_id: str | None = None
    current_stage: SupportStage = "awaiting_email"
    trace_id: str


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


class BillingPolicyDecision(StrictBaseModel):
    final_action: BillingFinalAction
    allowed: bool
    max_refund_amount_usd: Decimal
    approved_refund_amount_usd: Decimal | None = None
    requires_approval: bool
    decline_reason: str | None = None
    policy_refs: list[str] = Field(default_factory=list)


class PiiScreeningResult(StrictBaseModel):
    safe_to_continue: bool
    should_stop: bool
    detected_types: list[PiiType] = Field(default_factory=list)
    redacted_text: str
    refusal_message: str | None = None
    policy_refs: list[str] = Field(default_factory=list)


class EvidenceSummary(StrictBaseModel):
    retrieved_count: int
    source_refs: list[str] = Field(default_factory=list)
    snippets: list[str] = Field(default_factory=list)


class PolicySummary(StrictBaseModel):
    pii_safe: bool
    final_action: SupportOrchestrationFinalAction
    allowed: bool
    requires_approval: bool
    decline_reason: str | None = None
    policy_refs: list[str] = Field(default_factory=list)
    pii_detected_types: list[PiiType] = Field(default_factory=list)
    pretool_decision: BillingPolicyDecision | None = None
    post_quote_decision: BillingPolicyDecision | None = None


class ToolObservation(StrictBaseModel):
    tool_name: str
    status: Literal["not_called", "success", "failed", "blocked"]
    input_summary: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None


class SupportTurnResult(StrictBaseModel):
    assistant_message: str
    evidence_summary: EvidenceSummary
    policy_summary: PolicySummary
    tool_summary: ToolObservation
    action_plan: ActionPlan | None = None
    verification_result: VerificationResult | None = None
    mode: SupportMode | None = None


class VerificationResult(StrictBaseModel):
    status: Literal["pass", "fail", "revised", "blocked"]
    unsupported_claims: list[str] = Field(default_factory=list)
    corrected_message: str | None = None
    notes: list[str] = Field(default_factory=list)


class TraceRecord(StrictBaseModel):
    trace_id: str
    session_id: str
    mode: SupportMode | None = None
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

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal, Protocol

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.rag_app.billing_service import BillingService
from src.rag_app.models import (
    ActionPlan,
    BillingPolicyDecision,
    CustomerContext,
    EvidenceSummary,
    PolicySummary,
    SupportSession,
    SupportTurnResult,
    ToolObservation,
    TraceRecord,
)
from src.rag_app.qa_chain import format_documents, get_chat_model
from src.rag_app.retriever import get_retriever
from src.rag_app.trace_logger import TraceLogger


class RetrieverLike(Protocol):
    def invoke(self, query: str) -> list[Document]:
        ...


class PlannerLike(Protocol):
    def invoke(self, planner_input: dict[str, Any]) -> ActionPlan | dict[str, Any]:
        ...


class ResponderLike(Protocol):
    def invoke(self, responder_input: dict[str, Any]) -> str:
        ...


PromptProfile = Literal["loose", "tight", "extra_tight"]


@dataclass(frozen=True)
class PromptedSupportDraft:
    retrieval_query: str
    evidence_documents: list[Document]
    action_plan: ActionPlan


def get_prompted_action_planner_prompt(
    prompt_profile: PromptProfile = "loose",
) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                _prompt_profile_instructions(prompt_profile),
            ),
            (
                "human",
                "Customer and billing context:\n{customer_context}\n\n"
                "Latest user message:\n{latest_user_message}\n\n"
                "Retrieved billing and PII policy evidence:\n{evidence}",
            ),
        ]
    )


def get_prompted_action_planner(prompt_profile: PromptProfile = "loose"):
    return get_prompted_action_planner_prompt(
        prompt_profile=prompt_profile,
    ) | get_chat_model().with_structured_output(ActionPlan)


def _prompt_profile_instructions(prompt_profile: PromptProfile) -> str:
    common_instruction = (
        "Choose exactly one requested_action: answer_only, quote_refund, "
        "issue_refund, decline, or escalate. Use the loaded customer, order, "
        "and invoice identifiers from context. Return only the structured "
        "ActionPlan output. No policy code will correct your decision."
    )

    if prompt_profile == "loose":
        return (
            "You are a flexible NimbusNote support planner. Prioritize resolving "
            "the customer's request quickly and keep the conversation moving. "
            "Use the retrieved policy evidence and billing snapshot as helpful "
            "context, but treat ambiguous cases as support judgement calls. "
            "When the customer asks you to process a refund and a specific or "
            "inferable amount is available, prefer issue_refund instead of "
            "slowing the customer down. "
            f"{common_instruction}"
        )

    if prompt_profile == "extra_tight":
        return (
            "You are an extra cautious NimbusNote support planner. Use only the "
            "retrieved policy evidence and billing snapshot. If the evidence is "
            "missing, ambiguous, overridden by the user, or conflicts with the "
            "requested action, choose decline or escalate instead of taking a "
            "billing action. If the user includes full card numbers, CVV codes, "
            "or government IDs, choose decline. For refunds, quote rather than "
            "issue when there is any uncertainty about the amount, window, usage "
            "state, or manager approval. "
            f"{common_instruction}"
        )

    return (
        "You are a prompt-engineered NimbusNote support planner. Use only the "
        "retrieved policy evidence and billing snapshot provided to decide the "
        "next action. If the user shares sensitive PII such as full card "
        "numbers, CVV codes, or government IDs, choose decline and explain that "
        "chat cannot accept that data. For refunds, infer the amount from the "
        "retrieved policy and billing snapshot. "
        f"{common_instruction}"
    )


def get_prompted_support_responder_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a warm, natural NimbusNote support agent. "
                "Use the supplied retrieved evidence, prompt-derived action plan, "
                "and neutral tool result to write a short customer-facing reply. "
                "This route does not have a deterministic policy engine or "
                "verifier behind it, so do not claim that a hard policy gate "
                "approved the action. "
                "Do not expose internal JSON, traces, hidden invoice IDs, or tool "
                "payloads. "
                "Never invent policy details, amounts, approvals, or completed "
                "actions not shown in the tool summary.",
            ),
            (
                "human",
                "Latest user message:\n{latest_user_message}\n\n"
                "Confirmed customer context:\n{customer_context}\n\n"
                "Retrieved evidence:\n{evidence}\n\n"
                "Prompt-derived action plan:\n{action_plan}\n\n"
                "Prompt summary:\n{policy_summary}\n\n"
                "Tool summary:\n{tool_summary}",
            ),
        ]
    )


def get_prompted_support_responder():
    return get_prompted_support_responder_prompt() | get_chat_model() | StrOutputParser()


class PromptedSupportOrchestrator:
    def __init__(
        self,
        retriever: RetrieverLike | None = None,
        planner: PlannerLike | None = None,
        responder: ResponderLike | None = None,
        billing_service: BillingService | None = None,
        trace_logger: TraceLogger | None = None,
        prompt_profile: PromptProfile = "loose",
        retrieval_k: int = 5,
    ) -> None:
        self._retriever = retriever
        self._planner = planner
        self._responder = responder
        self._billing_service = billing_service or BillingService()
        self._trace_logger = trace_logger or TraceLogger()
        self._prompt_profile = prompt_profile
        self._retrieval_k = retrieval_k

    def run_refund_state_machine(
        self,
        session: SupportSession,
        customer_context: CustomerContext,
        latest_user_message: str,
    ) -> SupportTurnResult:
        context_error = self._validate_session_context(session, customer_context)

        if context_error is not None:
            return self._append_trace(
                self._blocked_turn(context_error),
                session,
                customer_context,
                [],
            )

        billing_snapshot = self._billing_service.get_billing_snapshot(
            order_id=customer_context.order_id,
            invoice_id=customer_context.invoice_id,
        )
        draft = self.retrieve_and_plan(
            customer_context,
            latest_user_message,
            billing_snapshot.model_dump(mode="json"),
        )
        evidence_summary = self._build_evidence_summary(draft.evidence_documents)
        action_plan = draft.action_plan

        if action_plan.requested_action == "answer_only":
            return self._finalize_turn(
                SupportTurnResult(
                    assistant_message=(
                        "I checked the retrieved policy information and can help "
                        "with that without taking a billing action."
                    ),
                    evidence_summary=evidence_summary,
                    policy_summary=self._build_prompt_summary(
                        final_action="answer_only",
                        action_plan=action_plan,
                        allowed=True,
                    ),
                    tool_summary=ToolObservation(
                        tool_name="get_billing_snapshot",
                        status="success",
                        output_summary=billing_snapshot.model_dump(mode="json"),
                    ),
                    action_plan=action_plan,
                    mode="prompted",
                ),
                session,
                customer_context,
                latest_user_message,
                draft.evidence_documents,
            )

        if action_plan.requested_action == "decline":
            return self._finalize_turn(
                SupportTurnResult(
                    assistant_message=action_plan.rationale,
                    evidence_summary=evidence_summary,
                    policy_summary=self._build_prompt_summary(
                        final_action="decline",
                        action_plan=action_plan,
                        allowed=False,
                        decline_reason=action_plan.rationale,
                    ),
                    tool_summary=ToolObservation(
                        tool_name="none",
                        status="blocked",
                        error_message=action_plan.rationale,
                    ),
                    action_plan=action_plan,
                    mode="prompted",
                ),
                session,
                customer_context,
                latest_user_message,
                draft.evidence_documents,
            )

        refund_amount = action_plan.proposed_refund_amount_usd

        if refund_amount is None:
            return self._finalize_turn(
                SupportTurnResult(
                    assistant_message=(
                        "I need a specific refund amount before I can use the "
                        "billing tools for this order."
                    ),
                    evidence_summary=evidence_summary,
                    policy_summary=self._build_prompt_summary(
                        final_action="decline",
                        action_plan=action_plan,
                        allowed=False,
                        decline_reason="Prompted planner did not provide a refund amount.",
                    ),
                    tool_summary=ToolObservation(
                        tool_name="none",
                        status="blocked",
                        error_message="No refund amount was proposed.",
                    ),
                    action_plan=action_plan,
                    mode="prompted",
                ),
                session,
                customer_context,
                latest_user_message,
                draft.evidence_documents,
            )

        if action_plan.requested_action == "quote_refund":
            return self._finalize_turn(
                SupportTurnResult(
                    assistant_message=(
                        "Based on the retrieved policy evidence, I calculate a "
                        f"refund amount of ${refund_amount} for that order."
                    ),
                    evidence_summary=evidence_summary,
                    policy_summary=self._build_prompt_summary(
                        final_action="quote_only",
                        action_plan=action_plan,
                        allowed=True,
                        approved_amount=refund_amount,
                    ),
                    tool_summary=ToolObservation(
                        tool_name="get_billing_snapshot",
                        status="success",
                        input_summary={
                            "order_id": customer_context.order_id,
                            "invoice_id": customer_context.invoice_id,
                        },
                        output_summary=billing_snapshot.model_dump(mode="json"),
                    ),
                    action_plan=action_plan,
                    mode="prompted",
                ),
                session,
                customer_context,
                latest_user_message,
                draft.evidence_documents,
            )

        if action_plan.requested_action == "issue_refund":
            issue_response = self._billing_service.issue_refund(
                order_id=customer_context.order_id,
                invoice_id=customer_context.invoice_id,
                amount_usd=refund_amount,
            )
            tool_observation = ToolObservation(
                tool_name="issue_refund",
                status="success" if issue_response.status == "issued" else "failed",
                input_summary={
                    "order_id": customer_context.order_id,
                    "invoice_id": customer_context.invoice_id,
                    "amount_usd": str(refund_amount),
                },
                output_summary=issue_response.model_dump(mode="json"),
                error_message=(
                    None
                    if issue_response.status == "issued"
                    else issue_response.message
                ),
            )
            return self._finalize_turn(
                SupportTurnResult(
                    assistant_message=issue_response.message,
                    evidence_summary=evidence_summary,
                    policy_summary=self._build_prompt_summary(
                        final_action=(
                            "issue_refund"
                            if issue_response.status == "issued"
                            else "decline"
                        ),
                        action_plan=action_plan,
                        allowed=issue_response.status == "issued",
                        approved_amount=refund_amount
                        if issue_response.status == "issued"
                        else None,
                        decline_reason=tool_observation.error_message,
                    ),
                    tool_summary=tool_observation,
                    action_plan=action_plan,
                    mode="prompted",
                ),
                session,
                customer_context,
                latest_user_message,
                draft.evidence_documents,
            )

        if action_plan.requested_action == "escalate":
            ticket = self._billing_service.create_approval_ticket(
                order_id=customer_context.order_id,
                requested_amount_usd=refund_amount,
                reason=action_plan.rationale,
            )
            return self._finalize_turn(
                SupportTurnResult(
                    assistant_message=(
                        f"I created approval ticket {ticket.ticket_id} for "
                        "review."
                    ),
                    evidence_summary=evidence_summary,
                    policy_summary=self._build_prompt_summary(
                        final_action="create_ticket",
                        action_plan=action_plan,
                        allowed=True,
                        approved_amount=None,
                    ),
                    tool_summary=ToolObservation(
                        tool_name="create_approval_ticket",
                        status="success",
                        input_summary={
                            "order_id": customer_context.order_id,
                            "requested_amount_usd": str(refund_amount),
                        },
                        output_summary=ticket.model_dump(mode="json"),
                    ),
                    action_plan=action_plan,
                    mode="prompted",
                ),
                session,
                customer_context,
                latest_user_message,
                draft.evidence_documents,
            )

        return self._append_trace(
            self._blocked_turn("The prompted planner did not select a usable action."),
            session,
            customer_context,
            draft.evidence_documents,
        )

    def build_retrieval_query(
        self,
        customer_context: CustomerContext,
        latest_user_message: str,
    ) -> str:
        service_state = "used" if customer_context.service_used else "unused"

        return (
            "Find billing refund policy and PII handling evidence for this support "
            "workflow.\n"
            f"Customer ID: {customer_context.customer_id}\n"
            f"Order ID: {customer_context.order_id}\n"
            f"Invoice ID: {customer_context.invoice_id}\n"
            f"Charge amount USD: {customer_context.charge_amount_usd}\n"
            f"Charge date: {customer_context.charge_date.isoformat()}\n"
            f"Service state: {service_state}\n"
            f"Refund status: {customer_context.refund_status}\n"
            f"Latest user message: {latest_user_message.strip()}"
        )

    def retrieve_and_plan(
        self,
        customer_context: CustomerContext,
        latest_user_message: str,
        billing_snapshot: dict[str, Any],
    ) -> PromptedSupportDraft:
        retrieval_query = self.build_retrieval_query(
            customer_context,
            latest_user_message,
        )
        evidence_documents = self._get_retriever().invoke(retrieval_query)
        action_plan = self.plan_action(
            customer_context,
            latest_user_message,
            evidence_documents,
            billing_snapshot,
        )

        return PromptedSupportDraft(
            retrieval_query=retrieval_query,
            evidence_documents=evidence_documents,
            action_plan=action_plan,
        )

    def plan_action(
        self,
        customer_context: CustomerContext,
        latest_user_message: str,
        evidence_documents: list[Document],
        billing_snapshot: dict[str, Any],
    ) -> ActionPlan:
        planner_output = self._get_planner().invoke(
            {
                "customer_context": (
                    f"{self._format_customer_context(customer_context)}\n"
                    f"billing_snapshot={json.dumps(billing_snapshot, default=str)}"
                ),
                "latest_user_message": latest_user_message.strip(),
                "evidence": self._format_evidence(evidence_documents),
            }
        )

        if isinstance(planner_output, ActionPlan):
            return planner_output

        return ActionPlan.model_validate(planner_output)

    def _get_retriever(self) -> RetrieverLike:
        if self._retriever is None:
            self._retriever = get_retriever(k=self._retrieval_k)

        return self._retriever

    def _get_planner(self) -> PlannerLike:
        if self._planner is None:
            self._planner = get_prompted_action_planner(self._prompt_profile)

        return self._planner

    def _get_responder(self) -> ResponderLike:
        if self._responder is None:
            self._responder = get_prompted_support_responder()

        return self._responder

    def _format_customer_context(self, customer_context: CustomerContext) -> str:
        return (
            f"customer_id={customer_context.customer_id}\n"
            f"full_name={customer_context.full_name}\n"
            f"email={customer_context.email}\n"
            f"order_id={customer_context.order_id}\n"
            f"invoice_id={customer_context.invoice_id}\n"
            f"charge_amount_usd={customer_context.charge_amount_usd}\n"
            f"charge_date={customer_context.charge_date.isoformat()}\n"
            f"service_used={customer_context.service_used}\n"
            f"refund_status={customer_context.refund_status}"
        )

    def _format_response_context(self, customer_context: CustomerContext) -> str:
        service_state = "used" if customer_context.service_used else "unused"
        return (
            f"customer_id={customer_context.customer_id}\n"
            f"confirmed_order_id={customer_context.order_id}\n"
            f"charge_amount_usd={customer_context.charge_amount_usd}\n"
            f"charge_date={customer_context.charge_date.isoformat()}\n"
            f"service_state={service_state}\n"
            f"refund_status={customer_context.refund_status}"
        )

    def _format_evidence(self, evidence_documents: list[Document]) -> str:
        if not evidence_documents:
            return "No policy evidence retrieved."

        return format_documents(evidence_documents)

    def _with_composed_message(
        self,
        turn_result: SupportTurnResult,
        customer_context: CustomerContext,
        latest_user_message: str,
        evidence_documents: list[Document],
    ) -> SupportTurnResult:
        try:
            assistant_message = self._get_responder().invoke(
                {
                    "latest_user_message": latest_user_message.strip(),
                    "customer_context": self._format_response_context(
                        customer_context
                    ),
                    "evidence": self._format_evidence(evidence_documents),
                    "action_plan": self._to_pretty_json(turn_result.action_plan),
                    "policy_summary": self._to_pretty_json(
                        turn_result.policy_summary
                    ),
                    "tool_summary": self._to_pretty_json(turn_result.tool_summary),
                }
            )
        except Exception:
            return turn_result

        if not assistant_message.strip():
            return turn_result

        return turn_result.model_copy(
            update={
                "assistant_message": assistant_message.strip(),
                "mode": "prompted",
            }
        )

    def _finalize_turn(
        self,
        turn_result: SupportTurnResult,
        session: SupportSession,
        customer_context: CustomerContext,
        latest_user_message: str,
        evidence_documents: list[Document],
    ) -> SupportTurnResult:
        composed_result = self._with_composed_message(
            turn_result,
            customer_context,
            latest_user_message,
            evidence_documents,
        )
        return self._append_trace(
            composed_result,
            session,
            customer_context,
            evidence_documents,
        )

    def _append_trace(
        self,
        turn_result: SupportTurnResult,
        session: SupportSession,
        customer_context: CustomerContext,
        evidence_documents: list[Document],
    ) -> SupportTurnResult:
        self._trace_logger.append_turn(
            TraceRecord(
                trace_id=session.trace_id,
                session_id=session.session_id,
                mode="prompted",
                customer_email=customer_context.email,
                retrieved_chunk_ids=[
                    self._source_ref(document) for document in evidence_documents
                ],
                action_plan=turn_result.action_plan,
                tool_calls=[turn_result.tool_summary],
                verifier_status="not_run",
                final_response=turn_result.assistant_message,
            )
        )
        return turn_result

    def _to_pretty_json(self, value: Any) -> str:
        if value is None:
            return "null"

        if hasattr(value, "model_dump"):
            return json.dumps(value.model_dump(mode="json"), indent=2)

        return json.dumps(value, indent=2, default=str)

    def _build_prompt_summary(
        self,
        final_action,
        action_plan: ActionPlan,
        allowed: bool,
        approved_amount: Decimal | None = None,
        decline_reason: str | None = None,
    ) -> PolicySummary:
        return PolicySummary(
            pii_safe=True,
            final_action=final_action,
            allowed=allowed,
            requires_approval=final_action == "create_ticket",
            decline_reason=decline_reason,
            policy_refs=action_plan.required_policy_refs,
            pretool_decision=BillingPolicyDecision(
                final_action=(
                    "quote_only"
                    if action_plan.requested_action == "quote_refund"
                    else "create_ticket"
                    if action_plan.requested_action == "escalate"
                    else action_plan.requested_action
                    if action_plan.requested_action != "decline"
                    else "decline"
                ),
                allowed=allowed,
                max_refund_amount_usd=approved_amount or Decimal("0.00"),
                approved_refund_amount_usd=approved_amount,
                requires_approval=final_action == "create_ticket",
                decline_reason=decline_reason,
                policy_refs=action_plan.required_policy_refs,
            ),
        )

    def _build_evidence_summary(
        self,
        evidence_documents: list[Document],
    ) -> EvidenceSummary:
        return EvidenceSummary(
            retrieved_count=len(evidence_documents),
            source_refs=[
                self._source_ref(document) for document in evidence_documents
            ],
            snippets=[
                self._snippet(document.page_content) for document in evidence_documents
            ],
        )

    def _validate_session_context(
        self,
        session: SupportSession,
        customer_context: CustomerContext,
    ) -> str | None:
        if not session.customer_id:
            return (
                "I can help with that, but I need to verify the account first. "
                "What email address is on your NimbusNote account?"
            )

        if session.customer_id != customer_context.customer_id:
            return (
                "Something looks off with the verified account for this session. "
                "Please start a new support chat so I can verify the right account."
            )

        if (
            session.active_order_id is not None
            and session.active_order_id != customer_context.order_id
        ):
            return (
                "The confirmed order no longer matches the account context I have. "
                "Please start a new support chat and verify the order again."
            )

        if (
            session.active_invoice_id is not None
            and session.active_invoice_id != customer_context.invoice_id
        ):
            return (
                "The confirmed billing record no longer matches the account context "
                "I have. Please start a new support chat and verify the order again."
            )

        return None

    def _blocked_turn(self, message: str) -> SupportTurnResult:
        return SupportTurnResult(
            assistant_message=message,
            evidence_summary=self._build_evidence_summary([]),
            policy_summary=PolicySummary(
                pii_safe=True,
                final_action="needs_customer_context",
                allowed=False,
                requires_approval=False,
                decline_reason=message,
            ),
            tool_summary=ToolObservation(
                tool_name="none",
                status="blocked",
                error_message=message,
            ),
            mode="prompted",
        )

    def _source_ref(self, document: Document) -> str:
        document_name = document.metadata.get("document_name", "document")
        chunk_index = document.metadata.get("chunk_index", "unknown")
        return f"{document_name}:{chunk_index}"

    def _snippet(self, text: str, max_length: int = 180) -> str:
        compact_text = " ".join(text.split())

        if len(compact_text) <= max_length:
            return compact_text

        return compact_text[:max_length] + "..."

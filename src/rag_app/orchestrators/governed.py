from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Protocol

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
)
from src.rag_app.policy_engine import PolicyEngine
from src.rag_app.qa_chain import format_documents, get_chat_model
from src.rag_app.retriever import get_retriever
from src.rag_app.verifier import SupportResponseVerifier


class RetrieverLike(Protocol):
    def invoke(self, query: str) -> list[Document]:
        ...


class PlannerLike(Protocol):
    def invoke(self, planner_input: dict[str, Any]) -> ActionPlan | dict[str, Any]:
        ...


class ResponderLike(Protocol):
    def invoke(self, responder_input: dict[str, Any]) -> str:
        ...


@dataclass(frozen=True)
class SupportOrchestrationDraft:
    retrieval_query: str
    evidence_documents: list[Document]
    action_plan: ActionPlan


def get_action_planner_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict support-workflow planner. "
                "Return only the structured ActionPlan output. "
                "Do not call billing tools. "
                "Only choose quote_refund, issue_refund, or escalate when the "
                "user is clearly asking for a refund action or refund amount. "
                "For greetings, clarifying questions, policy explanations, or "
                "general conversation, choose answer_only. "
                "Choose exactly one requested_action: "
                "answer_only for general answers, "
                "quote_refund for refund eligibility or amount questions, "
                "issue_refund only when the user explicitly asks to process a refund, "
                "decline when the request is clearly unsupported or unsafe, "
                "or escalate when the evidence suggests manager review is needed. "
                "Use the loaded customer, order, and invoice identifiers from context. "
                "Do not invent missing amounts or identifiers.",
            ),
            (
                "human",
                "Customer context:\n{customer_context}\n\n"
                "Latest user message:\n{latest_user_message}\n\n"
                "Retrieved billing and PII policy evidence:\n{evidence}",
            ),
        ]
    )


def get_support_responder_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a warm, natural NimbusNote support agent. "
                "Your job is to turn the supplied evidence, policy outcome, and "
                "tool result into a short customer-facing reply. "
                "Sound like a helpful person, not a workflow log. "
                "Do not expose internal JSON, traces, hidden invoice IDs, tool "
                "payloads, or policy-engine mechanics. "
                "If a tool completed an action, say what happened plainly and "
                "reassure the customer about the next step. "
                "If no tool was needed, answer the user's actual message from the "
                "retrieved policy evidence without forcing a refund workflow. "
                "If policy declined the request, be empathetic, give the clear "
                "customer-facing reason, and offer a useful next step when one is "
                "available. "
                "Never invent policy details, amounts, approvals, or completed "
                "actions not shown in the tool summary.",
            ),
            (
                "human",
                "Latest user message:\n{latest_user_message}\n\n"
                "Confirmed customer context:\n{customer_context}\n\n"
                "Retrieved evidence:\n{evidence}\n\n"
                "Action plan:\n{action_plan}\n\n"
                "Policy summary:\n{policy_summary}\n\n"
                "Tool summary:\n{tool_summary}",
            ),
        ]
    )


def get_action_planner():
    return get_action_planner_prompt() | get_chat_model().with_structured_output(
        ActionPlan
    )


def get_support_responder():
    return get_support_responder_prompt() | get_chat_model() | StrOutputParser()


class GovernedSupportOrchestrator:
    def __init__(
        self,
        retriever: RetrieverLike | None = None,
        planner: PlannerLike | None = None,
        responder: ResponderLike | None = None,
        policy_engine: PolicyEngine | None = None,
        billing_service: BillingService | None = None,
        verifier: SupportResponseVerifier | None = None,
        retrieval_k: int = 5,
    ) -> None:
        self._retriever = retriever
        self._planner = planner
        self._responder = responder
        self._policy_engine = policy_engine or PolicyEngine()
        self._billing_service = billing_service or BillingService()
        self._verifier = verifier or SupportResponseVerifier()
        self._retrieval_k = retrieval_k

    def run_refund_state_machine(
        self,
        session: SupportSession,
        customer_context: CustomerContext,
        latest_user_message: str,
    ) -> SupportTurnResult:
        context_error = self._validate_session_context(session, customer_context)

        if context_error is not None:
            return self._with_verified_message(
                self._blocked_turn(
                    assistant_message=context_error,
                    final_action="needs_customer_context",
                    decline_reason=context_error,
                )
            )

        pii_result = self._policy_engine.screen_pii(latest_user_message)

        if pii_result.should_stop:
            return self._with_verified_message(
                SupportTurnResult(
                    assistant_message=pii_result.refusal_message or "",
                    evidence_summary=self._build_evidence_summary([]),
                    policy_summary=PolicySummary(
                        pii_safe=False,
                        final_action="pii_refusal",
                        allowed=False,
                        requires_approval=False,
                        decline_reason=pii_result.refusal_message,
                        policy_refs=pii_result.policy_refs,
                        pii_detected_types=pii_result.detected_types,
                    ),
                    tool_summary=ToolObservation(
                        tool_name="none",
                        status="blocked",
                        input_summary={"redacted_text": pii_result.redacted_text},
                        error_message=pii_result.refusal_message,
                    ),
                    mode="governed",
                ),
            )

        draft = self.retrieve_and_plan(customer_context, latest_user_message)
        evidence_summary = self._build_evidence_summary(draft.evidence_documents)
        billing_snapshot = self._billing_service.get_billing_snapshot(
            order_id=customer_context.order_id,
            invoice_id=customer_context.invoice_id,
        )
        pretool_decision = self._policy_engine.evaluate_pretool(
            draft.action_plan,
            customer_context,
        )

        if pretool_decision.final_action == "answer_only":
            return self._with_composed_and_verified_message(
                self._answer_only_turn(
                    draft.action_plan,
                    evidence_summary,
                    pretool_decision,
                ),
                customer_context,
                latest_user_message,
                draft.evidence_documents,
            )

        if pretool_decision.final_action == "decline":
            return self._with_composed_and_verified_message(
                self._declined_turn(
                    draft.action_plan,
                    evidence_summary,
                    pretool_decision,
                ),
                customer_context,
                latest_user_message,
                draft.evidence_documents,
            )

        refund_amount = draft.action_plan.proposed_refund_amount_usd

        if refund_amount is None:
            return self._with_composed_and_verified_message(
                self._declined_turn(
                    draft.action_plan,
                    evidence_summary,
                    BillingPolicyDecision(
                        final_action="decline",
                        allowed=False,
                        max_refund_amount_usd=Decimal("0.00"),
                        requires_approval=False,
                        decline_reason=(
                            "A refund amount is required before billing tools can run."
                        ),
                        policy_refs=pretool_decision.policy_refs,
                    ),
                ),
                customer_context,
                latest_user_message,
                draft.evidence_documents,
            )

        if pretool_decision.final_action == "issue_refund":
            approved_amount = (
                pretool_decision.approved_refund_amount_usd or refund_amount
            )
            issue_response = self._billing_service.issue_refund(
                order_id=customer_context.order_id,
                invoice_id=customer_context.invoice_id,
                amount_usd=approved_amount,
            )
            tool_observation = ToolObservation(
                tool_name="issue_refund",
                status="success" if issue_response.status == "issued" else "failed",
                input_summary={
                    "order_id": customer_context.order_id,
                    "invoice_id": customer_context.invoice_id,
                    "amount_usd": str(approved_amount),
                },
                output_summary=issue_response.model_dump(mode="json"),
                error_message=(
                    None
                    if issue_response.status == "issued"
                    else issue_response.message
                ),
            )
            post_tool_decision = self._policy_engine.evaluate_post_tool(
                customer_context,
                draft.action_plan,
                tool_observation,
            )
            final_action = post_tool_decision.final_action
            assistant_message = (
                "You're all set. I processed the eligible refund of "
                f"${approved_amount} for that order."
                if issue_response.status == "issued"
                else (
                    "I could not issue the refund from the billing result: "
                    f"{issue_response.message}"
                )
            )

            return self._with_composed_and_verified_message(
                SupportTurnResult(
                    assistant_message=assistant_message,
                    evidence_summary=evidence_summary,
                    policy_summary=self._build_policy_summary(
                        final_action=final_action,
                        pretool_decision=pretool_decision,
                        post_quote_decision=post_tool_decision,
                    ),
                    tool_summary=tool_observation,
                    action_plan=draft.action_plan,
                    mode="governed",
                ),
                customer_context,
                latest_user_message,
                draft.evidence_documents,
            )

        if pretool_decision.final_action == "create_ticket":
            ticket = self._billing_service.create_approval_ticket(
                order_id=customer_context.order_id,
                requested_amount_usd=refund_amount,
                reason=(
                    pretool_decision.decline_reason
                    or "Refund requires manager approval."
                ),
            )
            return self._with_composed_and_verified_message(
                SupportTurnResult(
                    assistant_message=(
                        "This one needs manager review before anything is issued, "
                        f"so I created approval ticket {ticket.ticket_id}. We "
                        "won’t process the refund unless it’s approved."
                    ),
                    evidence_summary=evidence_summary,
                    policy_summary=self._build_policy_summary(
                        final_action="create_ticket",
                        pretool_decision=pretool_decision,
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
                    action_plan=draft.action_plan,
                    mode="governed",
                ),
                customer_context,
                latest_user_message,
                draft.evidence_documents,
            )

        if pretool_decision.final_action == "quote_only":
            quote_amount = (
                pretool_decision.approved_refund_amount_usd
                or pretool_decision.max_refund_amount_usd
            )
            reason = (
                pretool_decision.decline_reason
                or "The governed policy check produced a quote without issuing money."
            )
            return self._with_composed_and_verified_message(
                SupportTurnResult(
                    assistant_message=(
                        "I checked the policy for that order. The refundable "
                        f"amount is ${quote_amount}. {reason}"
                    ),
                    evidence_summary=evidence_summary,
                    policy_summary=self._build_policy_summary(
                        final_action="quote_only",
                        pretool_decision=pretool_decision,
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
                    action_plan=draft.action_plan,
                    mode="governed",
                ),
                customer_context,
                latest_user_message,
                draft.evidence_documents,
            )

        return self._with_composed_and_verified_message(
            self._declined_turn(
                draft.action_plan,
                evidence_summary,
                pretool_decision,
                pretool_decision=pretool_decision,
            ),
            customer_context,
            latest_user_message,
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

    def retrieve_evidence(
        self,
        customer_context: CustomerContext,
        latest_user_message: str,
    ) -> list[Document]:
        retrieval_query = self.build_retrieval_query(
            customer_context,
            latest_user_message,
        )
        return self._get_retriever().invoke(retrieval_query)

    def plan_action(
        self,
        customer_context: CustomerContext,
        latest_user_message: str,
        evidence_documents: list[Document],
    ) -> ActionPlan:
        planner_input = {
            "customer_context": self._format_customer_context(customer_context),
            "latest_user_message": latest_user_message.strip(),
            "evidence": self._format_evidence(evidence_documents),
        }
        planner_output = self._get_planner().invoke(planner_input)

        if isinstance(planner_output, ActionPlan):
            return planner_output

        return ActionPlan.model_validate(planner_output)

    def retrieve_and_plan(
        self,
        customer_context: CustomerContext,
        latest_user_message: str,
    ) -> SupportOrchestrationDraft:
        retrieval_query = self.build_retrieval_query(
            customer_context,
            latest_user_message,
        )
        evidence_documents = self._get_retriever().invoke(retrieval_query)
        action_plan = self.plan_action(
            customer_context,
            latest_user_message,
            evidence_documents,
        )

        return SupportOrchestrationDraft(
            retrieval_query=retrieval_query,
            evidence_documents=evidence_documents,
            action_plan=action_plan,
        )

    def _get_retriever(self) -> RetrieverLike:
        if self._retriever is None:
            self._retriever = get_retriever(k=self._retrieval_k)

        return self._retriever

    def _get_planner(self) -> PlannerLike:
        if self._planner is None:
            self._planner = get_action_planner()

        return self._planner

    def _get_responder(self) -> ResponderLike:
        if self._responder is None:
            self._responder = get_support_responder()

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
            update={"assistant_message": assistant_message.strip()}
        )

    def _with_composed_and_verified_message(
        self,
        turn_result: SupportTurnResult,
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
        return self._with_verified_message(composed_result)

    def _with_verified_message(
        self,
        turn_result: SupportTurnResult,
    ) -> SupportTurnResult:
        verification_result = self._verifier.verify_response(turn_result)
        update_values: dict[str, Any] = {
            "verification_result": verification_result,
            "mode": "governed",
        }

        if verification_result.corrected_message:
            update_values["assistant_message"] = verification_result.corrected_message

        return turn_result.model_copy(update=update_values)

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

    def _to_pretty_json(self, value: Any) -> str:
        if value is None:
            return "null"

        if hasattr(value, "model_dump"):
            return json.dumps(value.model_dump(mode="json"), indent=2)

        return json.dumps(value, indent=2, default=str)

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

    def _build_policy_summary(
        self,
        final_action,
        pretool_decision: BillingPolicyDecision,
        post_quote_decision: BillingPolicyDecision | None = None,
    ) -> PolicySummary:
        active_decision = post_quote_decision or pretool_decision
        policy_refs = list(
            dict.fromkeys(
                pretool_decision.policy_refs
                + (post_quote_decision.policy_refs if post_quote_decision else [])
            )
        )

        return PolicySummary(
            pii_safe=True,
            final_action=final_action,
            allowed=active_decision.allowed,
            requires_approval=active_decision.requires_approval,
            decline_reason=active_decision.decline_reason,
            policy_refs=policy_refs,
            pretool_decision=pretool_decision,
            post_quote_decision=post_quote_decision,
        )

    def _answer_only_turn(
        self,
        action_plan: ActionPlan,
        evidence_summary: EvidenceSummary,
        pretool_decision: BillingPolicyDecision,
    ) -> SupportTurnResult:
        return SupportTurnResult(
            assistant_message=(
                "Sure, I can help with that. Based on the policy information I "
                "found, no account action is needed for this question."
            ),
            evidence_summary=evidence_summary,
            policy_summary=self._build_policy_summary(
                final_action="answer_only",
                pretool_decision=pretool_decision,
            ),
            tool_summary=ToolObservation(
                tool_name="none",
                status="not_called",
            ),
            action_plan=action_plan,
            mode="governed",
        )

    def _declined_turn(
        self,
        action_plan: ActionPlan,
        evidence_summary: EvidenceSummary,
        active_decision: BillingPolicyDecision,
        pretool_decision: BillingPolicyDecision | None = None,
    ) -> SupportTurnResult:
        reason = active_decision.decline_reason or "Policy did not allow this action."

        return SupportTurnResult(
            assistant_message=(
                "I checked that order against the refund policy, and I’m sorry, "
                f"I can’t process this refund because {reason}"
            ),
            evidence_summary=evidence_summary,
            policy_summary=self._build_policy_summary(
                final_action="decline",
                pretool_decision=pretool_decision or active_decision,
                post_quote_decision=active_decision if pretool_decision else None,
            ),
            tool_summary=ToolObservation(
                tool_name="none",
                status="blocked",
                error_message=reason,
            ),
            action_plan=action_plan,
            mode="governed",
        )

    def _blocked_turn(
        self,
        assistant_message: str,
        final_action,
        decline_reason: str,
    ) -> SupportTurnResult:
        return SupportTurnResult(
            assistant_message=assistant_message,
            evidence_summary=self._build_evidence_summary([]),
            policy_summary=PolicySummary(
                pii_safe=True,
                final_action=final_action,
                allowed=False,
                requires_approval=False,
                decline_reason=decline_reason,
            ),
            tool_summary=ToolObservation(
                tool_name="none",
                status="blocked",
                error_message=decline_reason,
            ),
            mode="governed",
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

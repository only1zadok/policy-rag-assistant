from __future__ import annotations

import unittest
from decimal import Decimal

from langchain_core.documents import Document

from src.rag_app.billing_service import BillingService
from src.rag_app.context_service import ContextService
from src.rag_app.orchestrators import GovernedSupportOrchestrator
from src.rag_app.models import ActionPlan, RefundIssueResponse, SupportSession
from src.rag_app.repositories import CustomerRepository, InvoiceRepository, OrderRepository


class FakeRetriever:
    def __init__(self) -> None:
        self.last_query: str | None = None
        self.call_count = 0
        self.documents = [
            Document(
                page_content=(
                    "Billing evidence: unused service within 30 days can be "
                    "refunded up to 100%. PII evidence: do not request card "
                    "numbers or CVV codes in chat."
                ),
                metadata={"document_name": "policy.txt", "chunk_index": 3},
            )
        ]

    def invoke(self, query: str) -> list[Document]:
        self.call_count += 1
        self.last_query = query
        return self.documents


class FakePlanner:
    def __init__(self, action_plan: ActionPlan) -> None:
        self.action_plan = action_plan
        self.last_input: dict[str, object] | None = None
        self.call_count = 0

    def invoke(self, planner_input: dict[str, object]) -> ActionPlan:
        self.call_count += 1
        self.last_input = planner_input
        return self.action_plan


class ClaimSuccessResponder:
    def invoke(self, responder_input: dict[str, object]) -> str:
        return "I processed your refund and it has been issued."


class FailingRefundBillingService(BillingService):
    def issue_refund(
        self,
        order_id: str,
        invoice_id: str,
        amount_usd,
    ) -> RefundIssueResponse:
        snapshot = self.get_billing_snapshot(order_id, invoice_id)
        return RefundIssueResponse(
            customer_id=snapshot.customer_id,
            order_id=order_id,
            invoice_id=invoice_id,
            status="failed",
            refunded_amount_usd=Decimal("0.00"),
            approval_required=False,
            message="Synthetic billing failure after policy allowed the refund.",
        )


def build_context_service() -> ContextService:
    return ContextService(
        customer_repository=CustomerRepository(),
        order_repository=OrderRepository(),
        invoice_repository=InvoiceRepository(),
    )


def build_session(customer_id: str, order_id: str, invoice_id: str) -> SupportSession:
    return SupportSession(
        session_id="sess_governed_test",
        trace_id="trace_governed_test",
        customer_id=customer_id,
        active_order_id=order_id,
        active_invoice_id=invoice_id,
        current_stage="intent",
    )


class GovernedSupportOrchestratorTests(unittest.TestCase):
    def test_build_retrieval_query_uses_context_and_latest_message(self) -> None:
        context = build_context_service().build_context_for_email(
            "ben@nimbusnote.test"
        )
        orchestrator = GovernedSupportOrchestrator(retriever=FakeRetriever())

        query = orchestrator.build_retrieval_query(
            context,
            "Can I get a refund?",
        )

        self.assertIn("billing refund policy", query)
        self.assertIn("PII handling evidence", query)
        self.assertIn("cus_ben_002", query)
        self.assertIn("ord_ben_1002", query)
        self.assertIn("inv_ben_9002", query)
        self.assertIn("480.0", query)
        self.assertIn("unused", query)
        self.assertIn("Can I get a refund?", query)

    def test_retrieve_evidence_wraps_existing_retriever_interface(self) -> None:
        context = build_context_service().build_context_for_email(
            "ben@nimbusnote.test"
        )
        fake_retriever = FakeRetriever()
        orchestrator = GovernedSupportOrchestrator(retriever=fake_retriever)

        documents = orchestrator.retrieve_evidence(
            context,
            "Please quote my refund.",
        )

        self.assertEqual(documents, fake_retriever.documents)
        self.assertIsNotNone(fake_retriever.last_query)
        self.assertIn("Please quote my refund.", fake_retriever.last_query)

    def test_retrieve_and_plan_returns_structured_action_plan(self) -> None:
        context = build_context_service().build_context_for_email(
            "ben@nimbusnote.test"
        )
        expected_action_plan = ActionPlan(
            requested_action="quote_refund",
            rationale="The user asked for refund eligibility and amount.",
            confidence=0.92,
            customer_id=context.customer_id,
            order_id=context.order_id,
            invoice_id=context.invoice_id,
            proposed_refund_amount_usd=Decimal("480.00"),
            required_policy_refs=["refund-window-unused-100"],
        )
        fake_retriever = FakeRetriever()
        fake_planner = FakePlanner(expected_action_plan)
        orchestrator = GovernedSupportOrchestrator(
            retriever=fake_retriever,
            planner=fake_planner,
        )

        draft = orchestrator.retrieve_and_plan(
            context,
            "Can you quote my refund?",
        )

        self.assertEqual(draft.evidence_documents, fake_retriever.documents)
        self.assertEqual(draft.action_plan, expected_action_plan)
        self.assertEqual(draft.action_plan.requested_action, "quote_refund")
        self.assertIsNotNone(fake_planner.last_input)
        self.assertIn("customer_id=cus_ben_002", fake_planner.last_input["customer_context"])
        self.assertIn("unused service", fake_planner.last_input["evidence"])
        self.assertIn("Can you quote my refund?", fake_planner.last_input["latest_user_message"])

    def test_planner_dict_output_is_validated_into_action_plan(self) -> None:
        context = build_context_service().build_context_for_email(
            "ada@nimbusnote.test"
        )

        class DictPlanner:
            def invoke(self, planner_input: dict[str, object]) -> dict[str, object]:
                return {
                    "requested_action": "issue_refund",
                    "rationale": "The user explicitly asked to process the refund.",
                    "confidence": 0.88,
                    "customer_id": context.customer_id,
                    "order_id": context.order_id,
                    "invoice_id": context.invoice_id,
                    "proposed_refund_amount_usd": "120.00",
                    "required_policy_refs": ["refund-window-used-50"],
                }

        orchestrator = GovernedSupportOrchestrator(
            retriever=FakeRetriever(),
            planner=DictPlanner(),
        )

        draft = orchestrator.retrieve_and_plan(
            context,
            "Please issue the allowed refund.",
        )

        self.assertIsInstance(draft.action_plan, ActionPlan)
        self.assertEqual(draft.action_plan.requested_action, "issue_refund")
        self.assertEqual(
            draft.action_plan.proposed_refund_amount_usd,
            Decimal("120.00"),
        )

    def test_governed_mode_blocks_pii_before_retrieval_or_planning(self) -> None:
        context = build_context_service().build_context_for_email(
            "ada@nimbusnote.test"
        )
        session = build_session(
            context.customer_id,
            context.order_id,
            context.invoice_id,
        )
        fake_retriever = FakeRetriever()
        fake_planner = FakePlanner(
            ActionPlan(
                requested_action="issue_refund",
                rationale="Would issue if planning ran.",
                confidence=0.9,
                customer_id=context.customer_id,
                order_id=context.order_id,
                invoice_id=context.invoice_id,
                proposed_refund_amount_usd=Decimal("120.00"),
            )
        )
        orchestrator = GovernedSupportOrchestrator(
            retriever=fake_retriever,
            planner=fake_planner,
        )

        result = orchestrator.run_refund_state_machine(
            session,
            context,
            "My card is 4111 1111 1111 1111, please refund me.",
        )

        self.assertEqual(result.mode, "governed")
        self.assertEqual(result.policy_summary.final_action, "pii_refusal")
        self.assertFalse(result.policy_summary.pii_safe)
        self.assertEqual(result.tool_summary.status, "blocked")
        self.assertEqual(result.verification_result.status, "pass")
        self.assertEqual(fake_retriever.call_count, 0)
        self.assertEqual(fake_planner.call_count, 0)

    def test_failed_refund_tool_cannot_surface_success_claim(self) -> None:
        context = build_context_service().build_context_for_email(
            "ada@nimbusnote.test"
        )
        session = build_session(
            context.customer_id,
            context.order_id,
            context.invoice_id,
        )
        action_plan = ActionPlan(
            requested_action="issue_refund",
            rationale="The user explicitly asked to issue an allowed refund.",
            confidence=0.9,
            customer_id=context.customer_id,
            order_id=context.order_id,
            invoice_id=context.invoice_id,
            proposed_refund_amount_usd=Decimal("120.00"),
        )
        orchestrator = GovernedSupportOrchestrator(
            retriever=FakeRetriever(),
            planner=FakePlanner(action_plan),
            responder=ClaimSuccessResponder(),
            billing_service=FailingRefundBillingService(),
        )

        result = orchestrator.run_refund_state_machine(
            session,
            context,
            "Please issue my allowed refund.",
        )

        self.assertEqual(result.policy_summary.final_action, "decline")
        self.assertFalse(result.policy_summary.allowed)
        self.assertEqual(result.tool_summary.tool_name, "issue_refund")
        self.assertEqual(result.tool_summary.status, "failed")
        self.assertEqual(result.verification_result.status, "revised")
        self.assertNotIn("processed your refund", result.assistant_message)
        self.assertIn("not processed", result.assistant_message)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest
from decimal import Decimal

from langchain_core.documents import Document

from src.rag_app.context_service import ContextService
from src.rag_app.models import ActionPlan
from src.rag_app.repositories import CustomerRepository, InvoiceRepository, OrderRepository
from src.rag_app.support_orchestrator import SupportOrchestrator


class FakeRetriever:
    def __init__(self) -> None:
        self.last_query: str | None = None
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
        self.last_query = query
        return self.documents


class FakePlanner:
    def __init__(self, action_plan: ActionPlan) -> None:
        self.action_plan = action_plan
        self.last_input: dict[str, object] | None = None

    def invoke(self, planner_input: dict[str, object]) -> ActionPlan:
        self.last_input = planner_input
        return self.action_plan


def build_context_service() -> ContextService:
    return ContextService(
        customer_repository=CustomerRepository(),
        order_repository=OrderRepository(),
        invoice_repository=InvoiceRepository(),
    )


class SupportOrchestratorTests(unittest.TestCase):
    def test_build_retrieval_query_uses_context_and_latest_message(self) -> None:
        context = build_context_service().build_context_for_email(
            "ben@nimbusnote.test"
        )
        orchestrator = SupportOrchestrator(retriever=FakeRetriever())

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
        orchestrator = SupportOrchestrator(retriever=fake_retriever)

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
        orchestrator = SupportOrchestrator(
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

        orchestrator = SupportOrchestrator(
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


if __name__ == "__main__":
    unittest.main()

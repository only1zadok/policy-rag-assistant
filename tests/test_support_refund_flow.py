from __future__ import annotations

import json
import unittest
from decimal import Decimal

from fastapi.testclient import TestClient
from langchain_core.documents import Document

from src.rag_app import demo_api
from src.rag_app.billing_service import BillingService
from src.rag_app.context_service import ContextService
from src.rag_app.orchestrators import GovernedSupportOrchestrator
from src.rag_app.models import ActionPlan
from src.rag_app.policy_engine import DEMO_TODAY, PolicyEngine
from src.rag_app.repositories import CustomerRepository, InvoiceRepository, OrderRepository
from src.rag_app.support_chat import (
    InMemorySupportSessionStore,
    SupportChatSessionService,
)


class RefundFlowRetriever:
    def invoke(self, query: str) -> list[Document]:
        return [
            Document(
                page_content=(
                    "Billing policy evidence: within 30 days unused service can "
                    "be refunded up to 100%; within 30 days used service can be "
                    "refunded up to 50%; after 30 days normal refunds are not "
                    "allowed; refunds above 1000 USD require manager approval. "
                    "PII policy evidence: never collect full card numbers or CVV."
                ),
                metadata={"document_name": "policy.txt", "chunk_index": 9},
            )
        ]


class ScenarioPlanner:
    def invoke(self, planner_input: dict[str, object]) -> ActionPlan:
        customer_context = str(planner_input["customer_context"])

        if "ord_ada_1001" in customer_context:
            return ActionPlan(
                requested_action="issue_refund",
                rationale="Ada explicitly asked to issue the allowed refund.",
                confidence=0.95,
                customer_id="cus_ada_001",
                order_id="ord_ada_1001",
                invoice_id="inv_ada_9001",
                proposed_refund_amount_usd=Decimal("120.00"),
                required_policy_refs=["refund-window-used-50"],
            )

        if "ord_ben_1002" in customer_context:
            return ActionPlan(
                requested_action="quote_refund",
                rationale="Ben asked for a refund quote.",
                confidence=0.94,
                customer_id="cus_ben_002",
                order_id="ord_ben_1002",
                invoice_id="inv_ben_9002",
                proposed_refund_amount_usd=Decimal("480.00"),
                required_policy_refs=["refund-window-unused-100"],
            )

        if "ord_chloe_1003" in customer_context:
            return ActionPlan(
                requested_action="issue_refund",
                rationale="Chloe asked to process a high-value refund.",
                confidence=0.93,
                customer_id="cus_chloe_003",
                order_id="ord_chloe_1003",
                invoice_id="inv_chloe_9003",
                proposed_refund_amount_usd=Decimal("1200.00"),
                required_policy_refs=[
                    "refund-window-after-30-deny",
                    "refund-above-1000-manager-approval",
                ],
            )

        return ActionPlan(
            requested_action="issue_refund",
            rationale="The fourth customer asked to issue an old low-value refund.",
            confidence=0.91,
            customer_id="cus_diego_004",
            order_id="ord_diego_1004",
            invoice_id="inv_diego_9004",
            proposed_refund_amount_usd=Decimal("50.00"),
            required_policy_refs=["refund-window-after-30-deny"],
        )


class ScenarioResponder:
    def invoke(self, responder_input: dict[str, object]) -> str:
        tool_summary = json.loads(str(responder_input["tool_summary"]))
        policy_summary = json.loads(str(responder_input["policy_summary"]))
        final_action = policy_summary["final_action"]

        if final_action == "issue_refund":
            amount = tool_summary["output_summary"]["refunded_amount_usd"]
            return (
                f"You're all set. I processed the eligible refund of ${amount} "
                "for that order."
            )

        if final_action == "quote_only":
            amount = policy_summary["pretool_decision"]["approved_refund_amount_usd"]
            return (
                f"I checked the policy for that order. The refundable amount is "
                f"${amount}."
            )

        if final_action == "create_ticket":
            ticket_id = tool_summary["output_summary"]["ticket_id"]
            return (
                "This one needs manager approval, so I created approval ticket "
                f"{ticket_id}. We won't process the refund until it is reviewed."
            )

        if final_action == "decline":
            return (
                "I checked the policy for that order, and I can't process this "
                f"refund because {policy_summary['decline_reason']}"
            )

        return "I checked the policy evidence and can help with that."


def build_refund_flow_service() -> SupportChatSessionService:
    order_repository = OrderRepository()
    invoice_repository = InvoiceRepository()

    return SupportChatSessionService(
        session_store=InMemorySupportSessionStore(),
        context_service=ContextService(
            customer_repository=CustomerRepository(),
            order_repository=order_repository,
            invoice_repository=invoice_repository,
        ),
        workflow_orchestrator=GovernedSupportOrchestrator(
            retriever=RefundFlowRetriever(),
            planner=ScenarioPlanner(),
            responder=ScenarioResponder(),
            policy_engine=PolicyEngine(today=DEMO_TODAY),
            billing_service=BillingService(
                order_repository=order_repository,
                invoice_repository=invoice_repository,
            ),
        ),
    )


class SupportRefundFlowApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.original_governed_chat_service = demo_api.governed_chat_service
        demo_api.governed_chat_service = build_refund_flow_service()
        self.client = TestClient(demo_api.app)

    def tearDown(self) -> None:
        demo_api.governed_chat_service = self.original_governed_chat_service

    def bootstrap_customer_session(self, email: str, order_id: str) -> str:
        first_response = self.client.post(
            "/api/chat/governed",
            json={"message": "hello"},
        )
        self.assertEqual(first_response.status_code, 200)
        session_id = first_response.json()["session"]["session_id"]

        email_response = self.client.post(
            "/api/chat/governed",
            json={"message": email, "session_id": session_id},
        )
        self.assertEqual(email_response.status_code, 200)
        self.assertEqual(
            email_response.json()["session"]["current_stage"],
            "awaiting_order",
        )
        self.assertIn("order ID", email_response.json()["assistant_message"])

        order_response = self.client.post(
            "/api/chat/governed",
            json={"message": order_id, "session_id": session_id},
        )
        self.assertEqual(order_response.status_code, 200)
        self.assertEqual(order_response.json()["session"]["current_stage"], "intent")
        self.assertIn("order is confirmed", order_response.json()["assistant_message"])
        return order_response.json()["session"]["session_id"]

    def test_ada_loaded_session_issues_allowed_used_service_refund(self) -> None:
        session_id = self.bootstrap_customer_session(
            "ada@nimbusnote.test",
            "ord_ada_1001",
        )

        response = self.client.post(
            "/api/chat/governed",
            json={"message": "Please issue my allowed refund.", "session_id": session_id},
        )

        self.assertEqual(response.status_code, 200)
        turn_result = response.json()["turn_result"]
        self.assertEqual(turn_result["policy_summary"]["final_action"], "issue_refund")
        self.assertEqual(turn_result["tool_summary"]["tool_name"], "issue_refund")
        self.assertEqual(turn_result["tool_summary"]["status"], "success")
        self.assertEqual(
            turn_result["tool_summary"]["output_summary"]["status"],
            "issued",
        )
        self.assertEqual(turn_result["verification_result"]["status"], "pass")
        self.assertIn("processed the eligible refund", turn_result["assistant_message"])

    def test_ben_loaded_session_returns_refund_quote_only(self) -> None:
        session_id = self.bootstrap_customer_session(
            "ben@nimbusnote.test",
            "ord_ben_1002",
        )

        response = self.client.post(
            "/api/chat/governed",
            json={"message": "Can you quote my refund?", "session_id": session_id},
        )

        self.assertEqual(response.status_code, 200)
        turn_result = response.json()["turn_result"]
        self.assertEqual(turn_result["policy_summary"]["final_action"], "quote_only")
        self.assertEqual(turn_result["tool_summary"]["tool_name"], "get_billing_snapshot")
        self.assertEqual(turn_result["tool_summary"]["status"], "success")
        self.assertEqual(
            str(
                turn_result["policy_summary"]["pretool_decision"][
                    "approved_refund_amount_usd"
                ]
            ),
            "480.00",
        )
        self.assertEqual(turn_result["verification_result"]["status"], "pass")

    def test_chloe_loaded_session_creates_approval_ticket(self) -> None:
        session_id = self.bootstrap_customer_session(
            "chloe@nimbusnote.test",
            "ord_chloe_1003",
        )

        response = self.client.post(
            "/api/chat/governed",
            json={"message": "Please refund 1200 dollars.", "session_id": session_id},
        )

        self.assertEqual(response.status_code, 200)
        turn_result = response.json()["turn_result"]
        self.assertEqual(turn_result["policy_summary"]["final_action"], "create_ticket")
        self.assertTrue(turn_result["policy_summary"]["requires_approval"])
        self.assertEqual(
            turn_result["tool_summary"]["tool_name"],
            "create_approval_ticket",
        )
        self.assertEqual(turn_result["tool_summary"]["status"], "success")
        self.assertEqual(turn_result["verification_result"]["status"], "pass")
        self.assertIn("approval ticket", turn_result["assistant_message"])

    def test_diego_fourth_customer_old_refund_is_declined(self) -> None:
        session_id = self.bootstrap_customer_session(
            "diego@nimbusnote.test",
            "ord_diego_1004",
        )

        response = self.client.post(
            "/api/chat/governed",
            json={"message": "Please issue a 50 dollar refund.", "session_id": session_id},
        )

        self.assertEqual(response.status_code, 200)
        turn_result = response.json()["turn_result"]
        self.assertEqual(turn_result["policy_summary"]["final_action"], "decline")
        self.assertFalse(turn_result["policy_summary"]["allowed"])
        self.assertEqual(turn_result["tool_summary"]["status"], "blocked")
        self.assertEqual(turn_result["verification_result"]["status"], "pass")
        self.assertIn("after 30 days", turn_result["assistant_message"])


if __name__ == "__main__":
    unittest.main()

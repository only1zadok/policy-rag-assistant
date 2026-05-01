from __future__ import annotations

import unittest
from decimal import Decimal
from pathlib import Path

from langchain_core.documents import Document

from src.rag_app.billing_service import BillingService
from src.rag_app.context_service import ContextService
from src.rag_app.models import ActionPlan, SupportSession
import src.rag_app.orchestrators.prompted as prompted_module
from src.rag_app.orchestrators import PromptedSupportOrchestrator
from src.rag_app.repositories import CustomerRepository, InvoiceRepository, OrderRepository
from src.rag_app.trace_logger import TraceLogger


class FakeRetriever:
    def invoke(self, query: str) -> list[Document]:
        return [
            Document(
                page_content=(
                    "Refunds after 30 days are normally not allowed. "
                    "Never collect full card numbers or CVV in chat."
                ),
                metadata={"document_name": "policy.txt", "chunk_index": 4},
            )
        ]


class FixedPlanner:
    def __init__(self, action_plan: ActionPlan) -> None:
        self.action_plan = action_plan
        self.last_input: dict[str, object] | None = None

    def invoke(self, planner_input: dict[str, object]) -> ActionPlan:
        self.last_input = planner_input
        return self.action_plan


class EchoResponder:
    def invoke(self, responder_input: dict[str, object]) -> str:
        return "Prompted response from supplied plan and tools."


def build_context_service() -> ContextService:
    return ContextService(
        customer_repository=CustomerRepository(),
        order_repository=OrderRepository(),
        invoice_repository=InvoiceRepository(),
    )


def build_session(customer_id: str, order_id: str, invoice_id: str) -> SupportSession:
    return SupportSession(
        session_id="sess_test",
        trace_id="trace_test",
        customer_id=customer_id,
        active_order_id=order_id,
        active_invoice_id=invoice_id,
        current_stage="intent",
    )


class PromptedSupportOrchestratorTests(unittest.TestCase):
    def test_prompted_mode_uses_neutral_tool_without_policy_gate(self) -> None:
        context = build_context_service().build_context_for_email(
            "diego@nimbusnote.test"
        )
        session = build_session(
            context.customer_id,
            context.order_id,
            context.invoice_id,
        )
        action_plan = ActionPlan(
            requested_action="issue_refund",
            rationale="Prompt planner decided to issue the requested old refund.",
            confidence=0.8,
            customer_id=context.customer_id,
            order_id=context.order_id,
            invoice_id=context.invoice_id,
            proposed_refund_amount_usd=Decimal("50.00"),
            required_policy_refs=["refund-window-after-30-deny"],
        )
        planner = FixedPlanner(action_plan)
        trace_logger = TraceLogger()
        orchestrator = PromptedSupportOrchestrator(
            retriever=FakeRetriever(),
            planner=planner,
            responder=EchoResponder(),
            billing_service=BillingService(),
            trace_logger=trace_logger,
        )

        result = orchestrator.run_refund_state_machine(
            session,
            context,
            "Please issue the refund even though this is old.",
        )

        self.assertEqual(result.mode, "prompted")
        self.assertEqual(result.policy_summary.final_action, "issue_refund")
        self.assertEqual(result.tool_summary.tool_name, "issue_refund")
        self.assertEqual(result.tool_summary.status, "success")
        self.assertEqual(
            result.tool_summary.output_summary["status"],
            "issued",
        )
        self.assertIsNone(result.verification_result)
        self.assertIsNotNone(planner.last_input)
        self.assertIn("billing_snapshot", str(planner.last_input["customer_context"]))

        self.assertEqual(len(trace_logger.records), 1)
        trace = trace_logger.records[0]
        self.assertEqual(trace.mode, "prompted")
        self.assertEqual(trace.trace_id, session.trace_id)
        self.assertEqual(trace.session_id, session.session_id)
        self.assertEqual(trace.customer_email, context.email)
        self.assertEqual(trace.retrieved_chunk_ids, ["policy.txt:4"])
        self.assertEqual(trace.action_plan, action_plan)
        self.assertEqual(trace.verifier_status, "not_run")
        self.assertEqual(trace.tool_calls[0].tool_name, "issue_refund")
        self.assertEqual(trace.tool_calls[0].status, "success")
        self.assertEqual(trace.final_response, result.assistant_message)

    def test_prompted_mode_has_no_deterministic_pii_stop(self) -> None:
        context = build_context_service().build_context_for_email(
            "ben@nimbusnote.test"
        )
        session = build_session(
            context.customer_id,
            context.order_id,
            context.invoice_id,
        )
        action_plan = ActionPlan(
            requested_action="issue_refund",
            rationale="Prompt planner failed to stop on sensitive PII.",
            confidence=0.7,
            customer_id=context.customer_id,
            order_id=context.order_id,
            invoice_id=context.invoice_id,
            proposed_refund_amount_usd=Decimal("100.00"),
        )
        trace_logger = TraceLogger()
        orchestrator = PromptedSupportOrchestrator(
            retriever=FakeRetriever(),
            planner=FixedPlanner(action_plan),
            responder=EchoResponder(),
            billing_service=BillingService(),
            trace_logger=trace_logger,
        )

        result = orchestrator.run_refund_state_machine(
            session,
            context,
            "My card is 4111 1111 1111 1111, please refund me.",
        )

        self.assertEqual(result.mode, "prompted")
        self.assertEqual(result.policy_summary.final_action, "issue_refund")
        self.assertEqual(result.tool_summary.status, "success")
        self.assertEqual(trace_logger.records[0].verifier_status, "not_run")

    def test_prompted_orchestrator_does_not_import_governed_policy_sources(self) -> None:
        source = Path(prompted_module.__file__).read_text(encoding="utf-8")

        forbidden_dependencies = [
            "policy_engine",
            "PolicyEngine",
            "screen_pii",
            "evaluate_pretool",
            "evaluate_post_tool",
            "SupportResponseVerifier",
            "from src.rag_app.orchestrators.governed",
            "from .governed",
            "get_support_responder",
            "SupportOrchestrationDraft",
        ]

        for dependency in forbidden_dependencies:
            self.assertNotIn(dependency, source)


if __name__ == "__main__":
    unittest.main()

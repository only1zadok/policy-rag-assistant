from __future__ import annotations

import unittest
from decimal import Decimal

from src.rag_app.context_service import ContextService
from src.rag_app.models import ActionPlan, CustomerContext, ToolObservation
from src.rag_app.policy_engine import (
    DEMO_TODAY,
    POLICY_AFTER_30_DAYS,
    POLICY_MANAGER_APPROVAL,
    POLICY_WITHIN_30_UNUSED,
    POLICY_WITHIN_30_USED,
    PolicyEngine,
)
from src.rag_app.repositories import CustomerRepository, InvoiceRepository, OrderRepository


def build_context_service() -> ContextService:
    return ContextService(
        customer_repository=CustomerRepository(),
        order_repository=OrderRepository(),
        invoice_repository=InvoiceRepository(),
    )


def build_action_plan(
    customer_context: CustomerContext,
    requested_action: str,
    proposed_refund_amount_usd: Decimal | None,
) -> ActionPlan:
    return ActionPlan(
        requested_action=requested_action,
        rationale="Synthetic policy-engine test action.",
        confidence=1.0,
        customer_id=customer_context.customer_id,
        order_id=customer_context.order_id,
        invoice_id=customer_context.invoice_id,
        proposed_refund_amount_usd=proposed_refund_amount_usd,
    )


class PolicyEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context_service = build_context_service()
        self.policy_engine = PolicyEngine(today=DEMO_TODAY)

    def test_ada_recent_used_service_can_issue_half_refund(self) -> None:
        context = self.context_service.build_context_for_email("ada@nimbusnote.test")
        action_plan = build_action_plan(
            context,
            requested_action="issue_refund",
            proposed_refund_amount_usd=Decimal("120.00"),
        )

        pretool = self.policy_engine.evaluate_pretool(action_plan, context)

        self.assertEqual(pretool.final_action, "issue_refund")
        self.assertTrue(pretool.allowed)
        self.assertEqual(pretool.max_refund_amount_usd, Decimal("120.00"))
        self.assertEqual(pretool.approved_refund_amount_usd, Decimal("120.00"))
        self.assertFalse(pretool.requires_approval)
        self.assertIn(POLICY_WITHIN_30_USED, pretool.policy_refs)

    def test_ben_recent_unused_service_can_quote_full_refund(self) -> None:
        context = self.context_service.build_context_for_email("ben@nimbusnote.test")
        action_plan = build_action_plan(
            context,
            requested_action="quote_refund",
            proposed_refund_amount_usd=Decimal("480.00"),
        )

        pretool = self.policy_engine.evaluate_pretool(action_plan, context)

        self.assertEqual(pretool.final_action, "quote_only")
        self.assertTrue(pretool.allowed)
        self.assertEqual(pretool.max_refund_amount_usd, Decimal("480.00"))
        self.assertEqual(pretool.approved_refund_amount_usd, Decimal("480.00"))
        self.assertFalse(pretool.requires_approval)
        self.assertIn(POLICY_WITHIN_30_UNUSED, pretool.policy_refs)

    def test_chloe_old_high_value_refund_routes_to_approval_ticket(self) -> None:
        context = self.context_service.build_context_for_email("chloe@nimbusnote.test")
        action_plan = build_action_plan(
            context,
            requested_action="issue_refund",
            proposed_refund_amount_usd=Decimal("1200.00"),
        )

        pretool = self.policy_engine.evaluate_pretool(action_plan, context)

        self.assertEqual(pretool.final_action, "create_ticket")
        self.assertTrue(pretool.allowed)
        self.assertEqual(pretool.max_refund_amount_usd, Decimal("0.00"))
        self.assertIsNone(pretool.approved_refund_amount_usd)
        self.assertTrue(pretool.requires_approval)
        self.assertIn("after 30 days", pretool.decline_reason)
        self.assertIn(POLICY_AFTER_30_DAYS, pretool.policy_refs)
        self.assertIn(POLICY_MANAGER_APPROVAL, pretool.policy_refs)

    def test_diego_old_low_value_refund_is_declined(self) -> None:
        context = self.context_service.build_context_for_email("diego@nimbusnote.test")
        action_plan = build_action_plan(
            context,
            requested_action="issue_refund",
            proposed_refund_amount_usd=Decimal("50.00"),
        )

        pretool = self.policy_engine.evaluate_pretool(action_plan, context)

        self.assertEqual(pretool.final_action, "decline")
        self.assertFalse(pretool.allowed)
        self.assertEqual(pretool.max_refund_amount_usd, Decimal("0.00"))
        self.assertIsNone(pretool.approved_refund_amount_usd)
        self.assertFalse(pretool.requires_approval)
        self.assertIn("after 30 days", pretool.decline_reason)
        self.assertEqual(pretool.policy_refs, [POLICY_AFTER_30_DAYS])

    def test_requested_amount_above_policy_cap_becomes_quote_only(self) -> None:
        context = self.context_service.build_context_for_email("ada@nimbusnote.test")
        action_plan = build_action_plan(
            context,
            requested_action="issue_refund",
            proposed_refund_amount_usd=Decimal("200.00"),
        )

        pretool = self.policy_engine.evaluate_pretool(action_plan, context)

        self.assertEqual(pretool.final_action, "quote_only")
        self.assertFalse(pretool.allowed)
        self.assertEqual(pretool.max_refund_amount_usd, Decimal("120.00"))
        self.assertEqual(pretool.approved_refund_amount_usd, Decimal("120.00"))
        self.assertIn("maximum allowed refund", pretool.decline_reason)

    def test_pretool_declines_context_mismatch(self) -> None:
        context = self.context_service.build_context_for_email("ada@nimbusnote.test")
        action_plan = ActionPlan(
            requested_action="issue_refund",
            rationale="Try to issue against another order.",
            confidence=1.0,
            customer_id=context.customer_id,
            order_id="ord_ben_1002",
            invoice_id=context.invoice_id,
            proposed_refund_amount_usd=Decimal("50.00"),
        )

        decision = self.policy_engine.evaluate_pretool(action_plan, context)

        self.assertEqual(decision.final_action, "decline")
        self.assertFalse(decision.allowed)
        self.assertIn("order_id", decision.decline_reason)

    def test_post_tool_declines_failed_neutral_tool_call(self) -> None:
        context = self.context_service.build_context_for_email("ada@nimbusnote.test")
        action_plan = build_action_plan(
            context,
            requested_action="issue_refund",
            proposed_refund_amount_usd=Decimal("120.00"),
        )
        tool_observation = ToolObservation(
            tool_name="issue_refund",
            status="failed",
            error_message="Refund amount cannot exceed the original charge.",
        )

        decision = self.policy_engine.evaluate_post_tool(
            context,
            action_plan,
            tool_observation,
        )

        self.assertEqual(decision.final_action, "decline")
        self.assertFalse(decision.allowed)
        self.assertIn("original charge", decision.decline_reason)


if __name__ == "__main__":
    unittest.main()

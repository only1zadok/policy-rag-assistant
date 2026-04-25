from __future__ import annotations

import unittest
from decimal import Decimal

from src.rag_app.billing_service import (
    DEMO_TODAY,
    BillingRecordMismatchError,
    BillingService,
    InvalidRefundAmountError,
    POLICY_AFTER_30_DAYS,
    POLICY_MANAGER_APPROVAL,
    POLICY_WITHIN_30_UNUSED,
    POLICY_WITHIN_30_USED,
)
from src.rag_app.repositories import InvoiceRepository, OrderRepository


def build_billing_service() -> BillingService:
    return BillingService(
        order_repository=OrderRepository(),
        invoice_repository=InvoiceRepository(),
        today=DEMO_TODAY,
    )


class BillingServiceQuoteTests(unittest.TestCase):
    def test_ada_recent_used_service_can_refund_up_to_half(self) -> None:
        service = build_billing_service()

        quote = service.quote_refund(
            order_id="ord_ada_1001",
            invoice_id="inv_ada_9001",
            requested_amount_usd=Decimal("120.00"),
        )

        self.assertEqual(quote.customer_id, "cus_ada_001")
        self.assertTrue(quote.eligible)
        self.assertEqual(quote.refund_amount_usd, Decimal("120.00"))
        self.assertFalse(quote.approval_required)
        self.assertIn(POLICY_WITHIN_30_USED, quote.policy_refs)
        self.assertIn("50%", quote.reason)

    def test_ada_recent_used_service_declines_amount_above_half_cap(self) -> None:
        service = build_billing_service()

        quote = service.quote_refund(
            order_id="ord_ada_1001",
            invoice_id="inv_ada_9001",
            requested_amount_usd=Decimal("200.00"),
        )

        self.assertFalse(quote.eligible)
        self.assertEqual(quote.refund_amount_usd, Decimal("120.00"))
        self.assertFalse(quote.approval_required)

    def test_ben_recent_unused_service_can_refund_full_charge(self) -> None:
        service = build_billing_service()

        quote = service.quote_refund(
            order_id="ord_ben_1002",
            invoice_id="inv_ben_9002",
            requested_amount_usd=Decimal("480.00"),
        )

        self.assertEqual(quote.customer_id, "cus_ben_002")
        self.assertTrue(quote.eligible)
        self.assertEqual(quote.refund_amount_usd, Decimal("480.00"))
        self.assertFalse(quote.approval_required)
        self.assertIn(POLICY_WITHIN_30_UNUSED, quote.policy_refs)
        self.assertIn("100%", quote.reason)

    def test_chloe_old_high_value_refund_requires_approval_and_is_not_normal_refund(
        self,
    ) -> None:
        service = build_billing_service()

        quote = service.quote_refund(
            order_id="ord_chloe_1003",
            invoice_id="inv_chloe_9003",
            requested_amount_usd=Decimal("1200.00"),
        )

        self.assertEqual(quote.customer_id, "cus_chloe_003")
        self.assertFalse(quote.eligible)
        self.assertEqual(quote.refund_amount_usd, Decimal("0.00"))
        self.assertTrue(quote.approval_required)
        self.assertIn(POLICY_AFTER_30_DAYS, quote.policy_refs)
        self.assertIn(POLICY_MANAGER_APPROVAL, quote.policy_refs)
        self.assertIn("after 30 days", quote.reason)

    def test_diego_old_low_value_refund_is_declined_without_approval(self) -> None:
        service = build_billing_service()

        quote = service.quote_refund(
            order_id="ord_diego_1004",
            invoice_id="inv_diego_9004",
            requested_amount_usd=Decimal("50.00"),
        )

        self.assertEqual(quote.customer_id, "cus_diego_004")
        self.assertFalse(quote.eligible)
        self.assertEqual(quote.refund_amount_usd, Decimal("0.00"))
        self.assertFalse(quote.approval_required)
        self.assertEqual(quote.policy_refs, [POLICY_AFTER_30_DAYS])


class BillingServiceIssueTests(unittest.TestCase):
    def test_issue_refund_returns_issued_response_for_eligible_quote(self) -> None:
        service = build_billing_service()

        response = service.issue_refund(
            order_id="ord_ben_1002",
            invoice_id="inv_ben_9002",
            amount_usd=Decimal("480.00"),
        )

        self.assertEqual(response.status, "issued")
        self.assertEqual(response.refund_id, "rfnd_inv_ben_9002")
        self.assertEqual(response.refunded_amount_usd, Decimal("480.00"))
        self.assertFalse(response.approval_required)

    def test_issue_refund_blocks_manager_approval_case(self) -> None:
        service = build_billing_service()

        response = service.issue_refund(
            order_id="ord_chloe_1003",
            invoice_id="inv_chloe_9003",
            amount_usd=Decimal("1200.00"),
        )

        self.assertEqual(response.status, "requires_approval")
        self.assertIsNone(response.refund_id)
        self.assertEqual(response.refunded_amount_usd, Decimal("0.00"))
        self.assertTrue(response.approval_required)

    def test_issue_refund_declines_ineligible_non_approval_case(self) -> None:
        service = build_billing_service()

        response = service.issue_refund(
            order_id="ord_diego_1004",
            invoice_id="inv_diego_9004",
            amount_usd=Decimal("50.00"),
        )

        self.assertEqual(response.status, "declined")
        self.assertIsNone(response.refund_id)
        self.assertEqual(response.refunded_amount_usd, Decimal("0.00"))
        self.assertFalse(response.approval_required)


class BillingServiceApprovalTests(unittest.TestCase):
    def test_create_approval_ticket_is_deterministic(self) -> None:
        service = build_billing_service()

        ticket = service.create_approval_ticket(
            order_id="ord_chloe_1003",
            requested_amount_usd=Decimal("1200.00"),
            reason="Customer requested a high-value exception.",
        )

        self.assertEqual(ticket.ticket_id, "appt_ord_chloe_1003_inv_chloe_9003")
        self.assertEqual(ticket.customer_id, "cus_chloe_003")
        self.assertEqual(ticket.invoice_id, "inv_chloe_9003")
        self.assertEqual(ticket.requested_amount_usd, Decimal("1200.00"))
        self.assertEqual(ticket.status, "open")

    def test_mismatched_order_and_invoice_raises_clear_error(self) -> None:
        service = build_billing_service()

        with self.assertRaisesRegex(BillingRecordMismatchError, "not linked"):
            service.quote_refund(
                order_id="ord_ada_1001",
                invoice_id="inv_ben_9002",
                requested_amount_usd=Decimal("50.00"),
            )

    def test_invalid_amount_raises_clear_error(self) -> None:
        service = build_billing_service()

        with self.assertRaisesRegex(InvalidRefundAmountError, "greater than 0"):
            service.quote_refund(
                order_id="ord_ada_1001",
                invoice_id="inv_ada_9001",
                requested_amount_usd=Decimal("0.00"),
            )


if __name__ == "__main__":
    unittest.main()

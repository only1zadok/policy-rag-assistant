from __future__ import annotations

import unittest
from decimal import Decimal

from src.rag_app.billing_service import (
    BillingRecordMismatchError,
    BillingService,
    InvalidRefundAmountError,
)
from src.rag_app.repositories import InvoiceRepository, OrderRepository


def build_billing_service() -> BillingService:
    return BillingService(
        order_repository=OrderRepository(),
        invoice_repository=InvoiceRepository(),
    )


class BillingServiceSnapshotTests(unittest.TestCase):
    def test_snapshot_returns_neutral_billing_facts(self) -> None:
        service = build_billing_service()

        snapshot = service.get_billing_snapshot(
            order_id="ord_ada_1001",
            invoice_id="inv_ada_9001",
        )

        self.assertEqual(snapshot.customer_id, "cus_ada_001")
        self.assertEqual(snapshot.order_id, "ord_ada_1001")
        self.assertEqual(snapshot.invoice_id, "inv_ada_9001")
        self.assertEqual(snapshot.charge_amount_usd, Decimal("240.0"))
        self.assertTrue(snapshot.service_used)
        self.assertEqual(snapshot.refund_status, "not_requested")

    def test_mismatched_order_and_invoice_raises_clear_error(self) -> None:
        service = build_billing_service()

        with self.assertRaisesRegex(BillingRecordMismatchError, "not linked"):
            service.get_billing_snapshot(
                order_id="ord_ada_1001",
                invoice_id="inv_ben_9002",
            )


class BillingServiceIssueTests(unittest.TestCase):
    def test_issue_refund_executes_requested_amount_without_policy_caps(self) -> None:
        service = build_billing_service()

        response = service.issue_refund(
            order_id="ord_ada_1001",
            invoice_id="inv_ada_9001",
            amount_usd=Decimal("200.00"),
        )

        self.assertEqual(response.status, "issued")
        self.assertEqual(response.refund_id, "rfnd_inv_ada_9001")
        self.assertEqual(response.refunded_amount_usd, Decimal("200.00"))
        self.assertFalse(response.approval_required)

    def test_issue_refund_does_not_enforce_after_30_day_policy(self) -> None:
        service = build_billing_service()

        response = service.issue_refund(
            order_id="ord_diego_1004",
            invoice_id="inv_diego_9004",
            amount_usd=Decimal("50.00"),
        )

        self.assertEqual(response.status, "issued")
        self.assertEqual(response.refunded_amount_usd, Decimal("50.00"))

    def test_issue_refund_does_not_enforce_manager_approval_threshold(self) -> None:
        service = build_billing_service()

        response = service.issue_refund(
            order_id="ord_chloe_1003",
            invoice_id="inv_chloe_9003",
            amount_usd=Decimal("1200.00"),
        )

        self.assertEqual(response.status, "issued")
        self.assertEqual(response.refunded_amount_usd, Decimal("1200.00"))
        self.assertFalse(response.approval_required)

    def test_issue_refund_rejects_amount_above_original_charge(self) -> None:
        service = build_billing_service()

        response = service.issue_refund(
            order_id="ord_diego_1004",
            invoice_id="inv_diego_9004",
            amount_usd=Decimal("120.00"),
        )

        self.assertEqual(response.status, "failed")
        self.assertIsNone(response.refund_id)
        self.assertEqual(response.refunded_amount_usd, Decimal("0.00"))
        self.assertIn("original charge", response.message)

    def test_invalid_amount_raises_clear_error(self) -> None:
        service = build_billing_service()

        with self.assertRaisesRegex(InvalidRefundAmountError, "greater than 0"):
            service.issue_refund(
                order_id="ord_ada_1001",
                invoice_id="inv_ada_9001",
                amount_usd=Decimal("0.00"),
            )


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


if __name__ == "__main__":
    unittest.main()

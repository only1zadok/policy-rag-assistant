from __future__ import annotations

import unittest
from decimal import Decimal

from fastapi.testclient import TestClient

from src.rag_app.demo_api import app


client = TestClient(app)


def parse_money(value: object) -> Decimal:
    return Decimal(str(value))


class BillingApiTests(unittest.TestCase):
    def test_quote_refund_endpoint_returns_typed_quote(self) -> None:
        response = client.post(
            "/api/billing/refund/quote",
            json={
                "order_id": "ord_ada_1001",
                "invoice_id": "inv_ada_9001",
                "requested_amount_usd": "120.00",
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["customer_id"], "cus_ada_001")
        self.assertEqual(payload["order_id"], "ord_ada_1001")
        self.assertTrue(payload["eligible"])
        self.assertEqual(parse_money(payload["refund_amount_usd"]), Decimal("120.00"))
        self.assertFalse(payload["approval_required"])

    def test_issue_refund_endpoint_requires_explicit_amount_and_issues_refund(
        self,
    ) -> None:
        response = client.post(
            "/api/billing/refund/issue",
            json={
                "order_id": "ord_ben_1002",
                "invoice_id": "inv_ben_9002",
                "amount_usd": "480.00",
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "issued")
        self.assertEqual(payload["refund_id"], "rfnd_inv_ben_9002")
        self.assertEqual(parse_money(payload["refunded_amount_usd"]), Decimal("480.00"))

    def test_issue_refund_endpoint_does_not_infer_missing_amount(self) -> None:
        response = client.post(
            "/api/billing/refund/issue",
            json={
                "order_id": "ord_ben_1002",
                "invoice_id": "inv_ben_9002",
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_issue_refund_endpoint_returns_requires_approval_for_high_value_case(
        self,
    ) -> None:
        response = client.post(
            "/api/billing/refund/issue",
            json={
                "order_id": "ord_chloe_1003",
                "invoice_id": "inv_chloe_9003",
                "amount_usd": "1200.00",
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "requires_approval")
        self.assertIsNone(payload["refund_id"])
        self.assertEqual(parse_money(payload["refunded_amount_usd"]), Decimal("0.00"))
        self.assertTrue(payload["approval_required"])

    def test_create_approval_ticket_endpoint_returns_ticket(self) -> None:
        response = client.post(
            "/api/billing/approval-ticket",
            json={
                "order_id": "ord_chloe_1003",
                "requested_amount_usd": "1200.00",
                "reason": "Customer requested a high-value exception.",
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["ticket_id"], "appt_ord_chloe_1003_inv_chloe_9003")
        self.assertEqual(payload["customer_id"], "cus_chloe_003")
        self.assertEqual(payload["status"], "open")

    def test_unknown_order_returns_not_found(self) -> None:
        response = client.post(
            "/api/billing/refund/quote",
            json={
                "order_id": "ord_missing",
                "invoice_id": "inv_ada_9001",
                "requested_amount_usd": "25.00",
            },
        )

        self.assertEqual(response.status_code, 404)
        self.assertIn("Unknown order_id", response.json()["detail"])

    def test_mismatched_order_and_invoice_returns_bad_request(self) -> None:
        response = client.post(
            "/api/billing/refund/quote",
            json={
                "order_id": "ord_ada_1001",
                "invoice_id": "inv_ben_9002",
                "requested_amount_usd": "25.00",
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("not linked", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()

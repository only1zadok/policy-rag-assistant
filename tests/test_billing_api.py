from __future__ import annotations

import unittest
from decimal import Decimal

from fastapi.testclient import TestClient

from src.rag_app.demo_api import app


client = TestClient(app)


def parse_money(value: object) -> Decimal:
    return Decimal(str(value))


class BillingApiTests(unittest.TestCase):
    def test_snapshot_endpoint_returns_neutral_billing_facts(self) -> None:
        response = client.post(
            "/api/billing/snapshot",
            json={
                "order_id": "ord_ada_1001",
                "invoice_id": "inv_ada_9001",
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["customer_id"], "cus_ada_001")
        self.assertEqual(payload["order_id"], "ord_ada_1001")
        self.assertEqual(parse_money(payload["charge_amount_usd"]), Decimal("240.0"))
        self.assertTrue(payload["service_used"])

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

    def test_issue_refund_endpoint_is_neutral_about_old_refund_policy(self) -> None:
        response = client.post(
            "/api/billing/refund/issue",
            json={
                "order_id": "ord_diego_1004",
                "invoice_id": "inv_diego_9004",
                "amount_usd": "50.00",
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "issued")
        self.assertEqual(parse_money(payload["refunded_amount_usd"]), Decimal("50.00"))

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
            "/api/billing/snapshot",
            json={
                "order_id": "ord_missing",
                "invoice_id": "inv_ada_9001",
            },
        )

        self.assertEqual(response.status_code, 404)
        self.assertIn("Unknown order_id", response.json()["detail"])

    def test_mismatched_order_and_invoice_returns_bad_request(self) -> None:
        response = client.post(
            "/api/billing/snapshot",
            json={
                "order_id": "ord_ada_1001",
                "invoice_id": "inv_ben_9002",
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("not linked", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()

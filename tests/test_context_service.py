from __future__ import annotations

import unittest

from src.rag_app.context_service import ContextService
from src.rag_app.repositories import (
    CustomerNotFoundError,
    CustomerRepository,
    InvoiceRepository,
    OrderRepository,
)


def build_context_service() -> ContextService:
    return ContextService(
        customer_repository=CustomerRepository(),
        order_repository=OrderRepository(),
        invoice_repository=InvoiceRepository(),
    )


class ContextServiceTests(unittest.TestCase):
    def test_build_context_for_known_email(self) -> None:
        service = build_context_service()

        context = service.build_context_for_email("chloe@nimbusnote.test")

        self.assertEqual(context.customer_id, "cus_chloe_003")
        self.assertEqual(context.full_name, "Chloe Singh")
        self.assertEqual(context.order_id, "ord_chloe_1003")
        self.assertEqual(context.invoice_id, "inv_chloe_9003")
        self.assertEqual(str(context.charge_amount_usd), "1290.0")
        self.assertTrue(context.service_used)

    def test_unknown_email_raises_repository_error(self) -> None:
        service = build_context_service()

        with self.assertRaises(CustomerNotFoundError):
            service.build_context_for_email("unknown@nimbusnote.test")


if __name__ == "__main__":
    unittest.main()

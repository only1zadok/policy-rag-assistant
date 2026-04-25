from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.rag_app.repositories import (
    CustomerNotFoundError,
    CustomerRepository,
    FixtureLoadError,
    InvoiceNotFoundError,
    InvoiceRepository,
    OrderNotFoundError,
    OrderRepository,
)
from src.rag_app.settings import FIXTURES_DIR


class CustomerRepositoryTests(unittest.TestCase):
    def test_loads_all_customer_fixtures(self) -> None:
        repository = CustomerRepository()

        self.assertEqual(len(repository.list_customers()), 4)

    def test_get_customer_by_email_normalizes_input(self) -> None:
        repository = CustomerRepository()

        customer = repository.get_customer_by_email("  ADA@NIMBUSNOTE.TEST  ")

        self.assertEqual(customer.customer_id, "cus_ada_001")
        self.assertEqual(customer.full_name, "Ada Moreno")

    def test_unknown_email_raises_clear_error(self) -> None:
        repository = CustomerRepository()

        with self.assertRaisesRegex(CustomerNotFoundError, "Unknown customer email"):
            repository.get_customer_by_email("unknown@nimbusnote.test")


class OrderRepositoryTests(unittest.TestCase):
    def test_get_order_by_id(self) -> None:
        repository = OrderRepository()

        order = repository.get_order_by_id("ord_ben_1002")

        self.assertEqual(order.customer_id, "cus_ben_002")
        self.assertEqual(order.invoice_id, "inv_ben_9002")
        self.assertFalse(order.service_used)

    def test_get_order_by_customer_id(self) -> None:
        repository = OrderRepository()

        order = repository.get_order_by_customer_id("cus_chloe_003")

        self.assertEqual(order.order_id, "ord_chloe_1003")
        self.assertEqual(order.order_status, "active")

    def test_missing_order_raises_clear_error(self) -> None:
        repository = OrderRepository()

        with self.assertRaisesRegex(OrderNotFoundError, "Unknown order_id"):
            repository.get_order_by_id("ord_missing")

        with self.assertRaisesRegex(OrderNotFoundError, "No active order"):
            repository.get_order_by_customer_id("cus_missing")


class InvoiceRepositoryTests(unittest.TestCase):
    def test_get_invoice_by_id(self) -> None:
        repository = InvoiceRepository()

        invoice = repository.get_invoice_by_id("inv_diego_9004")

        self.assertEqual(invoice.customer_id, "cus_diego_004")
        self.assertEqual(invoice.order_id, "ord_diego_1004")

    def test_get_invoice_by_order_id(self) -> None:
        repository = InvoiceRepository()

        invoice = repository.get_invoice_by_order_id("ord_ada_1001")

        self.assertEqual(invoice.invoice_id, "inv_ada_9001")
        self.assertEqual(invoice.email, "ada@nimbusnote.test")

    def test_get_invoice_by_customer_id(self) -> None:
        repository = InvoiceRepository()

        invoice = repository.get_invoice_by_customer_id("cus_ben_002")

        self.assertEqual(invoice.invoice_id, "inv_ben_9002")

    def test_missing_invoice_raises_clear_error(self) -> None:
        repository = InvoiceRepository()

        with self.assertRaisesRegex(InvoiceNotFoundError, "Unknown invoice_id"):
            repository.get_invoice_by_id("inv_missing")

        with self.assertRaisesRegex(InvoiceNotFoundError, "No invoice for order_id"):
            repository.get_invoice_by_order_id("ord_missing")

        with self.assertRaisesRegex(InvoiceNotFoundError, "No invoice for customer_id"):
            repository.get_invoice_by_customer_id("cus_missing")


class FixtureLoadingTests(unittest.TestCase):
    def test_real_fixture_directory_contains_expected_records(self) -> None:
        self.assertEqual(len(CustomerRepository(FIXTURES_DIR).list_customers()), 4)
        self.assertEqual(len(OrderRepository(FIXTURES_DIR).list_orders()), 4)
        self.assertEqual(len(InvoiceRepository(FIXTURES_DIR).list_invoices()), 4)

    def test_missing_fixture_file_raises_load_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(FixtureLoadError, "Fixture file not found"):
                CustomerRepository(Path(temp_dir))


if __name__ == "__main__":
    unittest.main()

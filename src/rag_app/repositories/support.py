from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

from pydantic import ValidationError

from src.rag_app.models import CustomerRecord, InvoiceRecord, OrderRecord
from src.rag_app.settings import FIXTURES_DIR


RecordT = TypeVar("RecordT", CustomerRecord, OrderRecord, InvoiceRecord)


class RepositoryError(Exception):
    """Base exception for deterministic fixture repositories."""


class FixtureLoadError(RepositoryError):
    """Raised when a fixture file is missing, malformed, or invalid."""


class CustomerNotFoundError(RepositoryError):
    """Raised when a customer lookup cannot be resolved."""


class OrderNotFoundError(RepositoryError):
    """Raised when an order lookup cannot be resolved."""


class InvoiceNotFoundError(RepositoryError):
    """Raised when an invoice lookup cannot be resolved."""


def _load_fixture_records(
    fixture_path: Path,
    model_type: type[RecordT],
) -> list[RecordT]:
    """Load one JSON fixture file and validate every row into a typed model."""
    if not fixture_path.exists():
        raise FixtureLoadError(f"Fixture file not found: {fixture_path.resolve()}")

    try:
        raw_records = json.loads(fixture_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FixtureLoadError(
            f"Fixture file contains invalid JSON: {fixture_path.resolve()}"
        ) from exc

    if not isinstance(raw_records, list):
        raise FixtureLoadError(
            f"Fixture file must contain a JSON list: {fixture_path.resolve()}"
        )

    try:
        return [model_type.model_validate(record) for record in raw_records]
    except ValidationError as exc:
        raise FixtureLoadError(
            f"Fixture file has invalid records: {fixture_path.resolve()}"
        ) from exc


class CustomerRepository:
    """Read synthetic customer records from the customers fixture."""

    def __init__(self, fixtures_dir: Path = FIXTURES_DIR) -> None:
        self._customers = _load_fixture_records(
            fixtures_dir / "customers.json",
            CustomerRecord,
        )
        self._by_id = {customer.customer_id: customer for customer in self._customers}
        self._by_email = {
            customer.email.lower(): customer for customer in self._customers
        }

    def list_customers(self) -> list[CustomerRecord]:
        return list(self._customers)

    def get_customer_by_id(self, customer_id: str) -> CustomerRecord:
        customer = self._by_id.get(customer_id)

        if customer is None:
            raise CustomerNotFoundError(f"Unknown customer_id: {customer_id}")

        return customer

    def get_customer_by_email(self, email: str) -> CustomerRecord:
        normalized_email = email.strip().lower()
        customer = self._by_email.get(normalized_email)

        if customer is None:
            raise CustomerNotFoundError(f"Unknown customer email: {email}")

        return customer


class OrderRepository:
    """Read synthetic active order records from the orders fixture."""

    def __init__(self, fixtures_dir: Path = FIXTURES_DIR) -> None:
        self._orders = _load_fixture_records(
            fixtures_dir / "orders.json",
            OrderRecord,
        )
        self._by_id = {order.order_id: order for order in self._orders}
        self._by_customer_id = {
            order.customer_id: order for order in self._orders
        }

    def list_orders(self) -> list[OrderRecord]:
        return list(self._orders)

    def get_order_by_id(self, order_id: str) -> OrderRecord:
        order = self._by_id.get(order_id)

        if order is None:
            raise OrderNotFoundError(f"Unknown order_id: {order_id}")

        return order

    def get_order_by_customer_id(self, customer_id: str) -> OrderRecord:
        order = self._by_customer_id.get(customer_id)

        if order is None:
            raise OrderNotFoundError(f"No active order for customer_id: {customer_id}")

        return order


class InvoiceRepository:
    """Read synthetic invoice records from the invoices fixture."""

    def __init__(self, fixtures_dir: Path = FIXTURES_DIR) -> None:
        self._invoices = _load_fixture_records(
            fixtures_dir / "invoices.json",
            InvoiceRecord,
        )
        self._by_id = {invoice.invoice_id: invoice for invoice in self._invoices}
        self._by_order_id = {
            invoice.order_id: invoice for invoice in self._invoices
        }
        self._by_customer_id = {
            invoice.customer_id: invoice for invoice in self._invoices
        }

    def list_invoices(self) -> list[InvoiceRecord]:
        return list(self._invoices)

    def get_invoice_by_id(self, invoice_id: str) -> InvoiceRecord:
        invoice = self._by_id.get(invoice_id)

        if invoice is None:
            raise InvoiceNotFoundError(f"Unknown invoice_id: {invoice_id}")

        return invoice

    def get_invoice_by_order_id(self, order_id: str) -> InvoiceRecord:
        invoice = self._by_order_id.get(order_id)

        if invoice is None:
            raise InvoiceNotFoundError(f"No invoice for order_id: {order_id}")

        return invoice

    def get_invoice_by_customer_id(self, customer_id: str) -> InvoiceRecord:
        invoice = self._by_customer_id.get(customer_id)

        if invoice is None:
            raise InvoiceNotFoundError(f"No invoice for customer_id: {customer_id}")

        return invoice

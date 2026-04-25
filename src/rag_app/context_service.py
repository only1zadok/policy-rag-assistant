from __future__ import annotations

from src.rag_app.models import CustomerContext
from src.rag_app.repositories import (
    CustomerRepository,
    InvoiceRepository,
    OrderRepository,
)


class ContextService:
    """Build customer context packs from deterministic fixture repositories."""

    def __init__(
        self,
        customer_repository: CustomerRepository,
        order_repository: OrderRepository,
        invoice_repository: InvoiceRepository,
    ) -> None:
        self._customer_repository = customer_repository
        self._order_repository = order_repository
        self._invoice_repository = invoice_repository

    def build_context_for_email(self, email: str) -> CustomerContext:
        customer = self._customer_repository.get_customer_by_email(email)
        return self.build_context_for_customer_id(customer.customer_id)

    def build_context_for_customer_id(self, customer_id: str) -> CustomerContext:
        customer = self._customer_repository.get_customer_by_id(customer_id)
        order = self._order_repository.get_order_by_customer_id(customer.customer_id)
        invoice = self._invoice_repository.get_invoice_by_order_id(order.order_id)

        return CustomerContext(
            customer_id=customer.customer_id,
            full_name=customer.full_name,
            email=customer.email,
            order_id=order.order_id,
            invoice_id=invoice.invoice_id,
            charge_amount_usd=invoice.charge_amount_usd,
            charge_date=invoice.charge_date,
            service_used=invoice.service_used,
            refund_status=invoice.refund_status,
        )

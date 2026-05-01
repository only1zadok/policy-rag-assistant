from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from src.rag_app.models import ApprovalTicket, BillingSnapshot, RefundIssueResponse
from src.rag_app.models.support import InvoiceRecord, OrderRecord
from src.rag_app.repositories import InvoiceRepository, OrderRepository


class BillingServiceError(Exception):
    pass


class BillingRecordMismatchError(BillingServiceError):
    pass


class InvalidRefundAmountError(BillingServiceError):
    pass


class BillingService:
    def __init__(
        self,
        order_repository: OrderRepository | None = None,
        invoice_repository: InvoiceRepository | None = None,
    ) -> None:
        self._orders = order_repository or OrderRepository()
        self._invoices = invoice_repository or InvoiceRepository()

    def get_billing_snapshot(
        self,
        order_id: str,
        invoice_id: str,
    ) -> BillingSnapshot:
        order, invoice = self._get_verified_billing_records(order_id, invoice_id)

        return BillingSnapshot(
            customer_id=invoice.customer_id,
            order_id=order.order_id,
            invoice_id=invoice.invoice_id,
            charge_amount_usd=invoice.charge_amount_usd,
            charge_date=invoice.charge_date,
            service_used=invoice.service_used,
            refund_status=invoice.refund_status,
            invoice_status=invoice.invoice_status,
        )

    def issue_refund(
        self,
        order_id: str,
        invoice_id: str,
        amount_usd: Decimal | int | str,
    ) -> RefundIssueResponse:
        order, invoice = self._get_verified_billing_records(order_id, invoice_id)
        amount = _to_money(amount_usd)

        # Policy caps live in PolicyEngine; this guard is only accounting sanity.
        if amount > invoice.charge_amount_usd:
            return RefundIssueResponse(
                customer_id=invoice.customer_id,
                order_id=order.order_id,
                invoice_id=invoice.invoice_id,
                status="failed",
                refunded_amount_usd=Decimal("0.00"),
                approval_required=False,
                message="Refund amount cannot exceed the original charge.",
            )

        if invoice.refund_status == "issued":
            return RefundIssueResponse(
                customer_id=invoice.customer_id,
                order_id=order.order_id,
                invoice_id=invoice.invoice_id,
                status="failed",
                refunded_amount_usd=Decimal("0.00"),
                approval_required=False,
                message="A refund has already been issued for this invoice.",
            )

        return RefundIssueResponse(
            customer_id=invoice.customer_id,
            order_id=order.order_id,
            invoice_id=invoice.invoice_id,
            refund_id=f"rfnd_{invoice.invoice_id}",
            status="issued",
            refunded_amount_usd=amount,
            approval_required=False,
            message=f"Refund issued for ${amount}.",
        )

    def create_approval_ticket(
        self,
        order_id: str,
        requested_amount_usd: Decimal | int | str,
        reason: str,
    ) -> ApprovalTicket:
        order = self._orders.get_order_by_id(order_id)
        invoice = self._invoices.get_invoice_by_order_id(order_id)
        requested_amount = _to_money(requested_amount_usd)

        return ApprovalTicket(
            ticket_id=f"appt_{order.order_id}_{invoice.invoice_id}",
            customer_id=order.customer_id,
            order_id=order.order_id,
            invoice_id=invoice.invoice_id,
            requested_amount_usd=requested_amount,
            reason=reason,
            status="open",
        )

    def _get_verified_billing_records(
        self,
        order_id: str,
        invoice_id: str,
    ) -> tuple[OrderRecord, InvoiceRecord]:
        order = self._orders.get_order_by_id(order_id)
        invoice = self._invoices.get_invoice_by_id(invoice_id)

        if order.invoice_id != invoice.invoice_id:
            raise BillingRecordMismatchError(
                f"Order {order_id} is not linked to invoice {invoice_id}."
            )

        if invoice.order_id != order.order_id:
            raise BillingRecordMismatchError(
                f"Invoice {invoice_id} is not linked to order {order_id}."
            )

        if order.customer_id != invoice.customer_id:
            raise BillingRecordMismatchError(
                f"Order {order_id} and invoice {invoice_id} belong to different customers."
            )

        return order, invoice


def _to_money(value: Decimal | int | str) -> Decimal:
    try:
        amount = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except (InvalidOperation, ValueError) as exc:
        raise InvalidRefundAmountError(f"Invalid refund amount: {value}") from exc

    if amount <= Decimal("0.00"):
        raise InvalidRefundAmountError("Refund amount must be greater than 0.")

    return amount

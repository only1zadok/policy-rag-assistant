from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from src.rag_app.models import ApprovalTicket, RefundIssueResponse, RefundQuoteResponse
from src.rag_app.models.support import InvoiceRecord, OrderRecord
from src.rag_app.repositories import InvoiceRepository, OrderRepository


DEMO_TODAY = date(2026, 4, 24)
REFUND_WINDOW_DAYS = 30
UNUSED_SERVICE_REFUND_RATE = Decimal("1.00")
USED_SERVICE_REFUND_RATE = Decimal("0.50")
MANAGER_APPROVAL_THRESHOLD_USD = Decimal("1000.00")

POLICY_WITHIN_30_UNUSED = "refund-window-unused-100"
POLICY_WITHIN_30_USED = "refund-window-used-50"
POLICY_AFTER_30_DAYS = "refund-window-after-30-deny"
POLICY_MANAGER_APPROVAL = "refund-above-1000-manager-approval"


class BillingServiceError(Exception):
    """Base exception for deterministic billing workflow errors."""


class BillingRecordMismatchError(BillingServiceError):
    """Raised when an order and invoice do not describe the same charge."""


class InvalidRefundAmountError(BillingServiceError):
    """Raised when a refund amount cannot be safely processed."""


class BillingService:
    """Quote and issue deterministic refunds from the synthetic billing fixtures."""

    def __init__(
        self,
        order_repository: OrderRepository | None = None,
        invoice_repository: InvoiceRepository | None = None,
        today: date = DEMO_TODAY,
    ) -> None:
        self._orders = order_repository or OrderRepository()
        self._invoices = invoice_repository or InvoiceRepository()
        self._today = today

    def quote_refund(
        self,
        order_id: str,
        invoice_id: str,
        requested_amount_usd: Decimal | int | str,
    ) -> RefundQuoteResponse:
        """Return the policy-limited refund amount without issuing money."""
        order, invoice = self._get_verified_billing_records(order_id, invoice_id)
        requested_amount = _to_money(requested_amount_usd)
        days_since_charge = (self._today - invoice.charge_date).days
        approval_required = requested_amount > MANAGER_APPROVAL_THRESHOLD_USD

        if days_since_charge > REFUND_WINDOW_DAYS:
            policy_refs = [POLICY_AFTER_30_DAYS]

            if approval_required:
                policy_refs.append(POLICY_MANAGER_APPROVAL)

            return RefundQuoteResponse(
                customer_id=invoice.customer_id,
                order_id=order.order_id,
                invoice_id=invoice.invoice_id,
                eligible=False,
                refund_amount_usd=Decimal("0.00"),
                approval_required=approval_required,
                reason=(
                    "Normal refunds are not allowed after 30 days from the charge "
                    "date."
                ),
                policy_refs=policy_refs,
            )

        max_refund_amount, policy_ref, reason = self._calculate_windowed_refund(
            invoice
        )
        quoted_amount = min(requested_amount, max_refund_amount)
        eligible = requested_amount <= max_refund_amount
        policy_refs = [policy_ref]

        if approval_required:
            policy_refs.append(POLICY_MANAGER_APPROVAL)

        return RefundQuoteResponse(
            customer_id=invoice.customer_id,
            order_id=order.order_id,
            invoice_id=invoice.invoice_id,
            eligible=eligible and not approval_required,
            refund_amount_usd=quoted_amount,
            approval_required=approval_required,
            reason=reason,
            policy_refs=policy_refs,
        )

    def issue_refund(
        self,
        order_id: str,
        invoice_id: str,
        amount_usd: Decimal | int | str,
    ) -> RefundIssueResponse:
        """Issue a deterministic refund only when the quote is eligible."""
        quote = self.quote_refund(order_id, invoice_id, amount_usd)

        if quote.approval_required:
            return RefundIssueResponse(
                customer_id=quote.customer_id,
                order_id=quote.order_id,
                invoice_id=quote.invoice_id,
                status="requires_approval",
                refunded_amount_usd=Decimal("0.00"),
                approval_required=True,
                message="This refund requires manager approval before it can be issued.",
            )

        if not quote.eligible:
            return RefundIssueResponse(
                customer_id=quote.customer_id,
                order_id=quote.order_id,
                invoice_id=quote.invoice_id,
                status="declined",
                refunded_amount_usd=Decimal("0.00"),
                approval_required=False,
                message=quote.reason,
            )

        return RefundIssueResponse(
            customer_id=quote.customer_id,
            order_id=quote.order_id,
            invoice_id=quote.invoice_id,
            refund_id=f"rfnd_{quote.invoice_id}",
            status="issued",
            refunded_amount_usd=quote.refund_amount_usd,
            approval_required=False,
            message=f"Refund issued for ${quote.refund_amount_usd}.",
        )

    def create_approval_ticket(
        self,
        order_id: str,
        requested_amount_usd: Decimal | int | str,
        reason: str,
    ) -> ApprovalTicket:
        """Create a deterministic approval ticket for manager review."""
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

    def _calculate_windowed_refund(
        self,
        invoice: InvoiceRecord,
    ) -> tuple[Decimal, str, str]:
        if invoice.service_used:
            return (
                _to_money(invoice.charge_amount_usd * USED_SERVICE_REFUND_RATE),
                POLICY_WITHIN_30_USED,
                "Used service within 30 days can be refunded up to 50%.",
            )

        return (
            _to_money(invoice.charge_amount_usd * UNUSED_SERVICE_REFUND_RATE),
            POLICY_WITHIN_30_UNUSED,
            "Unused service within 30 days can be refunded up to 100%.",
        )


def _to_money(value: Decimal | int | str) -> Decimal:
    try:
        amount = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except (InvalidOperation, ValueError) as exc:
        raise InvalidRefundAmountError(f"Invalid refund amount: {value}") from exc

    if amount <= Decimal("0.00"):
        raise InvalidRefundAmountError("Refund amount must be greater than 0.")

    return amount

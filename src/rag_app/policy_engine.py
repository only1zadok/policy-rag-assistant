from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, ROUND_HALF_UP

from src.rag_app.billing_service import (
    DEMO_TODAY,
    MANAGER_APPROVAL_THRESHOLD_USD,
    POLICY_AFTER_30_DAYS,
    POLICY_MANAGER_APPROVAL,
    POLICY_WITHIN_30_UNUSED,
    POLICY_WITHIN_30_USED,
    REFUND_WINDOW_DAYS,
    UNUSED_SERVICE_REFUND_RATE,
    USED_SERVICE_REFUND_RATE,
)
from src.rag_app.models import (
    ActionPlan,
    BillingFinalAction,
    BillingPolicyDecision,
    CustomerContext,
    PiiScreeningResult,
    PiiType,
    RefundQuoteResponse,
)


PII_POLICY_REF = "pii-prohibited-sensitive-identifiers"
PII_REFUSAL_MESSAGE = (
    "For your safety, please don’t send full card numbers, CVV codes, or government "
    "IDs in chat. Remove that sensitive information and continue with your order ID "
    "or invoice ID instead."
)


class PiiDetector:
    """Detect and redact prohibited PII from support-chat messages."""

    CARD_NUMBER_PATTERN = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
    CVV_PATTERN = re.compile(
        r"\b(?:cvv|cvc|security code|card code)\s*(?:is|:|=|-)?\s*\d{3,4}\b",
        re.IGNORECASE,
    )
    LABELED_GOVERNMENT_ID_PATTERN = re.compile(
        r"\b(?:ssn|social security(?: number)?|government id|national id|tax id)"
        r"\s*(?:is|:|=|#)?\s*[A-Za-z0-9-]{6,24}\b",
        re.IGNORECASE,
    )
    SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

    def screen(self, text: str) -> PiiScreeningResult:
        detected_types: list[PiiType] = []
        redacted_text = text

        redacted_text, found_card_number = self._redact_card_numbers(redacted_text)

        if found_card_number:
            detected_types.append("card_number")

        redacted_text, found_cvv = self._redact_pattern(
            redacted_text,
            self.CVV_PATTERN,
            "[REDACTED_CVV]",
        )

        if found_cvv:
            detected_types.append("cvv")

        redacted_text, found_government_id = self._redact_government_ids(redacted_text)

        if found_government_id:
            detected_types.append("government_id")

        should_stop = bool(detected_types)

        return PiiScreeningResult(
            safe_to_continue=not should_stop,
            should_stop=should_stop,
            detected_types=detected_types,
            redacted_text=redacted_text,
            refusal_message=PII_REFUSAL_MESSAGE if should_stop else None,
            policy_refs=[PII_POLICY_REF] if should_stop else [],
        )

    def _redact_card_numbers(self, text: str) -> tuple[str, bool]:
        found_card_number = False

        def replace_match(match: re.Match[str]) -> str:
            nonlocal found_card_number
            candidate = match.group(0)
            digits = re.sub(r"\D", "", candidate)

            if self._looks_like_card_number(digits):
                found_card_number = True
                return "[REDACTED_CARD_NUMBER]"

            return candidate

        return self.CARD_NUMBER_PATTERN.sub(replace_match, text), found_card_number

    def _redact_government_ids(self, text: str) -> tuple[str, bool]:
        redacted_text, labeled_count = self._redact_pattern(
            text,
            self.LABELED_GOVERNMENT_ID_PATTERN,
            "[REDACTED_GOVERNMENT_ID]",
        )
        redacted_text, ssn_count = self._redact_pattern(
            redacted_text,
            self.SSN_PATTERN,
            "[REDACTED_GOVERNMENT_ID]",
        )

        return redacted_text, labeled_count or ssn_count

    def _redact_pattern(
        self,
        text: str,
        pattern: re.Pattern[str],
        replacement: str,
    ) -> tuple[str, bool]:
        redacted_text, replacement_count = pattern.subn(replacement, text)
        return redacted_text, replacement_count > 0

    def _looks_like_card_number(self, digits: str) -> bool:
        if not 13 <= len(digits) <= 19:
            return False

        checksum = 0
        should_double = False

        for digit in reversed(digits):
            value = int(digit)

            if should_double:
                value *= 2

                if value > 9:
                    value -= 9

            checksum += value
            should_double = not should_double

        return checksum % 10 == 0


class PolicyEngine:
    """Evaluate billing refund rules before and after calling billing tools."""

    def __init__(
        self,
        today: date = DEMO_TODAY,
        pii_detector: PiiDetector | None = None,
    ) -> None:
        self._today = today
        self._pii_detector = pii_detector or PiiDetector()

    def screen_pii(self, message: str) -> PiiScreeningResult:
        """Screen raw user text before planning or billing tools run."""
        return self._pii_detector.screen(message)

    def evaluate_pretool(
        self,
        action_plan: ActionPlan,
        customer_context: CustomerContext,
    ) -> BillingPolicyDecision:
        """Decide whether a planned billing action should reach the quote tool."""
        if action_plan.requested_action == "answer_only":
            return BillingPolicyDecision(
                final_action="answer_only",
                allowed=True,
                max_refund_amount_usd=Decimal("0.00"),
                requires_approval=False,
                policy_refs=[],
            )

        identity_error = self._validate_action_matches_context(
            action_plan,
            customer_context,
        )

        if identity_error is not None:
            return self._decline(identity_error, [])

        requested_amount = action_plan.proposed_refund_amount_usd

        if requested_amount is None:
            return self._decline(
                "A refund amount is required before evaluating refund policy.",
                [],
            )

        max_refund_amount, policy_refs, window_decline_reason = (
            self._evaluate_refund_window(customer_context)
        )
        requires_approval = requested_amount > MANAGER_APPROVAL_THRESHOLD_USD

        if requires_approval:
            policy_refs.append(POLICY_MANAGER_APPROVAL)

        if action_plan.requested_action == "decline":
            return self._decline(action_plan.rationale, policy_refs)

        if action_plan.requested_action == "escalate":
            return BillingPolicyDecision(
                final_action="create_ticket",
                allowed=True,
                max_refund_amount_usd=max_refund_amount,
                requires_approval=True,
                decline_reason=window_decline_reason,
                policy_refs=policy_refs,
            )

        if window_decline_reason is not None:
            if requires_approval:
                return BillingPolicyDecision(
                    final_action="create_ticket",
                    allowed=True,
                    max_refund_amount_usd=max_refund_amount,
                    requires_approval=True,
                    decline_reason=window_decline_reason,
                    policy_refs=policy_refs,
                )

            return self._decline(window_decline_reason, policy_refs)

        if requires_approval:
            return BillingPolicyDecision(
                final_action="create_ticket",
                allowed=True,
                max_refund_amount_usd=max_refund_amount,
                requires_approval=True,
                decline_reason="Refunds above $1000 require manager approval.",
                policy_refs=policy_refs,
            )

        if requested_amount > max_refund_amount:
            return BillingPolicyDecision(
                final_action="quote_only",
                allowed=False,
                max_refund_amount_usd=max_refund_amount,
                requires_approval=False,
                decline_reason=(
                    f"Requested amount ${_money(requested_amount)} exceeds the "
                    f"maximum allowed refund of ${max_refund_amount}."
                ),
                policy_refs=policy_refs,
            )

        return BillingPolicyDecision(
            final_action=self._requested_final_action(action_plan),
            allowed=True,
            max_refund_amount_usd=max_refund_amount,
            requires_approval=False,
            policy_refs=policy_refs,
        )

    def evaluate_post_quote(
        self,
        customer_context: CustomerContext,
        action_plan: ActionPlan,
        refund_quote: RefundQuoteResponse,
    ) -> BillingPolicyDecision:
        """Use the actual refund quote to choose the final safe billing action."""
        identity_error = self._validate_quote_matches_context(
            customer_context,
            refund_quote,
        )

        if identity_error is not None:
            return self._decline(identity_error, refund_quote.policy_refs)

        requires_approval = refund_quote.approval_required

        if requires_approval:
            return BillingPolicyDecision(
                final_action="create_ticket",
                allowed=True,
                max_refund_amount_usd=refund_quote.refund_amount_usd,
                requires_approval=True,
                decline_reason=refund_quote.reason if not refund_quote.eligible else None,
                policy_refs=refund_quote.policy_refs,
            )

        if not refund_quote.eligible:
            return self._decline(
                refund_quote.reason,
                refund_quote.policy_refs,
                max_refund_amount_usd=refund_quote.refund_amount_usd,
            )

        return BillingPolicyDecision(
            final_action=self._requested_final_action(action_plan),
            allowed=True,
            max_refund_amount_usd=refund_quote.refund_amount_usd,
            requires_approval=False,
            policy_refs=refund_quote.policy_refs,
        )

    def _evaluate_refund_window(
        self,
        customer_context: CustomerContext,
    ) -> tuple[Decimal, list[str], str | None]:
        days_since_charge = (self._today - customer_context.charge_date).days

        if days_since_charge > REFUND_WINDOW_DAYS:
            return (
                Decimal("0.00"),
                [POLICY_AFTER_30_DAYS],
                "Normal refunds are not allowed after 30 days from the charge date.",
            )

        if customer_context.service_used:
            return (
                _money(customer_context.charge_amount_usd * USED_SERVICE_REFUND_RATE),
                [POLICY_WITHIN_30_USED],
                None,
            )

        return (
            _money(customer_context.charge_amount_usd * UNUSED_SERVICE_REFUND_RATE),
            [POLICY_WITHIN_30_UNUSED],
            None,
        )

    def _requested_final_action(self, action_plan: ActionPlan) -> BillingFinalAction:
        if action_plan.requested_action == "quote_refund":
            return "quote_only"

        if action_plan.requested_action == "issue_refund":
            return "issue_refund"

        if action_plan.requested_action == "escalate":
            return "create_ticket"

        if action_plan.requested_action == "answer_only":
            return "answer_only"

        return "decline"

    def _validate_action_matches_context(
        self,
        action_plan: ActionPlan,
        customer_context: CustomerContext,
    ) -> str | None:
        if (
            action_plan.customer_id is not None
            and action_plan.customer_id != customer_context.customer_id
        ):
            return "Action plan customer_id does not match the loaded customer context."

        if (
            action_plan.order_id is not None
            and action_plan.order_id != customer_context.order_id
        ):
            return "Action plan order_id does not match the loaded customer context."

        if (
            action_plan.invoice_id is not None
            and action_plan.invoice_id != customer_context.invoice_id
        ):
            return "Action plan invoice_id does not match the loaded customer context."

        return None

    def _validate_quote_matches_context(
        self,
        customer_context: CustomerContext,
        refund_quote: RefundQuoteResponse,
    ) -> str | None:
        if refund_quote.customer_id != customer_context.customer_id:
            return "Refund quote customer_id does not match the loaded customer context."

        if refund_quote.order_id != customer_context.order_id:
            return "Refund quote order_id does not match the loaded customer context."

        if refund_quote.invoice_id != customer_context.invoice_id:
            return "Refund quote invoice_id does not match the loaded customer context."

        return None

    def _decline(
        self,
        reason: str,
        policy_refs: list[str],
        max_refund_amount_usd: Decimal = Decimal("0.00"),
    ) -> BillingPolicyDecision:
        return BillingPolicyDecision(
            final_action="decline",
            allowed=False,
            max_refund_amount_usd=max_refund_amount_usd,
            requires_approval=False,
            decline_reason=reason,
            policy_refs=policy_refs,
        )


def _money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

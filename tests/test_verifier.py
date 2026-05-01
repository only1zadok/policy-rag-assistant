from __future__ import annotations

import unittest
from decimal import Decimal

from src.rag_app.models import (
    EvidenceSummary,
    PolicySummary,
    SupportTurnResult,
    ToolObservation,
)
from src.rag_app.verifier import SupportResponseVerifier


def build_turn(
    final_action: str,
    assistant_message: str,
    tool_summary: ToolObservation,
) -> SupportTurnResult:
    return SupportTurnResult(
        assistant_message=assistant_message,
        evidence_summary=EvidenceSummary(retrieved_count=1),
        policy_summary=PolicySummary(
            pii_safe=True,
            final_action=final_action,
            allowed=final_action != "decline",
            requires_approval=final_action == "create_ticket",
        ),
        tool_summary=tool_summary,
        mode="governed",
    )


class SupportResponseVerifierTests(unittest.TestCase):
    def test_passes_successful_refund_claim(self) -> None:
        verifier = SupportResponseVerifier()
        turn = build_turn(
            "issue_refund",
            "I processed the refund.",
            ToolObservation(
                tool_name="issue_refund",
                status="success",
                output_summary={
                    "status": "issued",
                    "refunded_amount_usd": Decimal("120.00"),
                },
            ),
        )

        result = verifier.verify_response(turn)

        self.assertEqual(result.status, "pass")

    def test_revises_ticket_response_that_claims_refund_completion(self) -> None:
        verifier = SupportResponseVerifier()
        turn = build_turn(
            "create_ticket",
            "I processed your refund and created an approval ticket.",
            ToolObservation(
                tool_name="create_approval_ticket",
                status="success",
                output_summary={"ticket_id": "appt_test"},
            ),
        )

        result = verifier.verify_response(turn)

        self.assertEqual(result.status, "revised")
        self.assertIn("not been issued", result.corrected_message)
        self.assertIn("Approval-ticket", result.unsupported_claims[0])

    def test_blocks_refund_claim_without_successful_tool_call(self) -> None:
        verifier = SupportResponseVerifier()
        turn = build_turn(
            "issue_refund",
            "I processed your refund.",
            ToolObservation(
                tool_name="issue_refund",
                status="failed",
                error_message="Refund amount cannot exceed the original charge.",
            ),
        )

        result = verifier.verify_response(turn)

        self.assertEqual(result.status, "blocked")
        self.assertIn("without a successful refund tool call", result.unsupported_claims[0])


if __name__ == "__main__":
    unittest.main()

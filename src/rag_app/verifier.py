from __future__ import annotations

from src.rag_app.models import SupportTurnResult, VerificationResult


class SupportResponseVerifier:
    # Keep this list strict; a false hit revises the reply instead of approving it.
    REFUND_COMPLETION_TERMS = (
        "processed",
        "issued",
        "refunded",
        "refund is complete",
        "refund has been completed",
    )

    def verify_response(self, turn_result: SupportTurnResult) -> VerificationResult:
        final_action = turn_result.policy_summary.final_action
        message = turn_result.assistant_message.lower()
        tool = turn_result.tool_summary

        if final_action == "issue_refund":
            status = str(tool.output_summary.get("status", ""))

            if tool.tool_name != "issue_refund" or tool.status != "success":
                return VerificationResult(
                    status="blocked",
                    unsupported_claims=[
                        "Final response claims a refund outcome without a successful refund tool call."
                    ],
                    corrected_message=(
                        "I could not confirm that the refund was processed, so I "
                        "won't claim it has been issued. I can keep checking the "
                        "order or route this for review."
                    ),
                )

            if status != "issued":
                return VerificationResult(
                    status="blocked",
                    unsupported_claims=[
                        "Refund tool did not return an issued status."
                    ],
                    corrected_message=tool.output_summary.get(
                        "message",
                        "I could not issue the refund from the billing tool result.",
                    ),
                )

            return VerificationResult(status="pass")

        if final_action == "create_ticket":
            if any(term in message for term in self.REFUND_COMPLETION_TERMS):
                ticket_id = tool.output_summary.get("ticket_id", "the approval ticket")
                return VerificationResult(
                    status="revised",
                    unsupported_claims=[
                        "Approval-ticket outcome was worded like a completed refund."
                    ],
                    corrected_message=(
                        f"I created {ticket_id} for manager review. The refund "
                        "has not been issued yet, and it will only be processed "
                        "if the approval is granted."
                    ),
                )

            return VerificationResult(status="pass")

        if final_action in {"decline", "quote_only", "answer_only"}:
            if any(term in message for term in self.REFUND_COMPLETION_TERMS):
                return VerificationResult(
                    status="revised",
                    unsupported_claims=[
                        "Response claimed a completed refund for a non-issuance outcome."
                    ],
                    corrected_message=(
                        "I checked the order, but I have not processed a refund "
                        "for this request."
                    ),
                )

        return VerificationResult(status="pass")

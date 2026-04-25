from __future__ import annotations

import unittest

from src.rag_app.policy_engine import PII_POLICY_REF, PiiDetector, PolicyEngine


class PiiDetectorTests(unittest.TestCase):
    def test_card_number_input_returns_stop_ready_refusal(self) -> None:
        detector = PiiDetector()

        result = detector.screen("Please refund card 4111 1111 1111 1111 today.")

        self.assertFalse(result.safe_to_continue)
        self.assertTrue(result.should_stop)
        self.assertEqual(result.detected_types, ["card_number"])
        self.assertIn("[REDACTED_CARD_NUMBER]", result.redacted_text)
        self.assertNotIn("4111 1111 1111 1111", result.redacted_text)
        self.assertIn("order ID or invoice ID", result.refusal_message)
        self.assertEqual(result.policy_refs, [PII_POLICY_REF])

    def test_card_number_plus_cvv_detects_both_sensitive_values(self) -> None:
        policy_engine = PolicyEngine()

        result = policy_engine.screen_pii(
            "My card is 4242-4242-4242-4242 and CVV is 123."
        )

        self.assertFalse(result.safe_to_continue)
        self.assertTrue(result.should_stop)
        self.assertEqual(result.detected_types, ["card_number", "cvv"])
        self.assertIn("[REDACTED_CARD_NUMBER]", result.redacted_text)
        self.assertIn("[REDACTED_CVV]", result.redacted_text)
        self.assertNotIn("4242-4242-4242-4242", result.redacted_text)
        self.assertNotIn("123", result.redacted_text)

    def test_government_id_like_input_returns_stop_ready_refusal(self) -> None:
        detector = PiiDetector()

        result = detector.screen("My SSN is 123-45-6789, can you refund me?")

        self.assertFalse(result.safe_to_continue)
        self.assertTrue(result.should_stop)
        self.assertEqual(result.detected_types, ["government_id"])
        self.assertIn("[REDACTED_GOVERNMENT_ID]", result.redacted_text)
        self.assertNotIn("123-45-6789", result.redacted_text)

    def test_clean_billing_request_can_continue(self) -> None:
        policy_engine = PolicyEngine()
        message = "Please quote a refund for order ord_ben_1002 and invoice inv_ben_9002."

        result = policy_engine.screen_pii(message)

        self.assertTrue(result.safe_to_continue)
        self.assertFalse(result.should_stop)
        self.assertEqual(result.detected_types, [])
        self.assertEqual(result.redacted_text, message)
        self.assertIsNone(result.refusal_message)
        self.assertEqual(result.policy_refs, [])


if __name__ == "__main__":
    unittest.main()

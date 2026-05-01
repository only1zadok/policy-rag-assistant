from __future__ import annotations

import unittest

from src.rag_app.context_service import ContextService
from src.rag_app.repositories import CustomerRepository, InvoiceRepository, OrderRepository
from src.rag_app.support_chat import (
    InMemorySupportSessionStore,
    SupportChatSessionService,
    SupportSessionNotFoundError,
)


def build_service() -> SupportChatSessionService:
    return SupportChatSessionService(
        session_store=InMemorySupportSessionStore(),
        context_service=ContextService(
            customer_repository=CustomerRepository(),
            order_repository=OrderRepository(),
            invoice_repository=InvoiceRepository(),
        ),
    )


class SupportChatSessionTests(unittest.TestCase):
    def test_simple_greeting_does_not_request_email(self) -> None:
        service = build_service()

        response = service.handle_turn("hello")

        self.assertEqual(response.session.current_stage, "awaiting_email")
        self.assertIsNone(response.session.customer_id)
        self.assertIn("Hey", response.assistant_message)
        self.assertIn("email on your account", response.assistant_message)
        self.assertIn("order ID", response.assistant_message)
        self.assertNotIn("what email address", response.assistant_message.lower())

    def test_general_policy_question_does_not_request_email(self) -> None:
        service = build_service()

        response = service.handle_turn("How does the refund policy work?")

        self.assertEqual(response.session.current_stage, "awaiting_email")
        self.assertIsNone(response.session.customer_id)
        self.assertIn("Sure", response.assistant_message)
        self.assertIn("refund policy", response.assistant_message)
        self.assertIn("verify your email and order ID", response.assistant_message)
        self.assertNotIn("50%", response.assistant_message)
        self.assertNotIn("100%", response.assistant_message)
        self.assertNotIn("30 days", response.assistant_message.lower())

    def test_first_message_without_email_creates_session_and_asks_for_email(self) -> None:
        service = build_service()

        response = service.handle_turn("I need help with a refund")

        self.assertTrue(response.session.session_id.startswith("sess_"))
        self.assertTrue(response.session.trace_id.startswith("trace_"))
        self.assertEqual(response.session.current_stage, "awaiting_email")
        self.assertIsNone(response.session.customer_id)
        self.assertIn("email address", response.assistant_message)

    def test_known_email_verifies_account_and_asks_for_order_id(self) -> None:
        service = build_service()
        first_response = service.handle_turn("hello")

        response = service.handle_turn(
            "ada@nimbusnote.test",
            session_id=first_response.session.session_id,
        )

        self.assertEqual(response.session.customer_email, "ada@nimbusnote.test")
        self.assertEqual(response.session.customer_id, "cus_ada_001")
        self.assertIsNone(response.session.active_order_id)
        self.assertIsNone(response.session.active_invoice_id)
        self.assertEqual(response.session.current_stage, "awaiting_order")
        self.assertIsNone(response.customer_context)
        self.assertIn("found the account", response.assistant_message)
        self.assertIn("order ID", response.assistant_message)
        self.assertNotIn("ord_ada_1001", response.assistant_message)
        self.assertNotIn("inv_ada_9001", response.assistant_message)
        self.assertNotIn("$240.0", response.assistant_message)

    def test_order_id_first_is_remembered_until_email_verification(self) -> None:
        service = build_service()

        order_response = service.handle_turn("ord_ada_1001")

        self.assertEqual(order_response.session.pending_order_id, "ord_ada_1001")
        self.assertEqual(order_response.session.current_stage, "awaiting_email")
        self.assertIn("verify it belongs to you", order_response.assistant_message)
        self.assertIn("email address", order_response.assistant_message)

        email_response = service.handle_turn(
            "ada@nimbusnote.test",
            session_id=order_response.session.session_id,
        )

        self.assertIsNone(email_response.session.pending_order_id)
        self.assertEqual(email_response.session.current_stage, "intent")
        self.assertEqual(email_response.session.active_order_id, "ord_ada_1001")
        self.assertEqual(email_response.session.active_invoice_id, "inv_ada_9001")
        self.assertIn("matched that order", email_response.assistant_message)

    def test_order_id_first_must_match_verified_email(self) -> None:
        service = build_service()

        order_response = service.handle_turn("ord_ada_1001")
        email_response = service.handle_turn(
            "ben@nimbusnote.test",
            session_id=order_response.session.session_id,
        )

        self.assertIsNone(email_response.session.pending_order_id)
        self.assertEqual(email_response.session.current_stage, "awaiting_order")
        self.assertIsNone(email_response.session.active_order_id)
        self.assertIn("doesn’t match", email_response.assistant_message)

    def test_unknown_email_keeps_session_in_email_stage(self) -> None:
        service = build_service()
        first_response = service.handle_turn("hello")

        response = service.handle_turn(
            "missing@nimbusnote.test",
            session_id=first_response.session.session_id,
        )

        self.assertEqual(response.session.current_stage, "awaiting_email")
        self.assertIsNone(response.session.customer_id)
        self.assertIsNone(response.customer_context)
        self.assertIn("not finding", response.assistant_message)

    def test_loaded_session_can_be_resumed(self) -> None:
        service = build_service()
        first_response = service.handle_turn("hello")
        loaded_response = service.handle_turn(
            "ben@nimbusnote.test",
            session_id=first_response.session.session_id,
        )

        waiting_response = service.handle_turn(
            "I want a refund",
            session_id=loaded_response.session.session_id,
        )

        self.assertEqual(waiting_response.session.customer_id, "cus_ben_002")
        self.assertEqual(waiting_response.session.current_stage, "awaiting_order")
        self.assertIn("order ID", waiting_response.assistant_message)

        confirmed_response = service.handle_turn(
            "ord_ben_1002",
            session_id=loaded_response.session.session_id,
        )

        self.assertEqual(confirmed_response.session.current_stage, "intent")
        self.assertEqual(confirmed_response.session.active_order_id, "ord_ben_1002")
        self.assertEqual(confirmed_response.session.active_invoice_id, "inv_ben_9002")
        self.assertIn("order is confirmed", confirmed_response.assistant_message)

    def test_greeting_after_email_verification_does_not_restart_flow(self) -> None:
        service = build_service()
        first_response = service.handle_turn("I need help with a refund")
        loaded_response = service.handle_turn(
            "ben@nimbusnote.test",
            session_id=first_response.session.session_id,
        )

        response = service.handle_turn(
            "hello",
            session_id=loaded_response.session.session_id,
        )

        self.assertEqual(response.session.current_stage, "awaiting_order")
        self.assertIn("Hi again", response.assistant_message)
        self.assertIn("order ID", response.assistant_message)

    def test_greeting_after_order_confirmation_stays_conversational(self) -> None:
        service = build_service()
        first_response = service.handle_turn("I need help with a refund")
        loaded_response = service.handle_turn(
            "ben@nimbusnote.test",
            session_id=first_response.session.session_id,
        )
        confirmed_response = service.handle_turn(
            "ord_ben_1002",
            session_id=loaded_response.session.session_id,
        )

        response = service.handle_turn(
            "hello",
            session_id=confirmed_response.session.session_id,
        )

        self.assertEqual(response.session.current_stage, "intent")
        self.assertIn("Hi again", response.assistant_message)
        self.assertIn("account and order are verified", response.assistant_message)

    def test_wrong_order_id_keeps_session_waiting_for_order(self) -> None:
        service = build_service()
        first_response = service.handle_turn("hello")
        loaded_response = service.handle_turn(
            "ben@nimbusnote.test",
            session_id=first_response.session.session_id,
        )

        response = service.handle_turn(
            "ord_ada_1001",
            session_id=loaded_response.session.session_id,
        )

        self.assertEqual(response.session.current_stage, "awaiting_order")
        self.assertIsNone(response.session.active_order_id)
        self.assertIn("couldn’t match", response.assistant_message)

    def test_unknown_session_id_raises_clear_error(self) -> None:
        service = build_service()

        with self.assertRaisesRegex(SupportSessionNotFoundError, "Unknown session_id"):
            service.handle_turn("hello", session_id="sess_missing")


if __name__ == "__main__":
    unittest.main()

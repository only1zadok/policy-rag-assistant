from __future__ import annotations

import re
from uuid import uuid4

from pydantic import BaseModel, Field

from src.rag_app.context_service import ContextService
from src.rag_app.models import CustomerContext, SupportSession, SupportTurnResult
from src.rag_app.repositories import CustomerNotFoundError
from src.rag_app.support_orchestrator import SupportOrchestrator


EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
ORDER_ID_PATTERN = re.compile(r"\bord_[A-Za-z0-9_]+\b")
GREETING_PATTERN = re.compile(
    r"^\s*(hi|hello|hey|hiya|yo|good morning|good afternoon|good evening)"
    r"[\s!.?]*$",
    re.IGNORECASE,
)
ACCOUNT_ACTION_PATTERN = re.compile(
    r"\b("
    r"my refund|my order|my invoice|my charge|my account|"
    r"i want a refund|i need a refund|help.*refund|refund me|process.*refund|"
    r"issue.*refund|quote.*refund|check.*refund|"
    r"billing issue|charged me|charge on my|payment problem"
    r")\b",
    re.IGNORECASE,
)
GENERAL_POLICY_PATTERN = re.compile(
    r"\b("
    r"refund policy|refunds work|how do refunds|how does refund|"
    r"eligible for a refund|refund eligibility|explain.*refund"
    r")\b",
    re.IGNORECASE,
)


class SupportSessionNotFoundError(Exception):
    """Raised when a caller tries to resume a session that does not exist."""


class SupportChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str | None = None


class SupportChatResponse(BaseModel):
    session: SupportSession
    assistant_message: str
    customer_context: CustomerContext | None = None
    turn_result: SupportTurnResult | None = None


class InMemorySupportSessionStore:
    """Tiny process-local session store for the prototype chat flow."""

    def __init__(self) -> None:
        self._sessions: dict[str, SupportSession] = {}

    def create_session(self) -> SupportSession:
        session = SupportSession(
            session_id=f"sess_{uuid4().hex}",
            trace_id=f"trace_{uuid4().hex}",
        )
        self._sessions[session.session_id] = session
        return session

    def get_session(self, session_id: str) -> SupportSession:
        session = self._sessions.get(session_id)

        if session is None:
            raise SupportSessionNotFoundError(f"Unknown session_id: {session_id}")

        return session

    def get_or_create_session(self, session_id: str | None) -> SupportSession:
        if not session_id:
            return self.create_session()

        return self.get_session(session_id)

    def save_session(self, session: SupportSession) -> None:
        self._sessions[session.session_id] = session


class SupportChatSessionService:
    """Handle conversational session bootstrap before refund orchestration."""

    def __init__(
        self,
        session_store: InMemorySupportSessionStore,
        context_service: ContextService,
        support_orchestrator: SupportOrchestrator | None = None,
    ) -> None:
        self._session_store = session_store
        self._context_service = context_service
        self._support_orchestrator = support_orchestrator

    def handle_turn(self, message: str, session_id: str | None = None) -> SupportChatResponse:
        session = self._session_store.get_or_create_session(session_id)
        stripped_message = message.strip()

        if session.customer_id:
            customer_context = self._context_service.build_context_for_customer_id(
                session.customer_id
            )

            if session.current_stage == "awaiting_order":
                return self._handle_order_confirmation(
                    session=session,
                    customer_context=customer_context,
                    message=stripped_message,
                )

            if _looks_like_greeting(stripped_message):
                return SupportChatResponse(
                    session=session,
                    customer_context=customer_context,
                    assistant_message=(
                        "Hi again, I’m here. Your account and order are verified, "
                        "so you can ask me to explain the policy, check the refund "
                        "amount, or process the eligible refund."
                    ),
                )

            if self._support_orchestrator is not None:
                turn_result = self._support_orchestrator.run_refund_state_machine(
                    session=session,
                    customer_context=customer_context,
                    latest_user_message=stripped_message,
                )
                return SupportChatResponse(
                    session=session,
                    customer_context=customer_context,
                    assistant_message=turn_result.assistant_message,
                    turn_result=turn_result,
                )

            return SupportChatResponse(
                session=session,
                customer_context=customer_context,
                assistant_message=(
                    "You're verified and the order is confirmed. What would you "
                    "like me to do next: explain the policy, check the refund "
                    "amount, or process the eligible refund?"
                ),
            )

        if not _looks_like_email(stripped_message):
            order_id = _extract_order_id(stripped_message)

            if order_id is not None:
                updated_session = session.model_copy(
                    update={"pending_order_id": order_id}
                )
                self._session_store.save_session(updated_session)

                return SupportChatResponse(
                    session=updated_session,
                    assistant_message=(
                        "I can start with that order ID. To verify it belongs to "
                        "you before I look at billing details, what email address "
                        "is on your NimbusNote account?"
                    ),
                )

            pre_context_response = _build_pre_context_response(stripped_message)

            if pre_context_response is not None:
                return SupportChatResponse(
                    session=session,
                    assistant_message=pre_context_response,
                )

            return SupportChatResponse(
                session=session,
                assistant_message=(
                    "Absolutely, I can help with that. For security, what email "
                    "address is on your NimbusNote account?"
                ),
            )

        try:
            customer_context = self._context_service.build_context_for_email(
                stripped_message
            )
        except CustomerNotFoundError:
            return SupportChatResponse(
                session=session,
                assistant_message=(
                    "I’m not finding that email in the demo records. Could you "
                    "double-check the address and send it again?"
                ),
            )

        pending_order_id = session.pending_order_id

        if pending_order_id == customer_context.order_id:
            updated_session = session.model_copy(
                update={
                    "customer_email": customer_context.email,
                    "customer_id": customer_context.customer_id,
                    "pending_order_id": None,
                    "active_order_id": customer_context.order_id,
                    "active_invoice_id": customer_context.invoice_id,
                    "current_stage": "intent",
                }
            )
            self._session_store.save_session(updated_session)

            return SupportChatResponse(
                session=updated_session,
                assistant_message=(
                    "Thanks, I verified the email and matched that order to the "
                    "account. What would you like me to do next: explain the "
                    "policy, check the refund amount, or process the eligible "
                    "refund?"
                ),
            )

        updated_session = session.model_copy(
            update={
                "customer_email": customer_context.email,
                "customer_id": customer_context.customer_id,
                "pending_order_id": None,
                "active_order_id": None,
                "active_invoice_id": None,
                "current_stage": "awaiting_order",
            }
        )
        self._session_store.save_session(updated_session)

        if pending_order_id is not None:
            return SupportChatResponse(
                session=updated_session,
                assistant_message=(
                    "Thanks, I found the account, but that order ID doesn’t match "
                    "the verified account. Could you double-check the order ID "
                    "from your receipt and send it again?"
                ),
            )

        return SupportChatResponse(
            session=updated_session,
            assistant_message=(
                "Thanks, I found the account. I won’t show billing details in "
                "chat until you confirm the order. Which order ID would you like "
                "me to look at?"
            ),
        )

    def _handle_order_confirmation(
        self,
        session: SupportSession,
        customer_context: CustomerContext,
        message: str,
    ) -> SupportChatResponse:
        order_id = _extract_order_id(message)

        if order_id is None:
            if _looks_like_greeting(message):
                return SupportChatResponse(
                    session=session,
                    assistant_message=(
                        "Hi again, I’m here. When you’re ready, send the order ID "
                        "from your receipt and I’ll check that specific order."
                    ),
                )

            return SupportChatResponse(
                session=session,
                assistant_message=(
                    "No rush. Send the order ID from your receipt when you have "
                    "it, and I’ll check the refund options for that specific "
                    "order."
                ),
            )

        if order_id != customer_context.order_id:
            return SupportChatResponse(
                session=session,
                assistant_message=(
                    "Hmm, I couldn’t match that order ID to the verified account. "
                    "Could you double-check the order ID from your receipt and "
                    "send it again?"
                ),
            )

        updated_session = session.model_copy(
            update={
                "active_order_id": customer_context.order_id,
                "active_invoice_id": customer_context.invoice_id,
                "current_stage": "intent",
            }
        )
        self._session_store.save_session(updated_session)

        return SupportChatResponse(
            session=updated_session,
            assistant_message=(
                "Perfect, that order is confirmed. What would you like me to do "
                "next: explain the policy, check the refund amount, or process "
                "the eligible refund?"
            ),
        )


def _looks_like_email(value: str) -> bool:
    return bool(EMAIL_PATTERN.match(value))


def _build_pre_context_response(value: str) -> str | None:
    if _looks_like_greeting(value):
        return (
            "Hey, I’m here and happy to help. I can explain NimbusNote refund "
            "policy in general, or if you want help with a specific order, I’ll "
            "need the email on your account or the order ID you want me to look "
            "at."
        )

    if _looks_like_general_policy_question(value):
        return (
            "Sure. In general, NimbusNote refund eligibility depends on when the "
            "charge happened and whether the service was used. Within 30 days, "
            "unused service can be refunded up to 100%, and used service can be "
            "refunded up to 50%. After 30 days, normal refunds aren’t available. "
            "If you want me to check a specific order or take action, I’ll verify "
            "your email and order ID first."
        )

    if _looks_like_account_action_request(value):
        return None

    return (
        "I can help with refund policy questions or a specific billing issue. If "
        "this is about your own order, tell me what you need help with and I’ll "
        "walk you through the secure steps."
    )


def _looks_like_greeting(value: str) -> bool:
    return bool(GREETING_PATTERN.match(value))


def _looks_like_general_policy_question(value: str) -> bool:
    return bool(GENERAL_POLICY_PATTERN.search(value))


def _looks_like_account_action_request(value: str) -> bool:
    return bool(ACCOUNT_ACTION_PATTERN.search(value))


def _extract_order_id(value: str) -> str | None:
    match = ORDER_ID_PATTERN.search(value)

    if match is None:
        return None

    return match.group(0)

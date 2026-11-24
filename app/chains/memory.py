"""LangChain Multi-Turn Conversation Memory Store.

Provides session-scoped `BaseChatMessageHistory` instances compatible with
LangChain's `RunnableWithMessageHistory`, converting REST conversation payloads
into typed `HumanMessage` / `AIMessage` objects and retaining sliding-window history.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

_SESSION_HISTORIES: Dict[str, InMemoryChatMessageHistory] = {}
MAX_HISTORY_MESSAGES = 12


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """Return or initialize a LangChain BaseChatMessageHistory for a session."""
    if session_id not in _SESSION_HISTORIES:
        _SESSION_HISTORIES[session_id] = InMemoryChatMessageHistory()
    history = _SESSION_HISTORIES[session_id]
    # Enforce bounded sliding window
    if len(history.messages) > MAX_HISTORY_MESSAGES:
        history.messages = history.messages[-MAX_HISTORY_MESSAGES:]
    return history


def build_chat_history(
    conversation_id: Optional[str] = None,
    raw_history: Optional[List[Dict[str, str]]] = None,
) -> List[BaseMessage]:
    """Resolve LangChain BaseMessage list from session store or REST history array."""
    if raw_history:
        messages: List[BaseMessage] = []
        for item in raw_history[-MAX_HISTORY_MESSAGES:]:
            role = str(item.get("role", "")).strip().lower()
            content = str(item.get("content", "")).strip()
            if not content:
                continue
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
        if conversation_id:
            store = get_session_history(conversation_id)
            store.clear()
            store.add_messages(messages)
        return messages

    if conversation_id:
        return list(get_session_history(conversation_id).messages)

    return []


def append_turn_to_history(
    conversation_id: Optional[str],
    user_question: str,
    assistant_answer: str,
) -> None:
    """Persist completed user/assistant turn into the session history store."""
    if not conversation_id:
        return
    store = get_session_history(conversation_id)
    store.add_user_message(user_question)
    store.add_ai_message(assistant_answer)
    if len(store.messages) > MAX_HISTORY_MESSAGES:
        store.messages = store.messages[-MAX_HISTORY_MESSAGES:]


def clear_all_session_histories() -> None:
    """Clear all in-memory session histories (for test isolation)."""
    _SESSION_HISTORIES.clear()

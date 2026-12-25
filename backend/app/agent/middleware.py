"""Custom middleware for the agent system."""

from __future__ import annotations

import re
from typing import Any

from langchain.agents import AgentState
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from backend.app.core.logging import get_logger

logger = get_logger(__name__)


# PII patterns
EMAIL_PATTERN = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
CREDIT_CARD_PATTERN = re.compile(r'\b(?:\d{4}[-\s]?){3}\d{4}\b')
# Indian PAN: AAAAA9999A
PAN_PATTERN = re.compile(r'\b[A-Z]{5}\d{4}[A-Z]\b')
# Indian Aadhaar: 12 digits (various formats)
AADHAAR_PATTERN = re.compile(r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}\b')


def detect_pii_in_text(text: str) -> dict[str, list[str]]:
    """Detect PII in text and return matches by type.
    
    Returns:
        dict: Keys are PII types, values are lists of detected instances.
    """
    findings: dict[str, list[str]] = {}
    
    emails = EMAIL_PATTERN.findall(text)
    if emails:
        findings["email"] = emails
    
    credit_cards = CREDIT_CARD_PATTERN.findall(text)
    if credit_cards:
        findings["credit_card"] = credit_cards
    
    pans = PAN_PATTERN.findall(text)
    if pans:
        findings["pan"] = pans
    
    aadhaars = AADHAAR_PATTERN.findall(text)
    if aadhaars:
        findings["aadhaar"] = aadhaars
    
    return findings


def redact_pii_in_text(text: str) -> tuple[str, dict[str, int]]:
    """Redact PII from text.
    
    Returns:
        tuple: (redacted_text, counts_by_type)
    """
    redacted = text
    counts: dict[str, int] = {}
    
    # Redact emails
    emails = EMAIL_PATTERN.findall(redacted)
    if emails:
        redacted = EMAIL_PATTERN.sub("[EMAIL_REDACTED]", redacted)
        counts["email"] = len(emails)
    
    # Redact credit cards
    credit_cards = CREDIT_CARD_PATTERN.findall(redacted)
    if credit_cards:
        redacted = CREDIT_CARD_PATTERN.sub("[CREDIT_CARD_REDACTED]", redacted)
        counts["credit_card"] = len(credit_cards)
    
    # Redact PAN
    pans = PAN_PATTERN.findall(redacted)
    if pans:
        redacted = PAN_PATTERN.sub("[PAN_REDACTED]", redacted)
        counts["pan"] = len(pans)
    
    # Redact Aadhaar
    aadhaars = AADHAAR_PATTERN.findall(redacted)
    if aadhaars:
        redacted = AADHAAR_PATTERN.sub("[AADHAAR_REDACTED]", redacted)
        counts["aadhaar"] = len(aadhaars)
    
    return redacted, counts


class PIIMiddleware:
    """Middleware to detect and redact PII in user input and agent output.
    
    - Blocks user messages containing Aadhaar or PAN.
    - Redacts email and credit card in agent output.
    - Does not blindly redact all tool results.
    """
    
    def before_model(self, state: dict[str, Any]) -> dict[str, Any] | None:
        """Check user messages for blocked PII (Aadhaar, PAN)."""
        messages = state.get("messages", [])
        if not messages:
            return None
        
        last_msg = messages[-1]
        if not isinstance(last_msg, HumanMessage):
            return None
        
        content = str(last_msg.content)
        findings = detect_pii_in_text(content)
        
        # Block if Aadhaar or PAN detected
        blocked_types = []
        if "aadhaar" in findings:
            blocked_types.append("Aadhaar number")
        if "pan" in findings:
            blocked_types.append("PAN")
        
        if blocked_types:
            logger.warning(
                "pii_blocked_in_input",
                types=blocked_types,
            )
            # Replace user message with error
            error_msg = HumanMessage(
                content=f"[Blocked: Please do not share {', '.join(blocked_types)} in messages.]"
            )
            # Return updated state with error message
            return {
                "messages": messages[:-1] + [error_msg],
            }
        
        return None
    
    def after_model(self, state: dict[str, Any]) -> dict[str, Any] | None:
        """Redact PII from agent output (email, credit card, Aadhaar, PAN)."""
        messages = state.get("messages", [])
        if not messages:
            return None
        
        last_msg = messages[-1]
        if not isinstance(last_msg, AIMessage):
            return None
        
        content = str(last_msg.content)
        redacted_content, counts = redact_pii_in_text(content)
        
        if counts:
            logger.info(
                "pii_redacted_in_output",
                counts=counts,
            )
            # Return updated message with redacted content
            new_msg = AIMessage(
                content=redacted_content,
                additional_kwargs=last_msg.additional_kwargs,
                tool_calls=last_msg.tool_calls if hasattr(last_msg, "tool_calls") else [],
            )
            return {
                "messages": messages[:-1] + [new_msg],
            }
        
        return None


class FeedbackInjectionMiddleware:
    """Inject corrective RAG feedback into system prompt before model call."""
    
    def before_model(self, state: dict[str, Any]) -> dict[str, Any] | None:
        """Inject feedback from evaluator into system prompt if present."""
        feedback = state.get("feedback", "")
        if not feedback:
            return None
        
        messages = state.get("messages", [])
        
        # Check if system message exists
        system_msg_idx = None
        for idx, msg in enumerate(messages):
            if isinstance(msg, SystemMessage):
                system_msg_idx = idx
                break
        
        feedback_text = (
            f"\n\n[EVALUATOR FEEDBACK]: The previous answer was rejected. "
            f"Reason: {feedback}\n"
            f"Please revise your search query and search again if evidence was missing. "
            f"Ensure every claim is supported by the retrieved passages."
        )
        
        if system_msg_idx is not None:
            # Append to existing system message
            existing = messages[system_msg_idx]
            new_system = SystemMessage(
                content=str(existing.content) + feedback_text
            )
            new_messages = list(messages)
            new_messages[system_msg_idx] = new_system
            return {"messages": new_messages}
        else:
            # Prepend new system message
            new_system = SystemMessage(content=feedback_text)
            return {"messages": [new_system] + list(messages)}


def create_pii_middleware() -> PIIMiddleware:
    """Create PII detection and redaction middleware."""
    return PIIMiddleware()


def create_feedback_middleware() -> FeedbackInjectionMiddleware:
    """Create feedback injection middleware for corrective RAG."""
    return FeedbackInjectionMiddleware()

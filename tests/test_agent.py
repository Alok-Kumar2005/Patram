"""Basic tests for agent system."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from backend.app.agent.state import AgentState, CorrectiveRAGState
from backend.app.agent.middleware import detect_pii_in_text, redact_pii_in_text


class TestPIIMiddleware:
    """Test PII detection and redaction."""
    
    def test_detect_email(self):
        """Test email detection."""
        text = "Contact me at john.doe@example.com for details."
        findings = detect_pii_in_text(text)
        assert "email" in findings
        assert len(findings["email"]) == 1
        assert findings["email"][0] == "john.doe@example.com"
    
    def test_detect_pan(self):
        """Test Indian PAN detection."""
        text = "My PAN is ABCDE1234F for tax purposes."
        findings = detect_pii_in_text(text)
        assert "pan" in findings
        assert len(findings["pan"]) == 1
        assert findings["pan"][0] == "ABCDE1234F"
    
    def test_detect_aadhaar(self):
        """Test Aadhaar detection."""
        text = "Aadhaar: 1234 5678 9012"
        findings = detect_pii_in_text(text)
        assert "aadhaar" in findings
        assert len(findings["aadhaar"]) == 1
    
    def test_redact_pii(self):
        """Test PII redaction."""
        text = "Email: test@example.com, PAN: ABCDE1234F"
        redacted, counts = redact_pii_in_text(text)
        assert "[EMAIL_REDACTED]" in redacted
        assert "[PAN_REDACTED]" in redacted
        assert "test@example.com" not in redacted
        assert "ABCDE1234F" not in redacted
        assert counts["email"] == 1
        assert counts["pan"] == 1


class TestAgentState:
    """Test agent state schemas."""
    
    def test_agent_state_basic(self):
        """Test basic AgentState structure."""
        from langchain_core.messages import HumanMessage
        
        state: AgentState = {
            "messages": [HumanMessage(content="Hello")],
        }
        assert len(state["messages"]) == 1
        assert "retrieval_id" not in state
    
    def test_agent_state_with_retrieval_id(self):
        """Test AgentState with retrieval_id."""
        from langchain_core.messages import HumanMessage
        
        state: AgentState = {
            "messages": [HumanMessage(content="Search for X")],
            "retrieval_id": "chat_123",
        }
        assert state["retrieval_id"] == "chat_123"
    
    def test_corrective_rag_state(self):
        """Test CorrectiveRAGState structure."""
        from langchain_core.messages import HumanMessage
        
        state: CorrectiveRAGState = {
            "messages": [HumanMessage(content="Question?")],
            "retrieval_id": "chat_456",
            "attempts": 0,
        }
        assert state["attempts"] == 0
        assert "feedback" not in state
        assert "best_draft" not in state


@pytest.mark.asyncio
class TestAgentTools:
    """Test agent tools."""
    
    async def test_search_documents_signature(self):
        """Test search_documents tool has correct signature."""
        from backend.app.agent.tools import search_documents
        
        # Verify tool metadata
        assert search_documents.name == "search_documents"
        assert "query" in search_documents.args_schema.model_fields
        assert "runtime" in search_documents.args_schema.model_fields
        
    async def test_search_documents_description(self):
        """Test search_documents has proper description for LLM."""
        from backend.app.agent.tools import search_documents
        
        description = search_documents.description
        assert "search" in description.lower()
        assert "documents" in description.lower()
        assert "citations" in description.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

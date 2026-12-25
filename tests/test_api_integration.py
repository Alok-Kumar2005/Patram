"""Integration tests for the full API flow: auth, chat, upload, ask."""

from __future__ import annotations

import asyncio
from io import BytesIO
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pypdfium2 import PdfDocument

from backend.app.main import create_app


@pytest.fixture
def test_pdf_bytes() -> bytes:
    """Generate a minimal valid PDF for testing."""
    # Create a simple 1-page PDF using pypdfium2
    from pypdfium2 import PdfDocument as PdfDoc
    
    # Simple method: create a basic PDF string
    pdf_content = b"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Kids [3 0 R] /Count 1 >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> /MediaBox [0 0 612 792] /Contents 4 0 R >>
endobj
4 0 obj
<< /Length 44 >>
stream
BT
/F1 12 Tf
100 700 Td
(Test PDF) Tj
ET
endstream
endobj
xref
0 5
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000317 00000 n 
trailer
<< /Size 5 /Root 1 0 R >>
startxref
410
%%EOF
"""
    return pdf_content


def test_health_check(client):
    """Test health endpoint is public."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["ok", "healthy"]


def test_register_and_login(client):
    """Test user registration and login flow."""
    # Register
    email = f"test-{uuid4().hex[:8]}@example.com"
    password = "SecurePassword123!"
    
    reg_response = client.post(
        "/auth/register",
        json={"email": email, "password": password},
    )
    if reg_response.status_code == 503:
        pytest.skip("Database not configured")
    
    assert reg_response.status_code == 201
    reg_data = reg_response.json()
    assert "access_token" in reg_data
    assert reg_data["email"] == email
    
    # Login
    login_response = client.post(
        "/auth/login",
        json={"email": email, "password": password},
    )
    assert login_response.status_code == 200
    login_data = login_response.json()
    assert "access_token" in login_data
    assert login_data["email"] == email


def test_guest_account(client):
    """Test guest account creation."""
    response = client.post("/auth/guest")
    # Skip if database not configured (normal in test environment)
    if response.status_code == 503:
        pytest.skip("Database not configured")
    assert response.status_code == 201
    data = response.json()
    assert "access_token" in data
    assert "guest_" in data["email"]
    # Don't return - pytest doesn't like test functions returning values


def test_me_endpoint_requires_auth(client):
    """Test /auth/me requires authentication."""
    response = client.get("/auth/me")
    assert response.status_code == 401


def test_me_endpoint_with_token(client):
    """Test /auth/me with valid token."""
    response = client.post("/auth/guest")
    # Skip if database not configured
    if response.status_code == 503:
        pytest.skip("Database not configured")
    
    token = response.json()["access_token"]
    response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "id" in data
    assert data["is_guest"] is True


def test_chat_lifecycle(client):
    """Test create, list, get, update, delete chat - skipped if no DB."""
    response = client.post("/auth/guest")
    if response.status_code == 503:
        pytest.skip("Database not configured")
    token = response.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    
    # Create
    create_response = client.post(
        "/chats",
        json={"title": "Test Chat"},
        headers=headers,
    )
    assert create_response.status_code == 201
    chat_data = create_response.json()
    assert chat_data["title"] == "Test Chat"
    chat_id = chat_data["id"]
    
    # List
    list_response = client.get("/chats", headers=headers)
    assert list_response.status_code == 200
    chats = list_response.json()
    assert len(chats) >= 1
    
    # Get
    get_response = client.get(f"/chats/{chat_id}", headers=headers)
    assert get_response.status_code == 200
    assert get_response.json()["id"] == chat_id
    
    # Update
    update_response = client.patch(
        f"/chats/{chat_id}",
        json={"title": "Updated Title"},
        headers=headers,
    )
    assert update_response.status_code == 200
    assert update_response.json()["title"] == "Updated Title"
    
    # Delete
    delete_response = client.delete(f"/chats/{chat_id}", headers=headers)
    assert delete_response.status_code == 204
    
    # Verify deleted
    get_after_delete = client.get(f"/chats/{chat_id}", headers=headers)
    assert get_after_delete.status_code == 404


def test_unauthorized_access_to_other_users_chat(client):
    """Test that user A cannot access user B's chat."""
    # User A
    token_a_resp = client.post("/auth/guest")
    if token_a_resp.status_code == 503:
        pytest.skip("Database not configured")
    token_a = token_a_resp.json()["access_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}
    
    chat_response = client.post(
        "/chats",
        json={"title": "User A Chat"},
        headers=headers_a,
    )
    chat_id = chat_response.json()["id"]
    
    # User B
    token_b_resp = client.post("/auth/guest")
    token_b = token_b_resp.json()["access_token"]
    headers_b = {"Authorization": f"Bearer {token_b}"}
    
    # User B tries to access User A's chat
    response = client.get(f"/chats/{chat_id}", headers=headers_b)
    assert response.status_code == 404


@pytest.mark.skipif(
    True,
    reason="Full upload integration requires Pinecone, vector store, and reader setup",
)
def test_full_flow_create_upload_ask(client, test_pdf_bytes):
    """
    Full integration test: create user, chat, upload document, poll status, ask question.
    
    This test is skipped by default as it requires:
    - Valid DATABASE_URL with migrations
    - Valid PINECONE_API_KEY and index
    - Valid EMBED_MODEL and provider keys
    - Reader (gemini/patram) with valid API keys
    
    Enable manually for integration testing with real infrastructure.
    """
    token = test_guest_account(client)
    headers = {"Authorization": f"Bearer {token}"}
    
    # Create chat
    chat_response = client.post(
        "/chats",
        json={"title": "Integration Test Chat"},
        headers=headers,
    )
    assert chat_response.status_code == 201
    chat_id = chat_response.json()["id"]
    
    # Upload document
    upload_response = client.post(
        f"/chats/{chat_id}/documents",
        files={"file": ("test.pdf", BytesIO(test_pdf_bytes), "application/pdf")},
        headers=headers,
    )
    assert upload_response.status_code == 202
    document_id = upload_response.json()["document_id"]
    
    # Poll document status until completed
    max_polls = 30
    for _ in range(max_polls):
        status_response = client.get(f"/documents/{document_id}", headers=headers)
        assert status_response.status_code == 200
        status = status_response.json()["status"]
        if status == "completed":
            break
        elif status == "failed":
            pytest.fail(f"Document processing failed: {status_response.json()['error']}")
        asyncio.sleep(2)
    else:
        pytest.fail("Document processing timed out")
    
    # Ask question via SSE
    # Note: TestClient doesn't natively support SSE streaming, need special handling
    # For now, just verify the endpoint is reachable
    ask_response = client.post(
        f"/chats/{chat_id}/messages",
        json={"message": "What does this document say?"},
        headers=headers,
    )
    # SSE responses return 200 with text/event-stream
    assert ask_response.status_code == 200



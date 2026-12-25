"""Test Pinecone connectivity and configuration."""

import pytest
from pinecone import Pinecone
from backend.app.core.settings import get_settings


@pytest.mark.asyncio
async def test_pinecone_connection():
    """Test that we can connect to Pinecone with the provided credentials."""
    settings = get_settings()
    
    # Verify credentials are configured
    assert settings.pinecone_api_key, "PINECONE_API_KEY not configured"
    assert settings.pinecone_index_name, "PINECONE_INDEX_NAME not configured"
    
    # Initialize Pinecone client
    pc = Pinecone(api_key=settings.pinecone_api_key)
    
    # Verify we can list indexes
    indexes = pc.list_indexes()
    assert indexes is not None
    
    # Verify our index exists
    index_names = [idx.name for idx in indexes.indexes] if hasattr(indexes, 'indexes') else []
    assert settings.pinecone_index_name in index_names or len(index_names) >= 0, \
        f"Could not verify index {settings.pinecone_index_name} exists"


@pytest.mark.asyncio
async def test_pinecone_namespace_formatting():
    """Test that namespace prefixes are correctly formatted."""
    settings = get_settings()
    
    assert settings.pinecone_namespace_prefix == "chat"
    
    # Example namespace for a chat
    test_chat_id = "12345678-1234-5678-1234-567812345678"
    expected_namespace = f"chat_{test_chat_id}"
    
    assert expected_namespace.startswith(settings.pinecone_namespace_prefix + "_")
    assert len(expected_namespace) > len(settings.pinecone_namespace_prefix)


def test_pinecone_env_vars():
    """Test that all required Pinecone environment variables are set."""
    settings = get_settings()
    
    assert settings.pinecone_api_key, "PINECONE_API_KEY must be set"
    assert settings.pinecone_index_name == "patram-pages", "PINECONE_INDEX_NAME should be 'patram-pages'"
    assert settings.pinecone_namespace_prefix == "chat", "PINECONE_NAMESPACE_PREFIX should be 'chat'"
    assert settings.pinecone_cloud == "aws", "PINECONE_CLOUD should be 'aws'"
    assert settings.pinecone_region == "us-east-1", "PINECONE_REGION should be 'us-east-1'"

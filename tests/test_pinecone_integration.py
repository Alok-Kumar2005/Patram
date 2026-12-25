"""
Pinecone integration tests (no database required).

These tests verify Pinecone index operations directly:
1. Namespace creation
2. Vector upsert and query
3. Metadata handling
4. Namespace isolation
"""

import pytest
from pinecone import Pinecone
from backend.app.core.settings import get_settings
from uuid import uuid4


@pytest.fixture
def pinecone_client():
    """Get authenticated Pinecone client."""
    settings = get_settings()
    return Pinecone(api_key=settings.pinecone_api_key)


@pytest.fixture
def pinecone_index(pinecone_client):
    """Get index for testing."""
    settings = get_settings()
    return pinecone_client.Index(settings.pinecone_index_name)


def test_pinecone_index_exists(pinecone_client):
    """Verify the Pinecone index exists and is accessible."""
    settings = get_settings()
    
    # List indexes
    indexes = pinecone_client.list_indexes()
    index_names = [idx.name for idx in indexes.indexes] if hasattr(indexes, 'indexes') else []
    
    assert settings.pinecone_index_name in index_names, \
        f"Index '{settings.pinecone_index_name}' not found. Available: {index_names}"


def test_pinecone_namespace_creation(pinecone_index):
    """Test creating and querying vectors in a namespace."""
    namespace = f"test_{uuid4()}"
    
    # Upsert test vectors
    pinecone_index.upsert(
        vectors=[
            {
                "id": "vec1",
                "values": [0.1, 0.2, 0.3] + [0.0] * 1533,
                "metadata": {"doc_id": "doc1", "page": 1}
            },
            {
                "id": "vec2",
                "values": [0.1, 0.2, 0.4] + [0.0] * 1533,
                "metadata": {"doc_id": "doc1", "page": 2}
            },
        ],
        namespace=namespace
    )
    
    # Query namespace
    results = pinecone_index.query(
        vector=[0.1, 0.2, 0.3] + [0.0] * 1533,
        top_k=2,
        namespace=namespace,
        include_metadata=True
    )
    
    assert len(results.matches) == 2, f"Expected 2 matches, got {len(results.matches)}"
    assert results.matches[0].id == "vec1"
    assert results.matches[0].metadata["doc_id"] == "doc1"
    
    # Clean up
    pinecone_index.delete(ids=["vec1", "vec2"], namespace=namespace)


def test_pinecone_namespace_isolation(pinecone_index):
    """Test that queries don't cross namespace boundaries."""
    ns1 = f"chat_{uuid4()}"
    ns2 = f"chat_{uuid4()}"
    
    # Upsert to namespace 1
    pinecone_index.upsert(
        vectors=[
            {
                "id": "ns1_vec",
                "values": [0.5] * 1536,
                "metadata": {"namespace": ns1}
            }
        ],
        namespace=ns1
    )
    
    # Upsert to namespace 2
    pinecone_index.upsert(
        vectors=[
            {
                "id": "ns2_vec",
                "values": [0.6] * 1536,
                "metadata": {"namespace": ns2}
            }
        ],
        namespace=ns2
    )
    
    # Query namespace 1 - should only find ns1_vec
    results_ns1 = pinecone_index.query(
        vector=[0.5] * 1536,
        top_k=10,
        namespace=ns1,
        include_metadata=True
    )
    
    assert len(results_ns1.matches) > 0
    assert all(m.metadata["namespace"] == ns1 for m in results_ns1.matches)
    
    # Query namespace 2 - should only find ns2_vec
    results_ns2 = pinecone_index.query(
        vector=[0.6] * 1536,
        top_k=10,
        namespace=ns2,
        include_metadata=True
    )
    
    assert len(results_ns2.matches) > 0
    assert all(m.metadata["namespace"] == ns2 for m in results_ns2.matches)
    
    # Clean up
    pinecone_index.delete(ids=["ns1_vec"], namespace=ns1)
    pinecone_index.delete(ids=["ns2_vec"], namespace=ns2)


def test_pinecone_metadata_filtering(pinecone_index):
    """Test that metadata is preserved and queryable."""
    namespace = f"test_{uuid4()}"
    
    # Upsert vectors with different metadata
    pinecone_index.upsert(
        vectors=[
            {
                "id": "doc1_p1",
                "values": [0.1] * 1536,
                "metadata": {
                    "doc_id": "doc-001",
                    "page": 1,
                    "type": "text"
                }
            },
            {
                "id": "doc2_p1",
                "values": [0.1] * 1536,
                "metadata": {
                    "doc_id": "doc-002",
                    "page": 1,
                    "type": "table"
                }
            },
        ],
        namespace=namespace
    )
    
    # Query with metadata filter
    results = pinecone_index.query(
        vector=[0.1] * 1536,
        top_k=10,
        namespace=namespace,
        include_metadata=True,
        filter={
            "type": {"$eq": "table"}
        }
    )
    
    assert len(results.matches) > 0
    assert all(m.metadata["type"] == "table" for m in results.matches)
    
    # Clean up
    pinecone_index.delete(ids=["doc1_p1", "doc2_p1"], namespace=namespace)


def test_pinecone_index_stats(pinecone_index):
    """Test retrieving index statistics."""
    stats = pinecone_index.describe_index_stats()
    
    # Verify stats structure
    assert hasattr(stats, 'dimension'), "Missing dimension info"
    assert hasattr(stats, 'total_vector_count'), "Missing vector count"
    assert stats.dimension == 1536, f"Expected dimension 1536, got {stats.dimension}"
    assert stats.total_vector_count >= 0, f"Invalid vector count: {stats.total_vector_count}"
    
    print(f"\n✅ Pinecone Index Stats:")
    print(f"   Dimension: {stats.dimension}")
    print(f"   Total Vectors: {stats.total_vector_count}")
    print(f"   Namespaces: {len(stats.namespaces)}")


def test_chat_namespace_format():
    """Test that chat namespace format matches expectations."""
    from backend.app.retrieval.pinecone_store import format_chat_namespace
    
    chat_id = "12345678-1234-5678-1234-567812345678"
    namespace = format_chat_namespace(chat_id, prefix="chat")
    
    assert namespace == f"chat_{chat_id}"
    assert namespace.startswith("chat_")
    assert len(namespace) == len("chat_") + len(chat_id)

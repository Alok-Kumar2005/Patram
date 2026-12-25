#!/usr/bin/env python3
"""
Setup script to create and configure a Pinecone test index.
Run once to initialize the index for the Patram RAG system.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pinecone import Pinecone, ServerlessSpec
from backend.app.core.settings import get_settings

def setup_pinecone_index():
    """Create Pinecone index if it doesn't exist."""
    settings = get_settings()
    
    # Initialize Pinecone client
    pc = Pinecone(api_key=settings.pinecone_api_key)
    
    print(f"✓ Pinecone client initialized")
    print(f"  API Key: {settings.pinecone_api_key[:20]}...{settings.pinecone_api_key[-10:]}")
    
    # List existing indexes
    print(f"\n📋 Fetching existing indexes...")
    indexes = pc.list_indexes()
    existing_names = [idx.name for idx in indexes.indexes] if hasattr(indexes, 'indexes') else []
    print(f"  Found {len(existing_names)} index(es): {existing_names}")
    
    # Check if our index exists
    if settings.pinecone_index_name in existing_names:
        print(f"\n✅ Index '{settings.pinecone_index_name}' already exists")
        
        # Get index details
        idx = pc.Index(settings.pinecone_index_name)
        stats = idx.describe_index_stats()
        print(f"  Dimension: {stats.dimension if hasattr(stats, 'dimension') else 'N/A'}")
        print(f"  Vectors: {stats.total_vector_count if hasattr(stats, 'total_vector_count') else 'N/A'}")
        print(f"  Namespaces: {len(stats.namespaces) if hasattr(stats, 'namespaces') else 0}")
        
        return True
    
    # Create index if it doesn't exist
    print(f"\n🔨 Creating index '{settings.pinecone_index_name}'...")
    
    try:
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=1536,  # Gemini embedding dimension
            metric="cosine",
            spec=ServerlessSpec(
                cloud=settings.pinecone_cloud,
                region=settings.pinecone_region,
            )
        )
        print(f"  ✅ Index created successfully")
        print(f"  Cloud: {settings.pinecone_cloud}")
        print(f"  Region: {settings.pinecone_region}")
        print(f"  Metric: cosine")
        print(f"  Dimension: 1536")
        
        return True
    
    except Exception as e:
        if "already exists" in str(e):
            print(f"  ✅ Index already exists (created by another process)")
            return True
        print(f"  ❌ Error creating index: {e}")
        return False


def test_namespace_operations():
    """Test that we can create namespaces in the index."""
    settings = get_settings()
    pc = Pinecone(api_key=settings.pinecone_api_key)
    index = pc.Index(settings.pinecone_index_name)
    
    print(f"\n🧪 Testing namespace operations...")
    
    # Test namespace (won't actually create until we upsert)
    test_namespace = "chat_test-12345678-1234-5678-1234-567812345678"
    
    # Upsert a test vector to create namespace
    try:
        index.upsert(
            vectors=[
                {
                    "id": "test-vector-1",
                    "values": [0.1] * 1536,  # 1536 dimensions for Gemini embeddings
                    "metadata": {"test": True, "type": "test"}
                }
            ],
            namespace=test_namespace
        )
        print(f"  ✅ Upserted test vector to namespace: {test_namespace}")
        
        # Query the test vector
        results = index.query(
            vector=[0.1] * 1536,
            top_k=1,
            namespace=test_namespace,
            include_metadata=True
        )
        print(f"  ✅ Queried namespace - found {len(results.matches)} match(es)")
        
        # Clean up test vector
        index.delete(ids=["test-vector-1"], namespace=test_namespace)
        print(f"  ✅ Deleted test vector")
        
        return True
    
    except Exception as e:
        print(f"  ❌ Error testing namespace: {e}")
        return False


def main():
    """Main setup function."""
    print("=" * 60)
    print("Patram RAG - Pinecone Index Setup")
    print("=" * 60)
    
    # Setup index
    index_ok = setup_pinecone_index()
    if not index_ok:
        print("\n❌ Failed to setup index")
        return False
    
    # Test namespace operations
    namespace_ok = test_namespace_operations()
    if not namespace_ok:
        print("\n⚠️  Namespace test failed (may not be critical)")
    
    print("\n" + "=" * 60)
    print("✅ Pinecone index setup complete!")
    print("=" * 60)
    print("\nYou can now:")
    print(f"  1. Upload PDFs via POST /chats/{{id}}/documents")
    print(f"  2. Each chat creates namespace: chat_{{uuid}}")
    print(f"  3. Vectors stored in: {get_settings().pinecone_index_name}")
    print("=" * 60)
    
    return True


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⏹️  Setup cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

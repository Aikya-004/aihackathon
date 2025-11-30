import os
from dotenv import load_dotenv

# Load .env file
load_dotenv()

import faiss
import pickle

from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext
)
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding


# Paths
DOCS_PATH = os.path.join("data", "documents")
FAISS_INDEX_PATH = os.path.join("data", "faiss_index")
FAISS_STORE_PATH = os.path.join("data", "faiss_store.pkl")

_index = None


def create_faiss_index():
    """Create a new FAISS vector index from documents."""

    print("📘 Creating a new FAISS index from telecom documents...")

    # Load all documents
    documents = SimpleDirectoryReader(DOCS_PATH).load_data()

    # Embedding model
    embed_model = OpenAIEmbedding(model="text-embedding-3-small")

    # FAISS setup
    d = 1536  # embedding dimension for text-embedding-3-small
    faiss_index = faiss.IndexFlatL2(d)

    vector_store = FaissVectorStore(
        faiss_index=faiss_index
    )

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store
    )

    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model
    )

    # Save FAISS index + metadata
    faiss.write_index(faiss_index, FAISS_INDEX_PATH)
    with open(FAISS_STORE_PATH, "wb") as f:
        pickle.dump(vector_store, f)

    return index


def load_faiss_index():
    """Load FAISS index from disk if it exists."""

    if not os.path.exists(FAISS_INDEX_PATH) or not os.path.exists(FAISS_STORE_PATH):
        return None

    print("📗 Loading existing FAISS index...")

    # Load FAISS index
    faiss_index = faiss.read_index(FAISS_INDEX_PATH)

    # Load metadata store
    with open(FAISS_STORE_PATH, "rb") as f:
        vector_store = pickle.load(f)

    vector_store.faiss_index = faiss_index

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store
    )

    embed_model = OpenAIEmbedding(model="text-embedding-3-small")

    index = VectorStoreIndex(
        storage_context=storage_context,
        embed_model=embed_model
    )

    return index


def get_index():
    """Return index: load existing FAISS index OR create new."""

    global _index

    if _index is not None:
        return _index

    # Try loading FAISS
    _index = load_faiss_index()

    if _index is None:
        _index = create_faiss_index()

    return _index


def query_knowledge_base(query: str):
    """Query FAISS vector index."""

    index = get_index()
    query_engine = index.as_query_engine(similarity_top_k=3)
    response = query_engine.query(query)

    return str(response)

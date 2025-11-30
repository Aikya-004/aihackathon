# """
# Knowledge Retrieval Agent (LlamaIndex Router Engine - Final Stable)
# -------------------------------------------------------------------
# Hybrid knowledge retrieval combining:
# - Vector-based semantic document search (FAISS)
# - SQL-based factual data lookup (telecom.db)
# - RouterQueryEngine with LLMSingleSelector
# """

# import os
# from dotenv import load_dotenv
# import faiss
# from llama_index.core import (
#     VectorStoreIndex,
#     SimpleDirectoryReader,
#     StorageContext,
#     load_index_from_storage,
# )
# from llama_index.llms.openai import OpenAI
# from llama_index.embeddings.openai import OpenAIEmbedding
# from llama_index.vector_stores.faiss import FaissVectorStore
# from llama_index.core.query_engine import RouterQueryEngine
# from llama_index.core.selectors.llm_selectors import LLMSingleSelector
# from llama_index.core.tools import QueryEngineTool, ToolMetadata
# from llama_index.core import Settings
# from llama_index.core.utilities.sql_wrapper import SQLDatabase

# from llama_index.core.query_engine import SQLAutoVectorQueryEngine


# # ---------------------------------------------------------------------
# # ✅ Environment Setup
# # ---------------------------------------------------------------------
# load_dotenv()
# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# if not OPENAI_API_KEY:
#     raise ValueError("❌ Missing OpenAI API key in environment variables.")

# BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# UPLOAD_DIR = os.path.join(BASE_DIR, "data", "documents")
# DB_PATH = os.path.join(BASE_DIR, "data", "telecom.db")
# INDEX_DIR = os.path.join(BASE_DIR, "data", "knowledge_index")
# FAISS_FILE = os.path.join(INDEX_DIR, "faiss_index.bin")
# STORAGE_DIR = os.path.join(INDEX_DIR, "storage")

# os.makedirs(UPLOAD_DIR, exist_ok=True)
# os.makedirs(INDEX_DIR, exist_ok=True)
# os.makedirs(STORAGE_DIR, exist_ok=True)

# # ---------------------------------------------------------------------
# # ✅ Global LlamaIndex Configuration
# # ---------------------------------------------------------------------
# Settings.llm = OpenAI(model="gpt-4o-mini", api_key=OPENAI_API_KEY)
# Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small", api_key=OPENAI_API_KEY)


# # ---------------------------------------------------------------------
# # ✅ Build FAISS Vector Index
# # ---------------------------------------------------------------------
# def build_vector_index():
#     """Build FAISS index from uploaded documents and persist full storage context."""
#     print("📘 Building FAISS vector index for knowledge retrieval...")

#     docs = SimpleDirectoryReader(UPLOAD_DIR, recursive=True).load_data()
#     if not docs:
#         raise ValueError(f"❌ No documents found in {UPLOAD_DIR}. Please upload PDFs or text files.")

#     from llama_index.core.storage.docstore import SimpleDocumentStore
#     from llama_index.core.storage.index_store import SimpleIndexStore

#     # Create stores explicitly
#     docstore = SimpleDocumentStore()
#     index_store = SimpleIndexStore()

#     # Create FAISS vector store (1536 = embedding dimension)
#     faiss_index = faiss.IndexFlatL2(1536)
#     vector_store = FaissVectorStore(faiss_index=faiss_index)

#     # Attach all stores to storage context
#     storage_context = StorageContext.from_defaults(
#         vector_store=vector_store,
#         docstore=docstore,
#         index_store=index_store,
#         persist_dir=STORAGE_DIR,
#     )

#     # Build and persist the index
#     index = VectorStoreIndex.from_documents(docs, storage_context=storage_context)
#     storage_context.persist()

#     expected_files = [
#         os.path.join(STORAGE_DIR, "docstore.json"),
#         os.path.join(STORAGE_DIR, "index_store.json"),
#     ]
#     for file in expected_files:
#         if os.path.exists(file):
#             print(f"✅ Created: {file}")
#         else:
#             print(f"⚠️ Warning: {file} not found (check permissions or rebuild)")

#     print(f"✅ Vector knowledge base built and persisted successfully at {STORAGE_DIR}")
#     return index


# # ---------------------------------------------------------------------
# # ✅ Load or Auto-Heal Index
# # ---------------------------------------------------------------------
# def load_vector_index():
#     """Load FAISS index if exists; rebuild automatically if missing or corrupted."""
#     try:
#         storage_files = [
#             os.path.join(STORAGE_DIR, "docstore.json"),
#             os.path.join(STORAGE_DIR, "index_store.json"),
#         ]
#         if os.path.exists(FAISS_FILE) and all(os.path.exists(f) for f in storage_files):
#             print("📂 Loading existing FAISS vector index...")
#             faiss_index = faiss.read_index(FAISS_FILE)
#             vector_store = FaissVectorStore(faiss_index=faiss_index)
#             storage_context = StorageContext.from_defaults(vector_store=vector_store, persist_dir=STORAGE_DIR)
#             index = load_index_from_storage(storage_context)
#             print("✅ Existing FAISS vector index loaded successfully.")
#         else:
#             print("⚠️ Missing index or storage files — rebuilding index...")
#             index = build_vector_index()
#         return index
#     except Exception as e:
#         print(f"⚠️ Failed to load FAISS index ({e}) — rebuilding clean index...")
#         return build_vector_index()


# # ---------------------------------------------------------------------
# # ✅ Create SQL Query Engine
# # ---------------------------------------------------------------------
# def create_sql_engine():
#     """Create SQL database query engine for factual lookups."""
#     if not os.path.exists(DB_PATH):
#         raise FileNotFoundError(f"❌ Database not found at {DB_PATH}")

#     db = SQLDatabase.from_uri(f"sqlite:///{DB_PATH}")

#     sql_prompt = """
#     You are an expert in converting natural language telecom questions into SQL queries.
#     Database contains tables for:
#     - coverage_areas (for location-based questions)
#     - device_compatibility (for phone model support)
#     - technical_specs (for network technology details)

#     When asked:
#     1. Retrieve only relevant columns.
#     2. Use WHERE clauses efficiently.
#     3. Always SELECT clear, human-readable data.
#     """

#     # ✅ Correct for LlamaIndex ≤ 0.11.x
#     sql_engine = SQLAutoVectorQueryEngine(
#         sql_database=db,
#         llm=Settings.llm,
#         embed_model=Settings.embed_model,
#         context_str=sql_prompt
#     )

#     print("✅ SQL factual lookup engine ready.")
#     return sql_engine




# # ---------------------------------------------------------------------
# # ✅ Create Router Engine (Vector + SQL)
# # ---------------------------------------------------------------------
# def create_knowledge_engine():
#     """Build router query engine that switches between vector and SQL engines."""
#     print("⚙️ Initializing hybrid router knowledge engine...")

#     # Load engines
#     vector_index = load_vector_index()
#     vector_engine = vector_index.as_query_engine(similarity_top_k=3)
#     sql_engine = create_sql_engine()

#     # Wrap engines in QueryEngineTools
#     vector_tool = QueryEngineTool(
#         query_engine=vector_engine,
#         metadata=ToolMetadata(name="vector_search", description="Best for conceptual or how-to telecom questions."),
#     )
#     sql_tool = QueryEngineTool(
#         query_engine=sql_engine,
#         metadata=ToolMetadata(name="sql_search", description="Best for factual or data-based telecom questions."),
#     )

#     selector_prompt = """
#     You must choose the right engine for the user's query:
#     - Use VECTOR SEARCH for conceptual or how-to questions (e.g., "How do I enable VoLTE?")
#     - Use SQL SEARCH for factual, data-driven questions (e.g., "Which areas have 5G coverage?")
#     Always explain your reasoning before answering.
#     """

#     selector = LLMSingleSelector.from_defaults(llm=Settings.llm, system_prompt=selector_prompt)

#     router_engine = RouterQueryEngine(
#         selector=selector,
#         query_engine_tools=[vector_tool, sql_tool],
#         verbose=True,
#     )

#     print("✅ Router knowledge engine ready.")
#     return router_engine


# # ---------------------------------------------------------------------
# # ✅ Process User Query
# # ---------------------------------------------------------------------
# def process_knowledge_query(query: str) -> str:
#     """Run user query through the hybrid router engine."""
#     try:
#         engine = create_knowledge_engine()
#         response = engine.query(query)
#         return f"""
# ==============================
# 📚 Knowledge Retrieval Summary
# ==============================
# User Query: {query}

# {response}
# """
#     except Exception as e:
#         return f"❌ Knowledge retrieval engine error: {e}"


# # ---------------------------------------------------------------------
# # ✅ Test Run
# # ---------------------------------------------------------------------
# if __name__ == "__main__":
#     print("🔍 Testing hybrid knowledge retrieval (LlamaIndex)...")
#     test_query = "Which areas have 5G coverage?"
#     print(process_knowledge_query(test_query))

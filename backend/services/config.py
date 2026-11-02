"""Configuration settings and environment management for Smart Document Assistant."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Disable ChromaDB telemetry to avoid console noise and network attempts
os.environ["ANONYMIZED_TELEMETRY"] = "False"
import logging
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

# Set HF_HUB_OFFLINE if local cache exists to eliminate network timeout delays
_hf_cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2"
if _hf_cache_dir.exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# Define base paths
SERVICES_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SERVICES_DIR.parent
BASE_DIR = BACKEND_DIR.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma_db"
REGISTRY_FILE = DATA_DIR / "document_registry.json"

# Load environment variables from .env file at BASE_DIR if present
ENV_PATH = BASE_DIR / ".env"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH)
else:
    load_dotenv()

# Automatically create data directories
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# Document chunking parameters
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1500"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "300"))

# RAG Retrieval parameters
RETRIEVAL_K: int = int(os.getenv("RETRIEVAL_K", "5"))
RETRIEVAL_FETCH_K: int = int(os.getenv("RETRIEVAL_FETCH_K", "20"))
RETRIEVAL_LAMBDA_MULT: float = float(os.getenv("RETRIEVAL_LAMBDA_MULT", "0.5"))

# Hybrid Search parameters (Dense + BM25 + Reciprocal Rank Fusion)
HYBRID_DENSE_K: int = int(os.getenv("HYBRID_DENSE_K", "10"))
HYBRID_BM25_K: int = int(os.getenv("HYBRID_BM25_K", "10"))
RRF_K: int = int(os.getenv("RRF_K", "60"))
USE_HYBRID_SEARCH: bool = os.getenv("USE_HYBRID_SEARCH", "True").strip().lower() in ("true", "1", "yes")

# ChromaDB collection
CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "pdf_rag_collection")

# File upload restrictions
MAX_UPLOAD_SIZE_BYTES: int = 20 * 1024 * 1024  # 20 MB per PDF
ALLOWED_EXTENSIONS: set[str] = {".pdf"}
PDF_MAGIC_BYTES: bytes = b"%PDF-"

# Model identifiers
# 'gemini-3.5-flash-lite' offers instant ~1.4s responses (TTFT ~1.1s)
# 'gemini-3.5-flash' offers balanced ~5s responses
# 'gemini-2.5-flash' uses deep reasoning (~45s)
EMBEDDING_MODEL_NAME: str = os.getenv(
    "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
)
GEMINI_MODEL_NAME: str = os.getenv("GEMINI_MODEL_NAME", "gemini-3.5-flash-lite")

# API Keys and endpoints
GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
BACKEND_HOST: str = os.getenv("BACKEND_HOST", "127.0.0.1")
BACKEND_PORT: int = int(os.getenv("BACKEND_PORT", "8000"))
BACKEND_URL: str = os.getenv("BACKEND_URL", f"http://{BACKEND_HOST}:{BACKEND_PORT}")

# Part 3: Backend Deep Dive

## 1. Backend Framework & Entry Point

The backend is built with **FastAPI** (`backend/main.py`), a modern, high-performance asynchronous web framework for Python 3.10+. It runs on the **Uvicorn** ASGI application server.

### Why FastAPI?
1. **Asynchronous Architecture (`async`/`await`)**: Enables concurrent non-blocking I/O operations, which is essential for real-time Server-Sent Events (SSE) token streaming.
2. **Native Pydantic Data Validation**: Enforces strict typing and data parsing for incoming JSON bodies and query parameters, returning automatic HTTP 422 errors for malformed requests.
3. **Automated Documentation**: Generates interactive OpenAPI Swagger docs at `http://127.0.0.1:8000/docs` and ReDoc at `/redoc`.
4. **Lifespan Context Management**: Provides an asynchronous startup/shutdown hook (`lifespan`) to pre-warm heavy ML models and initialize database indexes before handling traffic.

---

## 2. Server Startup & The Lifespan Context Manager

In `backend/main.py`, the application lifecycle is managed using FastAPI's `@asynccontextmanager`:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-warm local embedding model and synchronize BM25 index from persistent store."""
    logger.info("Initializing Smart Document Assistant services on startup...")

    def _init_services():
        try:
            _ = vector_service.embeddings
            logger.info("Local embedding model pre-warmed successfully.")
        except Exception as e:
            logger.warning(f"Embedding pre-warming deferred: {e}")

        try:
            existing_chunks = vector_service.get_all_documents()
            bm25_service.initialize(existing_chunks)
            logger.info(f"BM25 index synchronized with {len(existing_chunks)} existing chunks.")
        except Exception as e:
            logger.warning(f"BM25 index initial synchronization deferred: {e}")

    await asyncio.to_thread(_init_services)
    yield
```

### What Happens During Startup?
1. **Model Pre-Warming**: `vector_service.embeddings` is invoked for the first time. This loads PyTorch and the `all-MiniLM-L6-v2` Sentence Transformer weights into memory. By doing this on startup, the first user who queries the app does not experience an 8-second cold-start latency penalty.
2. **Index Bootstrapping**: `vector_service.get_all_documents()` queries ChromaDB for all persisted document chunks. These chunks are immediately passed to `bm25_service.initialize()`, constructing the in-memory `BM25Okapi` sparse keyword index.
3. **Offloading via `asyncio.to_thread`**: Model weight loading and BM25 tokenization are CPU-intensive operations. `asyncio.to_thread` runs them in a separate thread pool executor, keeping the async event loop responsive.
4. **Yielding to Traffic**: Once `yield` is reached, Uvicorn binds to port `8000` and begins accepting incoming HTTP requests.

---

## 3. Pydantic Request & Response Validation Schemas

FastAPI uses Pydantic models to validate incoming requests and serialize outgoing responses.

```python
class Citation(BaseModel):
    filename: str
    pages: list[int]

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Natural language question to ask")
    model: Optional[str] = Field(None, description="Optional Gemini model override")
    document_id: Optional[str] = Field(None, description="Optional document ID to restrict search to a specific document")
    history: Optional[list[dict[str, str]]] = Field(None, description="Optional previous conversation history turns")

class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]

class DocumentItem(BaseModel):
    document_id: str
    filename: str
    file_hash: str
    file_size: int
    chunk_count: int
    page_count: int
    upload_timestamp: str
    suggested_questions: list[str]

class DocumentListResponse(BaseModel):
    documents: list[DocumentItem]
    total_documents: int

class UploadResultItem(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    page_count: int
    suggested_questions: list[str]

class UploadResponse(BaseModel):
    message: str
    uploaded: list[UploadResultItem]
    duplicates: list[str]
    errors: list[str]
```

### Key Technical Considerations:
- **`AskRequest.question`**: Enforces `min_length=1`. If an empty string or whitespace is submitted, FastAPI rejects the request with HTTP 400 Bad Request before calling any downstream vector or LLM services.
- **`AskRequest.document_id`**: Optional string. If provided, retrieval is restricted strictly to chunks belonging to that specific document, preventing cross-document contamination.
- **`AskRequest.history`**: Accepts a list of dictionaries representing past conversation turns `[{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]` enabling multi-turn conversations.

---

## 4. API Endpoints Reference

### 1. `GET /`
- **Purpose**: Root welcome endpoint and API status ping.
- **Returns**: `{"message": "Welcome to Smart Document Assistant API", "status": "online", "docs_url": "/docs"}`

### 2. `GET /health`
- **Purpose**: System health check, active configuration inspection, and index statistics.
- **Returns**:
  ```json
  {
    "status": "healthy",
    "gemini_configured": true,
    "gemini_model": "gemini-3.5-flash-lite",
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "total_documents": 2,
    "total_chunks": 7,
    "chunk_size": 1500,
    "chunk_overlap": 300,
    "retrieval_k": 5,
    "retrieval_fetch_k": 20,
    "hybrid_search_enabled": true,
    "hybrid_dense_k": 10,
    "hybrid_bm25_k": 10,
    "rrf_k": 60,
    "bm25_indexed_chunks": 7
  }
  ```

### 3. `POST /upload`
- **Parameters**: `files: list[UploadFile] = File(...)`
- **Purpose**: Ingests one or more PDF documents.
- **Processing Steps**:
  1. Validates file extension (`.pdf`), magic bytes (`%PDF-`), and size ($\le 20\text{ MB}$).
  2. Computes SHA-256 hash. Checks `registry_service.find_by_hash(file_hash)`. If found, reports duplicate and skips.
  3. Writes file to `data/uploads/{document_id}_{safe_filename}`.
  4. Parses pages and creates chunks via `pdf_service.load_and_split_pdf()`. If parsing fails, automatically deletes the physical file.
  5. Inserts chunks into ChromaDB (`vector_service.add_documents`) and BM25 index (`bm25_service.add_documents`).
  6. Generates 3–4 suggested questions using Gemini.
  7. Persists metadata record to `data/document_registry.json`.

### 4. `GET /documents`
- **Purpose**: Returns all registered documents sorted descending by upload timestamp.

### 5. `DELETE /documents/{document_id}`
- **Purpose**: Completely deletes a document:
  1. Removes vectors matching `document_id` from ChromaDB.
  2. Removes document chunks from the `BM25Service` in-memory index.
  3. Deletes document record from `document_registry.json`.
  4. Unlinks the physical PDF file from `data/uploads/`.

### 6. `POST /ask`
- **Purpose**: Synchronous grounded RAG QA.
- **Processing Steps**:
  1. Screens query for prompt injection via `security_service.screen_user_input()`.
  2. If safe, expands follow-up query pronouns if `history` is provided.
  3. Executes hybrid search (`hybrid_search_service.search()`) with optional `document_id` filter.
  4. Passes retrieved context and conversation history to `llm_service.generate_answer()`.
  5. Returns answer and deduplicated page citations (or suppresses citations if the answer states information was not found).

### 7. `POST /ask/stream`
- **Purpose**: Real-time token streaming via Server-Sent Events (SSE).
- **Media Type**: `text/event-stream`
- **Headers**:
  - `Cache-Control: no-cache`
  - `Connection: keep-alive`
  - `X-Accel-Buffering: no`
- **Event Protocol**:
  - `data: {"type": "token", "content": "..."}`
  - `data: {"type": "done", "citations": [{"filename": "doc.pdf", "pages": [1]}]}`

---

## 5. Service Layer Architecture (Design Patterns)

The backend follows the **Service Layer Pattern**. The API controllers in `main.py` handle HTTP request routing, while business logic is encapsulated in singleton services under `backend/services/`:

```mermaid
flowchart TD
    API["FastAPI Routes (main.py)"]
    
    API --> SecuritySvc["SecurityService (Input Screening & Delimiter Sanitization)"]
    API --> PDFSvc["PDFService (Validation, PyPDF, Chunking)"]
    API --> RegistrySvc["RegistryService (Atomic JSON Document Registry)"]
    API --> HybridSvc["HybridSearchService (Reciprocal Rank Fusion)"]
    API --> LLMSvc["LLMService (Gemini Integration, Prompts, Streaming)"]
    
    HybridSvc --> VectorSvc["VectorService (Local Embeddings & ChromaDB)"]
    HybridSvc --> BM25Svc["BM25Service (In-Memory BM25Okapi Index)"]
```

### Thread Safety & Concurrency
Multiple requests can hit FastAPI concurrently. To ensure thread safety:
- **`VectorService`**: Employs `threading.RLock()` across embedding initialization, collection counting, and vector insertions.
- **`BM25Service`**: Employs `threading.RLock()` during index rebuilding, document addition, and search.
- **`RegistryService`**: Employs `threading.RLock()` and writes to a `.tmp` file before an atomic `replace` to prevent JSON corruption during simultaneous writes.

---

## 6. End-to-End Request Lifecycle (`POST /ask/stream`)

Here is the exact code execution path when a user submits a question:

```mermaid
sequenceDiagram
    autonumber
    actor User as User / Streamlit
    participant Main as backend/main.py
    participant Sec as security_service.py
    participant Hybrid as hybrid_search_service.py
    participant Chroma as vector_service.py
    participant BM25 as bm25_service.py
    participant LLM as llm_service.py
    participant Gemini as Google Gemini Cloud API

    User->>Main: POST /ask/stream {question, model, document_id, history}
    Main->>Sec: screen_user_input(question)
    Sec-->>Main: SecurityScanResult(is_safe=True)

    alt Follow-up detected (pronouns or short query)
        Main->>Main: Expand search_query with previous question context
    end

    Main->>Hybrid: search(query, k=5, dense_k=10, bm25_k=10, rrf_k=60, doc_id)
    par Parallel Candidate Retrieval
        Hybrid->>Chroma: similarity_search(query, k=10, filter=doc_id)
        Chroma-->>Hybrid: 10 Dense Documents
    and
        Hybrid->>BM25: search(query, k=10, doc_id)
        BM25-->>Hybrid: 10 Sparse BM25 Documents
    end

    Hybrid->>Hybrid: reciprocal_rank_fusion(dense_docs, sparse_docs, k=5)
    Hybrid-->>Main: Top 5 Fused Document Chunks

    Main->>LLM: extract_citations(chunks)
    LLM-->>Main: [Citation(filename, pages)]

    Main->>LLM: stream_answer(question, chunks, model, history)
    LLM->>Sec: sanitize_untrusted_context(chunks)
    LLM->>LLM: build_chat_messages(history, formatted_context, question)
    LLM->>Gemini: astream(messages)

    loop Token by Token
        Gemini-->>LLM: chunk token
        LLM-->>Main: token string
        Main-->>User: SSE data: {"type": "token", "content": token}
    end

    alt Answer states information could not be found
        Main->>LLM: is_unanswerable_or_refusal(full_answer)
        LLM-->>Main: True (Citations suppressed to [])
    end

    Main-->>User: SSE data: {"type": "done", "citations": citations}
```

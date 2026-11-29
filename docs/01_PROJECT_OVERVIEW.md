# Part 1: Project Architecture Overview

## 1. What is this Project?

**Smart Document Assistant** (also referred to as **Advanced Document Assistant**) is an enterprise-grade, end-to-end **Retrieval-Augmented Generation (RAG)** application. It allows users to upload multiple PDF documents (such as technical resumes, product manuals, financial reports, or research papers) and ask questions in natural language. 

The application retrieves the most relevant excerpts across the documents, synthesizes a grounded answer using **Google Gemini**, streams the response token-by-token in real time, and provides exact page-level source citations.

---

## 2. What Problem Does It Solve?

Standard Large Language Models (LLMs) like GPT-4 or Gemini have two major limitations:
1. **Knowledge Cutoff & Private Data Blindness**: They do not know about your private files, internal company documents, or newly created resumes.
2. **Hallucinations**: When asked about specific factual details they don't know, LLMs often make up plausible-sounding but incorrect information.

**Naive RAG Limitations**:
A basic RAG system typically converts text into vectors (embeddings) and searches a vector database using cosine similarity. While effective for broad semantic concepts, pure vector search frequently fails on:
- Exact acronyms (e.g., `DBMS`, `OOP`, `CI/CD`).
- Product codes, model numbers, and technical identifiers.
- Specific names, emails, phone numbers, and dates.
- Direct prompt injection attacks hidden in user queries or inside uploaded PDF files.

**How This Project Solves It**:
- **Hybrid Retrieval**: Combines dense semantic vector retrieval (ChromaDB + Sentence Transformers) with sparse keyword retrieval (BM25Okapi) using **Reciprocal Rank Fusion (RRF)**.
- **Strict Grounding**: Instructs the LLM through system prompts and XML-delimited untrusted context frames to answer **only** from retrieved document chunks.
- **False Citation Suppression**: Dynamically detects when an answer states that information was not found, suppressing false source citations.
- **Multi-Layer Security**: Pre-screens queries for jailbreaks, prompt leakage, and instruction overrides, and neutralizes delimiter breakout tags inside document text.

---

## 3. Key Capabilities and Features

| Feature | Description | Implementation Location |
| :--- | :--- | :--- |
| **Multi-PDF Ingestion** | Upload multiple PDFs simultaneously; validates file size ($\le 20\text{ MB}$), file extension (`.pdf`), and magic bytes (`%PDF-`). | `backend/services/pdf_service.py` |
| **SHA-256 Deduplication** | Computes cryptographic hash of file content to prevent re-indexing identical documents. | `backend/services/pdf_service.py`, `backend/services/registry_service.py` |
| **Local Vector Embeddings** | Generates 384-dimensional embeddings locally on CPU using `all-MiniLM-L6-v2` with zero external API costs. | `backend/services/vector_service.py` |
| **Persistent Vector Store** | Stores embeddings and metadata in ChromaDB backed by persistent SQLite storage. | `backend/services/vector_service.py` (`data/chroma_db/`) |
| **Sparse BM25 Indexing** | In-memory `BM25Okapi` inverted index synchronized automatically on startup, document upload, and document deletion. | `backend/services/bm25_service.py` |
| **Reciprocal Rank Fusion (RRF)** | Merges dense and sparse ranked lists using ordinal rank fusion with smoothing constant $k=60$. | `backend/services/hybrid_search_service.py` |
| **Prompt Injection Protection** | Heuristic regex screening against instruction overrides, prompt leakage, role hijacking (DAN), and XML delimiter breakout attacks. | `backend/services/security_service.py` |
| **Multi-Turn Conversation Memory** | Accepts conversation history, maintains context across turns, and expands follow-up queries containing pronouns (`he`, `it`, `that`). | `backend/main.py`, `backend/services/llm_service.py` |
| **Scoped Document Filtering** | Users can search across all uploaded documents or restrict search to a single selected document. | `backend/main.py`, `frontend/app.py` |
| **Real-Time Token Streaming** | Server-Sent Events (SSE) stream Gemini responses token-by-token directly to the user interface. | `backend/main.py` (`/ask/stream`), `frontend/app.py` |
| **Exact Page Citations** | Extracts document name and 1-based page numbers for full attribution, while suppressing citations for unanswerable questions. | `backend/services/llm_service.py` |
| **Information Retrieval Evaluation** | CLI tool calculating Precision@K, Recall@K, and Mean Reciprocal Rank (MRR) comparing dense vs. hybrid search. | `backend/evaluation/` |

---

## 4. Technology Stack & Why Each Component Was Chosen

| Technology | Version | Purpose in Application | Why It Was Chosen |
| :--- | :--- | :--- | :--- |
| **FastAPI** | `>=0.111.0` | Backend asynchronous REST API framework | High performance (ASGI), native Pydantic validation, automatic OpenAPI docs (`/docs`), and asynchronous generator support for SSE streaming. |
| **Uvicorn** | `>=0.30.0` | ASGI web application server | Production-ready asynchronous server built on `uvloop` and `httptools` capable of handling concurrent SSE streams. |
| **Streamlit** | `>=1.35.0` | Frontend web interface | 100% Python-based interactive UI with built-in chat components (`st.chat_message`, `st.chat_input`, `st.write_stream`), eliminating the need for a separate Node/React build pipeline. |
| **Google Gemini** | `gemini-3.5-flash-lite`, `gemini-3.5-flash` | LLM text generation and question suggestion | `gemini-3.5-flash-lite` delivers ultra-fast time-to-first-token (~1.2s), low latency, and large context windows at economical API pricing. |
| **Sentence Transformers** | `all-MiniLM-L6-v2` (384 dims) | Dense text embeddings | Runs 100% locally on CPU, deterministic, fast inference (~15ms per chunk), zero API billing, and compact 384-dimensional vectors. |
| **ChromaDB** | `>=0.5.3` | Persistent vector database | Lightweight, embedded (no external Docker daemon or server required), persists to local disk via SQLite and HNSW index files. |
| **rank-bm25** | `>=0.2.2` | Sparse keyword retrieval | Pure Python implementation of the industry-standard BM25Okapi algorithm for exact term matching. |
| **PyPDF** | `>=4.2.0` | PDF page parsing and text extraction | Fast, pure-Python PDF reader that extracts text page-by-page to allow exact page-number citation tracking. |
| **LangChain** | `>=0.2.14` | AI abstraction wrappers | Provides standardized interfaces: `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `HuggingFaceEmbeddings`, `Chroma`, and `ChatGoogleGenerativeAI`. |
| **pytest** | `>=8.0.0` | Unit and integration testing | Industry standard test runner for validating API endpoints, RRF math, prompt injection guards, and IR metrics. |

---

## 5. Overall Architecture Diagram

```mermaid
flowchart TD
    subgraph Frontend_Layer ["Frontend Layer (Streamlit on :8501)"]
        UI["Web Chat UI (frontend/app.py)"]
        Sidebar["Sidebar Controls: Model Selector, Scope Filter, PDF Upload"]
    end

    subgraph API_Layer ["API Layer (FastAPI on :8000)"]
        Main["FastAPI Router (backend/main.py)"]
        UploadEP["POST /upload"]
        AskEP["POST /ask & POST /ask/stream (SSE)"]
        DocsEP["GET /documents & DELETE /documents/{id}"]
        HealthEP["GET /health"]
    end

    subgraph Security_Layer ["Security Layer"]
        SecScreen["Input Screening (security_service.py)"]
        Sanitize["Context Sanitizer & XML Framing"]
    end

    subgraph Retrieval_Layer ["Hybrid Retrieval Layer"]
        HybridSvc["Hybrid Search Service (hybrid_search_service.py)"]
        DenseRet["Dense Vector Search (ChromaDB + all-MiniLM-L6-v2)"]
        SparseRet["Sparse Keyword Search (BM25Okapi Service)"]
        RRF["Reciprocal Rank Fusion (k=60)"]
    end

    subgraph Storage_Layer ["Data & Storage Layer"]
        Registry["JSON Registry (data/document_registry.json)"]
        DiskUploads["PDF Files (data/uploads/)"]
        ChromaStore["ChromaDB Vector Store (data/chroma_db/)"]
    end

    subgraph Generation_Layer ["LLM Generation Layer"]
        LLMSvc["LLM Service (llm_service.py)"]
        GeminiAPI["Google Gemini API (Cloud)"]
    end

    UI -->|"HTTP Request (Upload / Ask)"| Main
    Sidebar -->|"Upload PDFs"| UploadEP
    Sidebar -->|"Poll Health"| HealthEP

    UploadEP --> DiskUploads
    UploadEP --> Registry
    UploadEP --> DenseRet
    UploadEP --> SparseRet

    AskEP --> SecScreen
    SecScreen -->|"Query Safe"| HybridSvc
    SecScreen -->|"Blocked"| UI

    HybridSvc --> DenseRet
    HybridSvc --> SparseRet
    DenseRet --> ChromaStore
    DenseRet --> RRF
    SparseRet --> RRF

    RRF -->|"Top-K Fused Chunks"| Sanitize
    Sanitize --> LLMSvc
    LLMSvc -->|"Prompt with XML Untrusted Frame"| GeminiAPI
    GeminiAPI -->|"Token Stream"| AskEP
    AskEP -->|"SSE Stream (`data: ...`)"| UI
```

---

## 6. How Components Communicate

1. **Frontend to Backend**:
   - The Streamlit frontend interacts with FastAPI purely via standard HTTP REST requests using Python's `requests` library.
   - For streaming responses, Streamlit opens an HTTP POST connection to `/ask/stream` with `stream=True` and consumes `text/event-stream` chunks line-by-line.
2. **Backend to Embedding Model**:
   - The backend directly executes `HuggingFaceEmbeddings` in-process on CPU via PyTorch. No network calls are made for embedding generation.
3. **Backend to Vector Database**:
   - ChromaDB runs as an embedded database in the same Python process. It reads and writes to local SQLite and binary HNSW files in `data/chroma_db/`.
4. **Backend to Google Gemini LLM**:
   - `ChatGoogleGenerativeAI` from `langchain_google_genai` communicates with Google's cloud API endpoint (`generativelanguage.googleapis.com`) using gRPC/HTTPS, authenticated by your `GOOGLE_API_KEY`.
5. **Backend to Document Registry**:
   - Document metadata (file name, hash, page count, chunk count, timestamp, suggested questions) is persisted atomically in `data/document_registry.json`.

---

## 7. Complete Application Workflow

### Step 1: Application Launch
1. User runs `start.bat` (or `start.ps1`).
2. The script launches `uvicorn backend.main:app` in Window 1.
3. FastAPI's `lifespan` hook initializes, pre-warming the `all-MiniLM-L6-v2` embedding model and loading persisted ChromaDB chunks into the `BM25Service` in-memory index.
4. The startup script polls `http://127.0.0.1:8000/health` until it returns HTTP 200.
5. The script launches Streamlit on `http://localhost:8501`.

### Step 2: Ingesting Documents (Upload)
1. User drags and drops `resume.pdf` in the sidebar and clicks **Process & Index PDFs**.
2. Streamlit sends a multipart form POST request to `/upload`.
3. Backend validates file extension (`.pdf`), size ($\le 20\text{ MB}$), and magic bytes (`%PDF-`).
4. SHA-256 hash is computed. If the hash already exists in `document_registry.json`, upload is skipped as a duplicate.
5. `pdf_service.load_and_split_pdf()` extracts text page by page using `PyPDFLoader` and segments it into 1500-character chunks with 300-character overlap.
6. Chunks are converted to embeddings and written to ChromaDB.
7. Chunks are tokenized and added to `bm25_service`.
8. Gemini generates 3–4 suggested questions from a text sample.
9. Document is recorded in `data/document_registry.json` and response is sent back to UI.

### Step 3: Asking a Question
1. User enters: *"What is Kishan Soni's contact email?"*
2. Streamlit sends POST `/ask/stream` with `question`, `model`, `document_id` (if scoped), and prior chat history.
3. **Security Screening**: `security_service.screen_user_input()` verifies the query does not contain injection or jailbreak patterns.
4. **Hybrid Retrieval**:
   - Dense retrieval queries ChromaDB for top 10 semantic matches.
   - Sparse retrieval queries BM25Okapi for top 10 keyword matches.
   - Reciprocal Rank Fusion ranks and deduplicates the candidate chunks.
   - Top 5 fused chunks are selected.
5. **Context Sanitization & Framing**:
   - Chunks are sanitized (stripping premature closing XML tags) and wrapped in `<untrusted_document_context>`.
6. **LLM Generation**:
   - Prompt is submitted to Gemini Flash with grounded system directives.
   - Gemini streams tokens back via Server-Sent Events.
   - If the answer indicates information was not found, citations are suppressed to `[]`.
   - The UI displays the streaming text and trailing page citation badges.

---

## 8. External Services and Cloud APIs

The architecture is deliberately designed to minimize cloud dependencies:
- **Local Components (Zero External Calls)**:
  - Text extraction (PyPDF)
  - Text chunking (RecursiveCharacterTextSplitter)
  - Vector embeddings (Sentence Transformers `all-MiniLM-L6-v2`)
  - Vector storage & similarity search (ChromaDB)
  - Keyword indexing & search (rank-bm25)
  - Security screening (Regex heuristics)
- **External Cloud API (Only 1 External Dependency)**:
  - **Google Gemini API**: Used exclusively for answer generation (`/ask`, `/ask/stream`) and suggested question generation (`/upload`). Requires `GOOGLE_API_KEY`.

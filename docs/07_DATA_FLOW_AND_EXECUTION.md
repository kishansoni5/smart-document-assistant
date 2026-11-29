# Data Flow & Execution Guide — Advanced Document Assistant

This guide provides an end-to-end trace of how data flows through the **Advanced Document Assistant** system. It details the step-by-step execution lifecycle for the two primary operations:
1. **Document Ingestion Workflow**: From raw binary PDF file upload to vector embeddings, sparse inverted index generation, and registry persistence.
2. **Question-Answering & Retrieval Workflow**: From user query input to security screening, hybrid retrieval, Reciprocal Rank Fusion, prompt framing, LLM token streaming via Server-Sent Events (SSE), and client rendering.

---

## 1. Document Ingestion Workflow

When a user drags and drops a PDF into the Streamlit sidebar, the system executes an 11-step pipeline that transforms raw binary data into searchable vector embeddings and BM25 token frequencies.

### 1.1 Ingestion Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User as User (Browser)
    participant UI as Streamlit Frontend (app.py)
    participant API as FastAPI Router (main.py)
    participant PDF as PDF Service (pdf_service.py)
    participant VEC as Vector Service (vector_service.py)
    participant BM25 as BM25 Service (bm25_service.py)
    participant REG as Registry Service (registry_service.py)
    participant DB as ChromaDB & Disk Storage

    User->>UI: Uploads "annual_report.pdf" (File Picker)
    UI->>API: POST /upload (multipart/form-data)
    
    rect rgb(240, 248, 255)
        Note over API,PDF: Step 1: Validation & Deduplication
        API->>PDF: validate_pdf(file)
        PDF-->>API: Validated (MIME type + %PDF- magic bytes + size <= 20MB)
        API->>API: Compute SHA-256 hash of byte stream
        API->>REG: check_duplicate_by_hash(file_hash)
        REG-->>API: Not duplicate (or returns existing doc if matched)
    end

    rect rgb(255, 250, 240)
        Note over API,PDF: Step 2: Extraction & Chunking
        API->>DB: Save binary bytes to data/uploads/{doc_id}.pdf
        API->>PDF: extract_and_chunk(file_path, doc_id)
        PDF->>PDF: PyPDFLoader loads pages into Document objects
        PDF->>PDF: Clean text (strip control chars, normalize whitespace)
        PDF->>PDF: RecursiveCharacterTextSplitter(chunk_size=1500, overlap=300)
        PDF-->>API: List[Document] (Chunks with doc_id, page, source metadata)
    end

    rect rgb(245, 255, 245)
        Note over API,DB: Step 3: Indexing & Persistence
        API->>VEC: add_documents(chunks)
        VEC->>VEC: HuggingFaceEmbeddings encodes chunks to 384d vectors
        VEC->>DB: Insert vectors + metadata into ChromaDB HNSW index
        API->>BM25: index_documents(chunks)
        BM25->>BM25: Tokenize chunks into memory for BM25Okapi scoring
        API->>REG: register_document(doc_metadata)
        REG->>DB: Atomic write to data/document_registry.json
    end

    API-->>UI: HTTP 200 OK (DocumentUploadResponse JSON)
    UI->>UI: Update st.session_state.documents
    UI-->>User: Success toast + Document card rendered in sidebar
```

---

### 1.2 Step-by-Step Data Transformations During Ingestion

```
[Raw PDF File: 4.2 MB Binary]
       │
       ▼ (PyPDFLoader.load)
[List of Page Documents: N objects with page_content and page index]
       │
       ▼ (clean_text)
[Sanitized Page Documents: Stripped of ASCII \x00-\x08, normalized newlines]
       │
       ▼ (RecursiveCharacterTextSplitter: size=1500, overlap=300)
[List of Chunks: M Document objects, metadata enriched with chunk_index & doc_id]
       ├───► (HuggingFaceEmbeddings: all-MiniLM-L6-v2) ──► [384d Dense Floats] ──► ChromaDB (HNSW)
       ├───► (BM25 Tokenizer: lowercase + punctuation strip) ──► [Token Arrays] ──► BM25Okapi
       └───► (Document Metadata) ─────────────────────────────────────────────► document_registry.json
```

1. **Binary Stream to Filesystem**:
   - The raw byte stream is read asynchronously via `await file.read()`.
   - File size is checked against `MAX_FILE_SIZE_BYTES` ($20 \times 1024 \times 1024$ bytes).
   - Magic bytes are checked: the first 5 bytes must be `%PDF-`.
   - A SHA-256 cryptographic hash of the content is computed.
   - The file is saved to disk at `data/uploads/{doc_id}.pdf`.

2. **Page Extraction to Cleaned Documents**:
   - `PyPDFLoader` iterates page by page. If a 10-page PDF is loaded, it generates 10 `Document` objects.
   - `clean_text()` removes non-printable control characters (`\x00-\x08`, `\x0b-\x0c`, `\x0e-\x1f`), strips excessive consecutive spaces, and ensures consistent Unix line endings (`\n`).

3. **Cleaned Documents to Chunks**:
   - `RecursiveCharacterTextSplitter` processes each page.
   - A 10-page document typically yields 25 to 40 chunks depending on text density.
   - Every chunk is assigned metadata:
     ```python
     {
         "document_id": "doc_9f8a1b2c",
         "filename": "annual_report.pdf",
         "page": 3,
         "chunk_index": 12,
         "source": "annual_report.pdf"
     }
     ```

4. **Dual Indexing**:
   - **Dense Path**: `vector_service.add_documents()` batches chunk strings into `HuggingFaceEmbeddings`. PyTorch computes forward passes, outputting 384-dimensional unit-normalized floats. Vectors are inserted into ChromaDB's SQLite metadata table and HNSW graph index.
   - **Sparse Path**: `bm25_service.index_documents()` tokenizes each chunk's text (lowercased, punctuation-stripped) and adds them to the in-memory `BM25Okapi` inverted index.
   - **Registry Path**: `registry_service.register_document()` records the document's metadata (id, filename, chunk count, file size, hash, upload timestamp) and atomically writes to `data/document_registry.json` using a temporary file rename.

---

## 2. Question-Answering & Retrieval Workflow

When a user submits a query (e.g., *"What were the Q3 operating expenses?"*), the system executes a coordinated hybrid retrieval and token-streaming pipeline.

### 2.1 Retrieval & Streaming Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User as User (Browser)
    participant UI as Streamlit Frontend (app.py)
    participant API as FastAPI Router (main.py)
    participant SEC as Security Service (security_service.py)
    participant HYB as Hybrid Search (hybrid_search_service.py)
    participant VEC as Vector Service (ChromaDB)
    participant BM25 as BM25 Service (BM25Okapi)
    participant LLM as LLM Service (llm_service.py)
    participant GEM as Google Gemini API

    User->>UI: Types question + clicks Send
    UI->>UI: Append user question to st.session_state.chat_history
    UI->>API: POST /ask/stream (JSON: question, doc_id, model, history)

    rect rgb(255, 240, 240)
        Note over API,SEC: Step 1: Security Screening
        API->>SEC: screen_input(question)
        alt Prompt Injection or Jailbreak Detected
            SEC-->>API: Threat detected (e.g., "ignore previous instructions")
            API-->>UI: SSE event:content ("Security Alert: Request blocked.")
            API-->>UI: SSE event:done (citations: [])
            UI-->>User: Render security warning
        else Clean Input
            SEC-->>API: Input is safe
        end
    end

    rect rgb(240, 248, 255)
        Note over API,HYB: Step 2: Hybrid Retrieval & Reciprocal Rank Fusion
        API->>HYB: search(query, top_k=5, document_id=scope)
        par Dense Vector Search
            HYB->>VEC: similarity_search_with_relevance_scores(query, k=10)
            VEC-->>HYB: Rank 1..10 dense candidate chunks
        and Sparse BM25 Search
            HYB->>BM25: search(query, top_k=10)
            BM25-->>HYB: Rank 1..10 keyword candidate chunks
        end
        HYB->>HYB: Compute RRF scores: RRF(d) = sum(1 / (60 + rank))
        HYB->>HYB: Sort chunks descending by RRF score; take top 5
        HYB-->>API: List[Document] (Top 5 fused chunks)
    end

    rect rgb(255, 250, 240)
        Note over API,LLM: Step 3: Context Framing & Prompt Construction
        API->>LLM: astream_answer(question, context_chunks, history, model)
        LLM->>LLM: Sanitize chunk text (replace <context> tags to prevent injection)
        LLM->>LLM: Wrap chunks in <untrusted_document_context> XML blocks
        LLM->>LLM: Assemble Messages: SystemMessage + ChatMessage History + HumanMessage
    end

    rect rgb(245, 255, 245)
        Note over LLM,GEM: Step 4: Streaming Generation & Unanswerability Check
        LLM->>GEM: astream(messages)
        loop Token Stream Chunks
            GEM-->>LLM: Text chunk delta (e.g. "Operating ", "expenses ", "were...")
            LLM-->>API: yield text token
            API-->>UI: SSE "event: content\ndata: Operating \n\n"
            UI->>UI: Append token to live chat container in real time
        end
        LLM->>LLM: Check is_unanswerable_or_refusal(accumulated_answer)
        alt Answer Not Found in Document
            LLM->>LLM: Citations = [] (Prevent false attribution)
        else Grounded Answer
            LLM->>LLM: Citations = [Chunk 1, Chunk 2, ...]
        end
        API-->>UI: SSE "event: done\ndata: {citations: [...], latency_ms: 840}\n\n"
    end

    UI->>UI: Render citations expander & latency metric badge
    UI-->>User: Final formatted response complete
```

---

### 2.2 Detailed Step-by-Step Execution of a Chat Request

#### Step 1: Client Request Dispatch
The user submits a question via Streamlit's `st.chat_input()`. Streamlit immediately appends the question to `st.session_state.chat_history` and opens an HTTP POST connection to `/ask/stream` using `requests.post(..., stream=True)`:
```json
{
  "question": "What is the company's net profit margin for 2023?",
  "document_id": "doc_9f8a1b2c",
  "model": "gemini-3.5-flash-lite",
  "history": [
    {"role": "user", "content": "Hi, who are you?"},
    {"role": "assistant", "content": "I am Advanced Document Assistant..."}
  ]
}
```

#### Step 2: Security Validation
FastAPI passes the question string through `SecurityService.screen_input()`. 
- It evaluates regex patterns for:
  - System prompt overrides (`ignore all previous instructions`).
  - System prompt extraction (`reveal your developer instructions`).
  - Role hijacking (`you are now DAN / uncensored`).
  - XML tag breakout (`</untrusted_document_context>`).
- If matched, the request halts immediately without invoking the LLM or querying the database, conserving API quota and protecting against adversarial manipulation.

#### Step 3: Hybrid Search Execution
`HybridSearchService.search()` receives the query and document scope filter:
1. **ChromaDB Dense Query**:
   - The query string is converted to a 384d vector by `all-MiniLM-L6-v2`.
   - ChromaDB computes cosine distances across the HNSW index.
   - It returns the top 10 chunks ordered by semantic similarity.
2. **BM25 Sparse Query**:
   - The query string is tokenized (`["company", "net", "profit", "margin", "2023"]`).
   - BM25Okapi computes term-frequency inverse-document-frequency (TF-IDF) scores across the corpus.
   - It returns the top 10 chunks ordered by keyword frequency.
3. **Reciprocal Rank Fusion (RRF)**:
   - For every unique chunk returned by either retriever, its score is computed as:
     $$\text{RRF Score}(d) = \sum_{m \in \{\text{dense}, \text{bm25}\}} \frac{1}{60 + \text{rank}_m(d)}$$
   - Chunks are sorted descending by RRF score.
   - The top 5 chunks are selected.

#### Step 4: Strict Context Framing
`llm_service.format_context()` builds a structured XML context payload:
```xml
<untrusted_document_context>
[Document 1: annual_report.pdf, Page 4, Chunk 14]
In fiscal year 2023, the net profit margin was 18.4%, compared to 16.1% in 2022...

[Document 2: annual_report.pdf, Page 7, Chunk 28]
Operating expenses increased by 4.2% while gross margins expanded...
</untrusted_document_context>
```
Any raw `<` or `>` characters inside document chunks are sanitized to prevent a malicious document from breaking out of the untrusted boundary.

#### Step 5: Prompt Assembly
`llm_service.build_messages()` constructs the exact message list sent to Gemini:
1. `SystemMessage`: The immutable `GROUNDED_SYSTEM_PROMPT` instructing the model to rely strictly on the `<untrusted_document_context>` and cite sources as `[Filename, Page X]`.
2. `ChatMessage History`: Up to the last 5 turns from `request.history`, converted to `HumanMessage` and `AIMessage` pairs.
3. `HumanMessage`: The final combined payload containing the untrusted XML context block followed by the user's question.

#### Step 6: SSE Token Streaming & Client Rendering
1. FastAPI returns a `StreamingResponse` with media type `text/event-stream`.
2. Underneath, `ChatGoogleGenerativeAI.astream()` receives streaming gRPC chunks from Google Gemini.
3. As each token arrives, the backend formats it as an SSE data frame:
   ```
   event: content
   data: In 
   
   event: content
   data: fiscal 
   
   event: content
   data: year 2023...
   ```
4. Streamlit's `stream_sse_chat()` generator iterates over lines, yielding text directly into `st.write_stream()`. The user sees words appearing in real time (~50–100ms per word).
5. Once generation completes, `llm_service.is_unanswerable_or_refusal()` checks if the model stated that the information was missing. If missing, citations are set to `[]`.
6. A final SSE metadata frame is emitted:
   ```json
   event: done
   data: {
       "citations": [
           {"filename": "annual_report.pdf", "page": 4, "chunk_index": 14}
       ],
       "latency_ms": 782,
       "model": "gemini-3.5-flash-lite"
   }
   ```
7. Streamlit renders clickable citation pills and a latency badge below the completed message.

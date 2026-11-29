"""FastAPI application entrypoint for Smart Document Assistant."""

from contextlib import asynccontextmanager
import asyncio
import json
import logging
import uuid
from pathlib import Path
from typing import Any, AsyncGenerator, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.services.config import (
    BACKEND_HOST,
    BACKEND_PORT,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL_NAME,
    GEMINI_MODEL_NAME,
    GOOGLE_API_KEY,
    HYBRID_BM25_K,
    HYBRID_DENSE_K,
    MAX_UPLOAD_SIZE_BYTES,
    RETRIEVAL_FETCH_K,
    RETRIEVAL_K,
    RRF_K,
    UPLOAD_DIR,
    USE_HYBRID_SEARCH,
)
from backend.services.bm25_service import bm25_service
from backend.services.hybrid_search_service import hybrid_search_service
from backend.services.llm_service import llm_service
from backend.services.pdf_service import PDFValidationException, pdf_service
from backend.services.registry_service import registry_service
from backend.services.security_service import security_service
from backend.services.vector_service import vector_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("smart_document_assistant")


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


app = FastAPI(
    title="Smart Document Assistant API",
    description="Multi-PDF RAG Pipeline powered by Google Gemini, HuggingFace embeddings, and ChromaDB",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# Pydantic Request & Response Models
# ---------------------------------------------------------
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


# ---------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------
@app.get("/", summary="API Welcome")
def root_endpoint() -> dict[str, str]:
    """Returns welcome message and API status."""
    return {
        "message": "Welcome to Smart Document Assistant API",
        "status": "online",
        "docs_url": "/docs",
    }


@app.get("/health", summary="Health Check")
def health_check() -> dict[str, Any]:
    """Check API health, active configuration, and registry stats."""
    documents = registry_service.list_documents()
    total_chunks = sum(doc.get("chunk_count", 0) for doc in documents)

    return {
        "status": "healthy",
        "gemini_configured": bool(GOOGLE_API_KEY and GOOGLE_API_KEY.strip()),
        "gemini_model": GEMINI_MODEL_NAME,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "total_documents": len(documents),
        "total_chunks": total_chunks,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "retrieval_k": RETRIEVAL_K,
        "retrieval_fetch_k": RETRIEVAL_FETCH_K,
        "hybrid_search_enabled": USE_HYBRID_SEARCH,
        "hybrid_dense_k": HYBRID_DENSE_K,
        "hybrid_bm25_k": HYBRID_BM25_K,
        "rrf_k": RRF_K,
        "bm25_indexed_chunks": bm25_service.document_count,
    }


@app.post("/upload", response_model=UploadResponse, summary="Upload and Process Multiple PDFs")
async def upload_documents(
    files: list[UploadFile] = File(..., description="Multiple PDF documents to ingest"),
) -> UploadResponse:
    """
    Accept multiple PDF files:
    1. Validates extension, magic bytes, and size (<= 20MB).
    2. Detects duplicates via SHA-256.
    3. Saves PDF, extracts text, splits into chunks.
    4. Generates embeddings & stores into ChromaDB.
    5. Generates suggested questions via Gemini.
    6. Registers document in persistent JSON registry.
    """
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files were provided in the upload request.",
        )

    uploaded_records: list[UploadResultItem] = []
    duplicate_filenames: list[str] = []
    error_messages: list[str] = []

    for file in files:
        filename = file.filename or "unknown.pdf"
        saved_file_path: Optional[Path] = None
        try:
            content = await file.read()

            # 1. Validation
            try:
                pdf_service.validate_file(
                    filename=filename,
                    content=content,
                    max_size=MAX_UPLOAD_SIZE_BYTES,
                )
            except PDFValidationException as ve:
                logger.warning(f"Validation failed for {filename}: {ve}")
                error_messages.append(f"{filename}: {str(ve)}")
                continue

            # 2. Duplicate Detection
            file_hash = pdf_service.compute_sha256(content)
            existing = registry_service.find_by_hash(file_hash)
            if existing:
                logger.info(
                    f"Duplicate detected: {filename} matches existing document {existing.get('filename')}"
                )
                duplicate_filenames.append(f"{filename} (duplicate of {existing.get('filename')})")
                continue

            # 3. Save PDF to disk
            document_id = uuid.uuid4().hex
            # Clean safe filename
            safe_name = Path(filename).name.replace(" ", "_")
            saved_filename = f"{document_id}_{safe_name}"
            saved_file_path = UPLOAD_DIR / saved_filename
            with open(saved_file_path, "wb") as f:
                f.write(content)

            # 4. Extract text & split chunks
            chunks, total_pages = pdf_service.load_and_split_pdf(
                file_path=saved_file_path,
                document_id=document_id,
                filename=filename,
            )

            if not chunks:
                logger.warning(f"No textual chunks could be extracted from {filename}")
                error_messages.append(f"{filename}: No extractable text found in PDF.")
                saved_file_path.unlink(missing_ok=True)
                continue

            # 5. Embed & store in ChromaDB and sync BM25 index
            vector_service.add_documents(chunks)
            bm25_service.add_documents(chunks)

            # 6. Generate Suggested Questions
            sample_text = pdf_service.extract_sample_text(chunks)
            suggested_questions: list[str] = []
            try:
                suggested_questions = llm_service.generate_suggested_questions(
                    pdf_sample_text=sample_text,
                    filename=filename,
                )
            except Exception as e:
                logger.warning(f"Could not generate suggested questions for {filename}: {e}")
                suggested_questions = [
                    f"What is the main topic covered in {filename}?",
                    f"What are the key takeaways from {filename}?",
                ]

            # 7. Register Document
            record = registry_service.add_document(
                document_id=document_id,
                filename=filename,
                file_hash=file_hash,
                file_size=len(content),
                chunk_count=len(chunks),
                page_count=total_pages,
                suggested_questions=suggested_questions,
            )

            uploaded_records.append(
                UploadResultItem(
                    document_id=document_id,
                    filename=filename,
                    chunk_count=len(chunks),
                    page_count=total_pages,
                    suggested_questions=suggested_questions,
                )
            )

        except Exception as e:
            logger.error(f"Failed to process file {filename}: {e}", exc_info=True)
            error_messages.append(f"{filename}: Processing error - {str(e)}")
            if saved_file_path and saved_file_path.exists():
                saved_file_path.unlink(missing_ok=True)

    summary_msg = f"Processed {len(uploaded_records)} file(s) successfully."
    if duplicate_filenames:
        summary_msg += f" {len(duplicate_filenames)} duplicate(s) skipped."
    if error_messages:
        summary_msg += f" {len(error_messages)} file(s) encountered errors."

    return UploadResponse(
        message=summary_msg,
        uploaded=uploaded_records,
        duplicates=duplicate_filenames,
        errors=error_messages,
    )


@app.get("/documents", response_model=DocumentListResponse, summary="List All Uploaded Documents")
def list_documents() -> DocumentListResponse:
    """Return metadata of all processed documents currently registered in the system."""
    docs = registry_service.list_documents()
    items = [
        DocumentItem(
            document_id=d["document_id"],
            filename=d["filename"],
            file_hash=d.get("file_hash", ""),
            file_size=d.get("file_size", 0),
            chunk_count=d.get("chunk_count", 0),
            page_count=d.get("page_count", 0),
            upload_timestamp=d.get("upload_timestamp", ""),
            suggested_questions=d.get("suggested_questions", []),
        )
        for d in docs
    ]
    return DocumentListResponse(documents=items, total_documents=len(items))


@app.delete("/documents/{document_id}", summary="Delete Document and Associated Vectors")
def delete_document(document_id: str) -> dict[str, Any]:
    """
    Delete a document:
    1. Removes all vectors matching document_id from ChromaDB.
    2. Removes the document record from the JSON registry.
    3. Deletes the physical PDF file from the upload directory.
    """
    doc = registry_service.get_document(document_id)
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{document_id}' was not found in registry.",
        )

    filename = doc.get("filename", "")

    # 1. Delete vectors and BM25 index chunks
    try:
        vector_service.delete_by_document_id(document_id)
    except Exception as e:
        logger.error(f"Error removing vectors for document {document_id}: {e}")

    try:
        bm25_service.delete_by_document_id(document_id)
    except Exception as e:
        logger.error(f"Error removing BM25 chunks for document {document_id}: {e}")

    # 2. Delete registry record
    registry_service.delete_document(document_id)

    # 3. Delete physical file
    deleted_files = 0
    for p in UPLOAD_DIR.glob(f"{document_id}_*"):
        try:
            p.unlink(missing_ok=True)
            deleted_files += 1
        except Exception as e:
            logger.warning(f"Could not delete file {p}: {e}")

    return {
        "status": "success",
        "message": f"Document '{filename}' and all associated vectors and files were deleted.",
        "document_id": document_id,
        "files_removed": deleted_files,
    }


@app.post("/ask", response_model=AskResponse, summary="Grounded Question Answering")
def ask_question(request: AskRequest) -> AskResponse:
    """
    Perform synchronous grounded RAG:
    1. Screens user input for prompt injection and system prompt extraction attacks.
    2. Performs hybrid retrieval (dense semantic + BM25 keyword fused via RRF).
    3. Prompts Gemini to answer grounded solely in the retrieved context within secure boundaries.
    4. Formats and returns answer with page citations.
    """
    query = request.question.strip()
    if not query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question string cannot be empty.",
        )

    # 1. Prompt Injection & Security Screening
    scan_result = security_service.screen_user_input(query)
    if not scan_result.is_safe:
        logger.warning(
            f"Blocked query due to security violation ({scan_result.risk_category}): {scan_result.reason}"
        )
        return AskResponse(
            question=query,
            answer=security_service.get_security_refusal_message(),
            citations=[],
        )

    # 2. Check if there are any documents in the registry
    registered_docs = registry_service.list_documents()
    if not registered_docs:
        return AskResponse(
            question=query,
            answer="No documents are currently available in the system. Please upload at least one PDF file first.",
            citations=[],
        )

    # Contextual retrieval expansion for follow-up questions
    search_query = query
    if request.history:
        prev_user_queries = [
            turn["content"]
            for turn in request.history
            if turn.get("role") == "user" and turn.get("content")
        ]
        if prev_user_queries:
            last_q = prev_user_queries[-1].strip()
            import re
            pronouns = {"he", "him", "his", "she", "her", "it", "its", "they", "them", "their", "this", "that", "these", "those"}
            tokens = set(re.findall(r"\w+", query.lower()))
            if len(tokens) <= 4 or bool(tokens & pronouns):
                search_query = f"{last_q} {query}"

    # 3. Hybrid Retrieval (Dense Vector + Sparse BM25 via RRF)
    if USE_HYBRID_SEARCH and bm25_service.document_count > 0:
        retrieved_chunks = hybrid_search_service.search(
            query=search_query,
            k=RETRIEVAL_K,
            dense_k=HYBRID_DENSE_K,
            bm25_k=HYBRID_BM25_K,
            rrf_k=RRF_K,
            document_id=request.document_id,
        )
    else:
        # Fallback to MMR vector search if BM25 is not populated or disabled
        retrieved_chunks = vector_service.retrieve_mmr(
            query=search_query,
            k=RETRIEVAL_K,
            fetch_k=RETRIEVAL_FETCH_K,
            document_id=request.document_id,
        )

    if not retrieved_chunks:
        return AskResponse(
            question=query,
            answer="Based on the provided documents, I could not find information to answer your question.",
            citations=[],
        )

    # 4. Grounded LLM Answer Generation
    result = llm_service.generate_answer(
        question=query,
        context_docs=retrieved_chunks,
        model_name=request.model,
        history=request.history,
    )
    citations_data = [
        Citation(filename=c["filename"], pages=c["pages"])
        for c in result.get("citations", [])
    ]

    return AskResponse(
        question=query,
        answer=result.get("answer", ""),
        citations=citations_data,
    )


@app.post("/ask/stream", summary="Streaming Grounded QA via Server-Sent Events (SSE)")
async def ask_question_stream(request: AskRequest) -> StreamingResponse:
    """
    Perform streaming grounded RAG via SSE:
    1. Screens user input for prompt injection and system prompt extraction attacks.
    2. Performs hybrid retrieval (dense semantic + BM25 keyword fused via RRF).
    3. Streams response tokens from Gemini with untrusted context isolation.
    4. Emits deduplicated citations upon completion.
    """
    query = request.question.strip()
    if not query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question string cannot be empty.",
        )

    # Prompt Injection Screening before initiating stream
    scan_result = security_service.screen_user_input(query)
    if not scan_result.is_safe:
        logger.warning(
            f"Blocked streaming query due to security violation ({scan_result.risk_category}): {scan_result.reason}"
        )
        refusal_msg = security_service.get_security_refusal_message()

        async def refusal_generator() -> AsyncGenerator[str, None]:
            yield f"data: {json.dumps({'type': 'token', 'content': refusal_msg})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'citations': []})}\n\n"

        return StreamingResponse(
            refusal_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    registered_docs = registry_service.list_documents()

    async def event_generator() -> AsyncGenerator[str, None]:
        if not registered_docs:
            payload = json.dumps({
                "type": "token",
                "content": "No documents are currently available in the system. Please upload at least one PDF file first.",
            })
            yield f"data: {payload}\n\n"
            done_payload = json.dumps({"type": "done", "citations": []})
            yield f"data: {done_payload}\n\n"
            return

        # Contextual retrieval expansion for follow-up questions
        search_query = query
        if request.history:
            prev_user_queries = [
                turn["content"]
                for turn in request.history
                if turn.get("role") == "user" and turn.get("content")
            ]
            if prev_user_queries:
                last_q = prev_user_queries[-1].strip()
                import re
                pronouns = {"he", "him", "his", "she", "her", "it", "its", "they", "them", "their", "this", "that", "these", "those"}
                tokens = set(re.findall(r"\w+", query.lower()))
                if len(tokens) <= 4 or bool(tokens & pronouns):
                    search_query = f"{last_q} {query}"

        # Hybrid retrieval (Dense Vector + Sparse BM25 via RRF)
        if USE_HYBRID_SEARCH and bm25_service.document_count > 0:
            retrieved_chunks = hybrid_search_service.search(
                query=search_query,
                k=RETRIEVAL_K,
                dense_k=HYBRID_DENSE_K,
                bm25_k=HYBRID_BM25_K,
                rrf_k=RRF_K,
                document_id=request.document_id,
            )
        else:
            retrieved_chunks = vector_service.retrieve_mmr(
                query=search_query,
                k=RETRIEVAL_K,
                fetch_k=RETRIEVAL_FETCH_K,
                document_id=request.document_id,
            )

        if not retrieved_chunks:
            payload = json.dumps({
                "type": "token",
                "content": "Based on the provided documents, I could not find information to answer your question.",
            })
            yield f"data: {payload}\n\n"
            done_payload = json.dumps({"type": "done", "citations": []})
            yield f"data: {done_payload}\n\n"
            return

        # Extract citations
        citations = llm_service.extract_citations(retrieved_chunks)
        streamed_tokens: list[str] = []

        # Stream tokens from Gemini
        try:
            async for token in llm_service.stream_answer(
                question=query,
                context_docs=retrieved_chunks,
                model_name=request.model,
                history=request.history,
            ):
                streamed_tokens.append(token)
                event_data = json.dumps({"type": "token", "content": token})
                yield f"data: {event_data}\n\n"
        except Exception as e:
            logger.error(f"Error during streaming event generation: {e}")
            err_data = json.dumps({"type": "token", "content": f"\n\n[Streaming Error: {str(e)}]"})
            yield f"data: {err_data}\n\n"

        # Suppress false source citations if the answer states information was not found
        full_streamed_answer = "".join(streamed_tokens)
        if llm_service.is_unanswerable_or_refusal(full_streamed_answer):
            citations = []

        # Final citations and completion event
        completion_data = json.dumps({
            "type": "done",
            "citations": citations,
        })
        yield f"data: {completion_data}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host=BACKEND_HOST, port=BACKEND_PORT, reload=True)
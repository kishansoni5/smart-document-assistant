"""Streamlit Frontend Application for Smart Document Assistant.

Enterprise-style Multi-PDF RAG Pipeline with real-time SSE streaming,
document management, page-level citations, and suggested questions.
"""

import json
import os
from datetime import datetime
from typing import Any, Generator, Optional
import requests
import streamlit as st
from dotenv import load_dotenv

# Load environment configuration
load_dotenv()
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

# Page setup
st.set_page_config(
    page_title="Smart Document Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for polished enterprise look
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .citation-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #3B82F6;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        margin-top: 0.75rem;
        font-size: 0.88rem;
    }
    .citation-title {
        font-weight: 600;
        color: #1E293B;
        margin-bottom: 0.3rem;
    }
    .citation-tag {
        display: inline-block;
        background-color: #EFF6FF;
        color: #1D4ED8;
        padding: 0.15rem 0.55rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 500;
        margin-right: 0.4rem;
        margin-top: 0.2rem;
    }
    .doc-stat-badge {
        background: #F1F5F9;
        padding: 0.25rem 0.5rem;
        border-radius: 4px;
        font-size: 0.8rem;
        color: #475569;
    }
    .stButton button {
        border-radius: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# State Management
# ---------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

if "last_streamed_citations" not in st.session_state:
    st.session_state.last_streamed_citations = []


# ---------------------------------------------------------
# Backend API Helper Functions
# ---------------------------------------------------------
def check_backend_health() -> Optional[dict[str, Any]]:
    """Query health status of the FastAPI backend."""
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=3)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


def fetch_registered_documents() -> list[dict[str, Any]]:
    """Retrieve list of currently registered documents from backend."""
    try:
        resp = requests.get(f"{BACKEND_URL}/documents", timeout=5)
        if resp.status_code == 200:
            return resp.json().get("documents", [])
    except requests.exceptions.ConnectionError:
        # Backend is still warming up or offline; avoid noisy raw tracebacks
        return []
    except Exception as e:
        st.warning(f"Unable to retrieve document list: {e}")
    return []


def upload_pdf_files(uploaded_files: list[Any]) -> Optional[dict[str, Any]]:
    """Upload multiple PDF files to the FastAPI backend."""
    files_payload = []
    for f in uploaded_files:
        files_payload.append(
            ("files", (f.name, f.getvalue(), "application/pdf"))
        )

    try:
        resp = requests.post(
            f"{BACKEND_URL}/upload",
            files=files_payload,
            timeout=180,
        )
        if resp.status_code == 200:
            return resp.json()
        else:
            try:
                err_detail = resp.json().get("detail", resp.text)
            except Exception:
                err_detail = resp.text
            st.error(f"Upload failed (HTTP {resp.status_code}): {err_detail}")
    except Exception as e:
        st.error(f"Error connecting to backend during upload: {e}")
    return None


def delete_document_api(document_id: str) -> bool:
    """Send document deletion request to backend."""
    try:
        resp = requests.delete(f"{BACKEND_URL}/documents/{document_id}", timeout=15)
        if resp.status_code == 200:
            return True
        else:
            st.error(f"Failed to delete document: {resp.text}")
    except Exception as e:
        st.error(f"Error calling delete API: {e}")
    return False


def stream_sse_chat(
    prompt: str,
    model: Optional[str] = None,
    document_id: Optional[str] = None,
    history: Optional[list[dict[str, Any]]] = None,
) -> Generator[str, None, None]:
    """
    Stream answer tokens from the FastAPI SSE endpoint.
    Extracts trailing citations upon completion.
    """
    st.session_state.last_streamed_citations = []
    payload: dict[str, Any] = {"question": prompt}
    if model:
        payload["model"] = model
    if document_id:
        payload["document_id"] = document_id
    if history:
        # Pass sanitized turns (role, content) for multi-turn context
        payload["history"] = [
            {"role": m["role"], "content": m["content"]}
            for m in history
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]
    try:
        with requests.post(
            f"{BACKEND_URL}/ask/stream",
            json=payload,
            stream=True,
            timeout=120,
        ) as response:
            if response.status_code != 200:
                try:
                    err_json = response.json()
                    yield f"⚠️ Backend error: {err_json.get('detail', response.text)}"
                except Exception:
                    yield f"⚠️ Backend error (HTTP {response.status_code}): {response.text}"
                return

            citations_captured: list[dict[str, Any]] = []

            for line in response.iter_lines():
                if not line:
                    continue
                line_str = line.decode("utf-8") if isinstance(line, bytes) else line
                if line_str.startswith("data: "):
                    raw_data = line_str[6:].strip()
                    try:
                        event = json.loads(raw_data)
                        ev_type = event.get("type")
                        if ev_type == "token":
                            yield event.get("content", "")
                        elif ev_type == "done":
                            citations_captured = event.get("citations", [])
                    except json.JSONDecodeError:
                        continue

            st.session_state.last_streamed_citations = citations_captured

    except requests.exceptions.ConnectionError:
        yield "❌ Unable to connect to backend server. Please verify FastAPI is running at " + BACKEND_URL
    except Exception as e:
        yield f"❌ An unexpected error occurred: {str(e)}"


# ---------------------------------------------------------
# Sidebar Component
# ---------------------------------------------------------
with st.sidebar:
    st.title("📚 Assistant Controls")

    # Backend Connection Status Check
    health_info = check_backend_health()
    if health_info:
        st.success("🟢 Backend Connected", icon="✅")
        if not health_info.get("gemini_configured", False):
            st.warning("⚠️ GOOGLE_API_KEY is not configured in backend .env file!")
        docs = fetch_registered_documents()
    else:
        docs = []
        st.error(f"🔴 Backend Offline\nCannot reach `{BACKEND_URL}`", icon="⚠️")
        st.caption("If the server just started, the local embedding model takes ~5-10s to warm up.")
        if st.button("🔄 Check Connection", use_container_width=True):
            st.rerun()

    # Model / Speed selector
    st.markdown("**⚡ Model & Response Speed**")
    selected_model = st.selectbox(
        "Active LLM",
        options=["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash"],
        format_func=lambda m: (
            "⚡ gemini-3.5-flash-lite (Ultra Fast ~1s)"
            if "lite" in m
            else ("🧠 gemini-3.5-flash (Balanced ~5s)" if "3.5" in m else "🔬 gemini-2.5-flash (Deep Reasoning)")
        ),
        index=0,
        label_visibility="collapsed",
        help="gemini-3.5-flash-lite delivers ~1s responses. gemini-3.5-flash provides balanced reasoning.",
    )

    # Search Scope filter
    st.markdown("**🎯 Retrieval Scope**")
    scope_options = {"all": "🌐 All Documents (Global Search)"}
    if docs:
        for d in docs:
            scope_options[d["document_id"]] = f"📄 {d['filename']}"
    selected_scope = st.selectbox(
        "Search Scope",
        options=list(scope_options.keys()),
        format_func=lambda k: scope_options[k],
        index=0,
        label_visibility="collapsed",
        help="Search across all uploaded documents or restrict retrieval to a single PDF.",
    )
    selected_doc_id = None if selected_scope == "all" else selected_scope

    st.divider()

    # 1. Multi-PDF File Uploader
    st.subheader("📤 Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose PDF files (max 20 MB each)",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or multiple PDF documents. Duplicates will be detected automatically.",
    )

    if uploaded_files:
        if st.button("🚀 Process & Index PDFs", use_container_width=True, type="primary"):
            with st.spinner(f"Ingesting {len(uploaded_files)} PDF(s)..."):
                result = upload_pdf_files(uploaded_files)
                if result:
                    st.success(result.get("message", "Processed successfully!"))
                    if result.get("duplicates"):
                        st.info("Duplicates detected: " + ", ".join(result["duplicates"]))
                    if result.get("errors"):
                        st.warning("Errors encountered:\n- " + "\n- ".join(result["errors"]))
                    st.rerun()

    st.divider()

    # 2. Document Registry & Management
    st.subheader("📑 Document Library")

    if not docs:
        st.info("No documents uploaded yet.")
    else:
        st.caption(f"Total Documents: **{len(docs)}**")
        for doc in docs:
            doc_id = doc["document_id"]
            filename = doc["filename"]
            chunks = doc.get("chunk_count", 0)
            pages = doc.get("page_count", 0)

            with st.expander(f"📄 {filename}", expanded=False):
                st.write(f"**Pages:** {pages} | **Chunks:** {chunks}")
                size_kb = doc.get("file_size", 0) / 1024
                st.write(f"**Size:** {size_kb:.1f} KB")
                upload_time = doc.get("upload_timestamp", "")
                if upload_time:
                    try:
                        dt = datetime.fromisoformat(upload_time)
                        st.caption(f"Uploaded: {dt.strftime('%b %d, %Y %H:%M')}")
                    except Exception:
                        pass

                if st.button(f"🗑️ Delete", key=f"del_{doc_id}", use_container_width=True):
                    with st.spinner("Deleting document and vector records..."):
                        if delete_document_api(doc_id):
                            st.success(f"Deleted {filename}")
                            st.rerun()

    st.divider()

    # 3. Suggested Questions Section
    st.subheader("💡 Suggested Questions")
    # Collect suggested questions across all documents
    suggested_pool: list[str] = []
    for d in docs:
        for q in d.get("suggested_questions", []):
            if q not in suggested_pool:
                suggested_pool.append(q)

    if suggested_pool:
        st.caption("Click any question to ask it immediately:")
        for idx, sq in enumerate(suggested_pool[:6]):
            if st.button(f"👉 {sq}", key=f"sq_{idx}", use_container_width=True):
                st.session_state.pending_question = sq
                st.rerun()
    else:
        st.caption("Upload documents to generate suggested questions.")

    st.divider()
    if st.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_streamed_citations = []
        st.rerun()


# ---------------------------------------------------------
# Main Chat Interface
# ---------------------------------------------------------
st.markdown('<div class="main-header">Smart Document Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Multi-PDF Grounded Question Answering with Gemini 2.5 Flash & Exact Page Citations</div>',
    unsafe_allow_html=True,
)

# Empty state banner if no documents uploaded
if not docs:
    st.info(
        "👋 Welcome! To begin, upload one or more PDF files using the sidebar on the left. "
        "The assistant will automatically extract text, generate vector embeddings, and allow you to ask questions with precise page-level citations.",
        icon="ℹ️",
    )

# Display existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        citations = msg.get("citations", [])
        if citations:
            st.markdown(
                '<div class="citation-card"><div class="citation-title">📌 Source Citations:</div>',
                unsafe_allow_html=True,
            )
            citation_html_parts = []
            for c in citations:
                fn = c.get("filename", "Unknown Document")
                pages = c.get("pages", [])
                pages_str = ", ".join(f"Page {p}" for p in pages) if pages else "N/A"
                citation_html_parts.append(
                    f'<span class="citation-tag">📄 <b>{fn}</b> ({pages_str})</span>'
                )
            st.markdown("".join(citation_html_parts) + "</div>", unsafe_allow_html=True)

# Determine user prompt (either from chat input or clicked suggested question)
user_prompt: Optional[str] = None
chat_input_val = st.chat_input("Ask a question about your uploaded documents...")

if chat_input_val:
    user_prompt = chat_input_val.strip()
elif st.session_state.pending_question:
    user_prompt = st.session_state.pending_question
    st.session_state.pending_question = None

# Process question if submitted
if user_prompt:
    # 1. Append user message to history
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # 2. Stream assistant answer
    with st.chat_message("assistant"):
        prior_history = st.session_state.messages[:-1] if len(st.session_state.messages) > 1 else []
        response_generator = stream_sse_chat(
            user_prompt,
            model=selected_model,
            document_id=selected_doc_id,
            history=prior_history,
        )
        full_answer = st.write_stream(response_generator)
        captured_citations = st.session_state.last_streamed_citations

        # Display citations if any were returned
        if captured_citations:
            st.markdown(
                '<div class="citation-card"><div class="citation-title">📌 Source Citations:</div>',
                unsafe_allow_html=True,
            )
            citation_html_parts = []
            for c in captured_citations:
                fn = c.get("filename", "Unknown Document")
                pages = c.get("pages", [])
                pages_str = ", ".join(f"Page {p}" for p in pages) if pages else "N/A"
                citation_html_parts.append(
                    f'<span class="citation-tag">📄 <b>{fn}</b> ({pages_str})</span>'
                )
            st.markdown("".join(citation_html_parts) + "</div>", unsafe_allow_html=True)

    # 3. Save assistant message and citations to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": full_answer,
        "citations": captured_citations,
    })

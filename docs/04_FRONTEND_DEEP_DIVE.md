# Part 4: Frontend Deep Dive & Architectural Bridge

## 1. Frontend Technology Stack Overview

In this project, the frontend is built using **Streamlit** ([`frontend/app.py`](file:///d:/LearnAI/smart-document-assistant/frontend/app.py)), a high-productivity Python framework for data science and AI applications. 

### Why Streamlit Instead of React?
1. **Unified Python Ecosystem**: The entire application (FastAPI backend, PyTorch embeddings, ChromaDB, LangChain, and Streamlit UI) runs on Python 3.11 without needing Node.js, npm, Webpack, or Babel.
2. **Native Chat UI Primitives**: Streamlit provides built-in, polished conversational components:
   - `st.chat_message("user")` / `st.chat_message("assistant")`
   - `st.chat_input("Ask a question...")`
   - `st.write_stream(generator)` for live streaming text rendering.
3. **Zero State Boilerplate**: State is preserved across user interactions via `st.session_state`.

---

## 2. The Conceptual Bridge: Streamlit vs. React

If you have a background in **React and JavaScript**, here is how Streamlit concepts directly map to React concepts:

| Concept | Streamlit Implementation (`app.py`) | Equivalent React Concept |
| :--- | :--- | :--- |
| **State Management** | `st.session_state.messages = []` | `const [messages, setMessages] = useState([])` |
| **Component Re-rendering** | The entire Python script runs top-to-bottom on any user click or input. | React re-evaluates the component function when state or props change via the Virtual DOM. |
| **Input Binding** | `chat_val = st.chat_input(...)` | Controlled input: `<input value={text} onChange={(e) => setText(e.target.value)} />` |
| **Side Effects / Startup** | Script top-level initialization | `useEffect(() => { checkHealth(); }, [])` |
| **SSE Streaming** | Python generator yielding tokens; rendered with `st.write_stream()` | `fetch(url, {method: 'POST'}).then(res => res.body.getReader())` reading chunks with `TextDecoder`. |
| **UI Components** | `st.sidebar`, `st.expander()`, `st.button()` | Reusable JSX components: `<Sidebar>`, `<Accordion>`, `<Button>` |
| **Styling** | `st.markdown('<style>...</style>', unsafe_allow_html=True)` | CSS Modules, Tailwind CSS, or Styled Components |

---

## 3. UI Layout & Component Architecture

The interface is divided into two primary visual zones:

```mermaid
flowchart LR
    subgraph Browser_Window ["Browser Window (:8501)"]
        subgraph Sidebar ["Sidebar Controls (Left Pane)"]
            Health["Backend Health Monitor"]
            ModelSelect["Model Selector (Flash-Lite / Flash / 2.5)"]
            ScopeSelect["Retrieval Scope Filter (All vs Single PDF)"]
            Uploader["Multi-PDF File Uploader"]
            DocLibrary["Document Library (Expander & Delete Buttons)"]
            Suggestions["Suggested Questions (Clickable Pills)"]
            ClearBtn["Clear Chat History Button"]
        end

        subgraph Main_Pane ["Main Conversation Pane (Right Pane)"]
            Header["Header & App Subtitle"]
            Welcome["Empty State Welcome Banner"]
            History["Chat History Stream (User & Assistant Balloons)"]
            Citations["Source Citations Badges Card"]
            ChatInput["Fixed Bottom Chat Input Bar"]
        end
    end
```

---

## 4. State Management (`st.session_state`)

Streamlit reruns the script whenever a user interacts with a widget. To preserve data across these reruns, `frontend/app.py` initializes three persistent state variables:

```python
# 1. Chat conversation history
if "messages" not in st.session_state:
    st.session_state.messages = []

# 2. Holds a suggested question clicked from the sidebar
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# 3. Stores citations returned in the final SSE event
if "last_streamed_citations" not in st.session_state:
    st.session_state.last_streamed_citations = []
```

### Data Structure of `st.session_state.messages`:
```json
[
  {
    "role": "user",
    "content": "What is Kishan Soni's phone number?"
  },
  {
    "role": "assistant",
    "content": "Based on the provided documents, Kishan Soni's contact phone number is +91-9023659916.",
    "citations": [
      {
        "filename": "Kishan Soni - Backend Developer Resume.pdf",
        "pages": [1]
      }
    ]
  }
]
```

---

## 5. API Client & SSE Stream Consumer

The frontend interacts with the FastAPI backend through helper functions using the `requests` library:

### 1. Backend Health Check
```python
def check_backend_health() -> Optional[dict[str, Any]]:
    """Query health status of the FastAPI backend."""
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=3)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None
```
- **Error Handling**: Times out after 3 seconds. Returns `None` if the backend is offline or warming up. The sidebar renders a warning and a **🔄 Check Connection** button instead of throwing raw connection errors.

### 2. Document Fetching
```python
def fetch_registered_documents() -> list[dict[str, Any]]:
    """Retrieve list of currently registered documents from backend."""
    try:
        resp = requests.get(f"{BACKEND_URL}/documents", timeout=5)
        if resp.status_code == 200:
            return resp.json().get("documents", [])
    except requests.exceptions.ConnectionError:
        # Backend is offline or warming up; suppress noisy tracebacks
        return []
    except Exception as e:
        st.warning(f"Unable to retrieve document list: {e}")
    return []
```

### 3. Server-Sent Events (SSE) Streaming Generator
This is the core streaming bridge between FastAPI and the user interface:

```python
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
```

### How the Generator Works with `st.write_stream`:
1. `requests.post(..., stream=True)` opens an HTTP connection and leaves it open.
2. `response.iter_lines()` reads lines as they arrive over the wire from FastAPI.
3. When `data: {"type": "token", "content": "..."}` arrives, the generator `yields` the text token.
4. Streamlit's `st.write_stream(response_generator)` consumes each yielded token and renders it on screen character-by-character with a typewriter effect.
5. When `data: {"type": "done", "citations": [...]}` arrives, citations are saved in `st.session_state.last_streamed_citations`.

---

## 6. How to Explain This in a React Interview

If an interviewer asks: *"How would you architect this frontend in React?"*, you can explain:

1. **Architecture**:
   - Create a Next.js or Vite React app with a two-column layout (`<Sidebar />` and `<ChatWindow />`).
2. **State Management**:
   - Use `useState` for `messages`, `selectedModel`, `selectedDocId`, and `isStreaming`.
3. **SSE Consumption via Fetch API**:
   ```javascript
   const response = await fetch("http://127.0.0.1:8000/ask/stream", {
     method: "POST",
     headers: { "Content-Type": "application/json" },
     body: JSON.stringify({ question, model, document_id, history }),
   });

   const reader = response.body.getReader();
   const decoder = new TextDecoder("utf-8");
   let buffer = "";

   while (true) {
     const { value, done } = await reader.read();
     if (done) break;
     buffer += decoder.decode(value, { stream: true });
     const lines = buffer.split("\n\n");
     buffer = lines.pop(); // Keep partial trailing line

     for (const line of lines) {
       if (line.startsWith("data: ")) {
         const event = JSON.parse(line.slice(6));
         if (event.type === "token") {
           setMessages(prev => updateLastMessage(prev, event.content));
         } else if (event.type === "done") {
           setCitations(event.citations);
         }
       }
     }
   }
   ```
4. **Why Streamlit was used here**: For rapid GenAI RAG validation, Streamlit delivers complete chat streaming, file uploading, and state management in a single clean Python file without maintaining an external Node.js build system.

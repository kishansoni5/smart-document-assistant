# AI & RAG Engineering Glossary — Advanced Document Assistant

This glossary provides clear, precise, and beginner-to-advanced definitions for the core Artificial Intelligence, Natural Language Processing, Information Retrieval, and Software Engineering terms used throughout the **Advanced Document Assistant** codebase and documentation.

---

### Approximate Nearest Neighbor (ANN)
An algorithmic approach to finding vectors in high-dimensional space that are close to a given query vector without exhaustively calculating distances to every single vector in the database ($O(N)$). ANN algorithms (such as HNSW or IVF) sacrifice a tiny amount of mathematical precision ($<1\%$) in exchange for massive orders-of-magnitude speedups ($O(\log N)$).

### ASGI (Asynchronous Server Gateway Interface)
The modern Python standard for asynchronous web servers and applications (superseding the synchronous WSGI standard). ASGI allows FastAPI to handle thousands of concurrent, long-lived network connections—such as streaming HTTP Server-Sent Events (SSE) and asynchronous database calls—using an event loop without blocking CPU threads.

### BM25 (Best Matching 25 / Okapi BM25)
A ranking function used in Information Retrieval that scores the relevance of matching documents to a keyword query. It improves upon classic TF-IDF by incorporating two non-linear adjustments: **term frequency saturation** (preventing keyword-stuffed documents from receiving disproportionate scores) and **document length normalization** (penalizing excessively long documents so short, focused passages rank fairly).

### ChatMessage (System, Human, AI)
The standardized schema used by conversational LLM APIs to differentiate participants in a dialogue:
- **SystemMessage**: Instructions, persona guidelines, and safety constraints defined by the system developer.
- **HumanMessage**: Prompts, instructions, and questions submitted by the end user.
- **AIMessage**: Responses, reasoning tokens, and structured outputs emitted by the language model.

### ChromaDB
An open-source, lightweight embedded vector database written in Python, Rust, and C++. It stores document metadata and raw text in SQLite and indexes vector embeddings using `hnswlib`. In this project, it runs in embedded persistent mode under `data/chroma_db/`.

### Chunk / Chunking
The process of dividing a long, continuous document (such as a 50-page PDF) into smaller, semantically coherent passages. Chunking is necessary because embedding models and LLM attention windows have finite token capacities, and smaller passages produce more focused semantic vector representations.

### Chunk Overlap
A sliding-window technique where adjacent chunks share a specified number of characters or tokens (e.g., a 1500-character chunk with a 300-character overlap). Overlap ensures that important semantic relationships, clauses, or sentences that cross artificial chunk cutoffs are preserved intact in at least one chunk.

### Cosine Similarity
A mathematical metric that calculates the cosine of the angle between two non-zero vectors in an inner product space:
$$\text{CosineSimilarity}(\vec{u}, \vec{v}) = \frac{\vec{u} \cdot \vec{v}}{\|\vec{u}\| \|\vec{v}\|}$$
Scores range from $-1.0$ (opposite directions) to $+1.0$ (identical direction). For text embeddings, values typically range from $0.0$ to $1.0$.

### Cross-Encoder (Re-Ranker)
A type of neural network model (like Cohere Rerank or BGE-Reranker) that takes a query and a document chunk *together* as a single concatenated input and computes a deep cross-attention relevance score. Unlike Bi-Encoders (which embed queries and documents separately), Cross-Encoders capture nuanced semantic interactions between words, making them ideal for re-ranking candidate chunks at the cost of higher latency.

### Dense Retrieval
A search paradigm that maps both the user query and database documents into dense continuous vector spaces using deep neural networks (e.g., `all-MiniLM-L6-v2`). Matches are found by geometric proximity (cosine distance), allowing the system to retrieve passages that share conceptual meaning even if they use entirely different vocabularies or synonyms.

### Document Object
In LangChain, a standardized container class (`langchain_core.documents.Document`) with two primary attributes: `page_content` (a string holding the passage's text) and `metadata` (a key-value dictionary holding provenance attributes like `filename`, `page`, `chunk_index`, and `document_id`).

### Dot Product
An algebraic operation that takes two equal-length sequences of numbers and returns a single number by multiplying corresponding entries and summing the results:
$$\vec{u} \cdot \vec{v} = \sum_{i=1}^n u_i v_i$$
When vector embeddings are normalized to unit length ($L_2\text{-norm} = 1.0$), their dot product is mathematically identical to their cosine similarity.

### Dual Encoder (Bi-Encoder)
An embedding model architecture where the query and document passages are passed through neural network encoders independently to produce separate vector representations. This allows all document vectors to be pre-computed and indexed offline, enabling sub-millisecond similarity search at query time.

### Embeddings / Embedding Model
A machine learning model (e.g., `sentence-transformers/all-MiniLM-L6-v2`) that transforms textual strings into a fixed-length array of floating-point numbers (vectors). The model is trained so that texts with similar meanings are mapped to vectors that are geometrically close in vector space.

### FastAPI
A modern, high-performance web framework for building APIs with Python 3.8+ based on standard Python type hints, Starlette (for async web capabilities), and Pydantic (for fast data validation and serialization).

### Grounding
The engineering practice of constraining an LLM's response generation strictly to verified factual source documents supplied in its prompt context. Grounding eliminates hallucinations by requiring the model to act as an objective synthesizer of the provided text and cite its sources.

### Hallucination
An error mode where a Large Language Model generates text that sounds authoritative, fluent, and convincing, but is factually inaccurate, unsupported by evidence, or entirely fabricated.

### Hierarchical Navigable Small World (HNSW)
A multi-layer graph-based indexing algorithm used by vector databases for Approximate Nearest Neighbor (ANN) search. It constructs a hierarchy of geometric graphs where upper layers feature long-range connections for fast coarse navigation, and lower layers feature dense connections for fine-grained local search, delivering $O(\log N)$ search latency.

### Hybrid Search
A search architecture that executes both **Dense Semantic Retrieval** (vector cosine similarity) and **Sparse Keyword Retrieval** (BM25) simultaneously, merging their candidate sets using a fusion algorithm. Hybrid search achieves superior recall because it handles both conceptual synonyms and exact alphanumeric strings (like part numbers or dates).

### Indirect Prompt Injection
A security vulnerability where an attacker embeds malicious instructions inside an external document (such as an uploaded PDF, resume, or invoice). When the RAG pipeline retrieves that document chunk and injects it into the LLM context, the LLM may follow the document's instructions instead of the system prompt.

### Inverted Index
A database data structure that maps every unique word/token to a list of document IDs and positions where that word occurs (the "postings list"). Inverted indices are the foundational data structure powering keyword search engines like BM25, Lucene, and Elasticsearch.

### LangChain
An open-source orchestration framework for building applications powered by LLMs. It provides standardized abstractions for document loaders, text splitters, embedding models, vector stores, prompt templates, and chat interfaces.

### Latency (TTFT - Time To First Token)
In streaming LLM applications, Time To First Token measures the elapsed duration from when a user clicks "Send" to when the very first character of the generated response is rendered on their screen. TTFT is the most critical metric for perceived conversational responsiveness.

### Lifespan (FastAPI)
A context manager pattern in FastAPI (`@asynccontextmanager async def lifespan(app)`) that defines setup logic executed before the server starts accepting network requests (e.g., pre-loading embedding models into memory) and teardown logic executed during graceful shutdown.

### Maximal Marginal Relevance (MMR)
A retrieval diversification algorithm that seeks to maximize relevance to the user's query while simultaneously minimizing redundancy with already selected chunks:
$$\text{MMR} = \arg\max_{d_i \in R \setminus S} \left[ \lambda \cdot \text{Sim}(d_i, q) - (1 - \lambda) \cdot \max_{d_j \in S} \text{Sim}(d_i, d_j) \right]$$

### Mean Reciprocal Rank (MRR)
An information retrieval evaluation metric that measures the quality of a ranking algorithm across multiple queries by averaging the reciprocal ranks of the *first relevant document*:
$$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$

### Normalization ($L_2$ Norm)
Scaling a vector so that its Euclidean length ($\|\vec{v}\|_2 = \sqrt{\sum v_i^2}$) equals exactly $1.0$. Unit normalization simplifies similarity calculations by allowing cosine similarity to be computed via a fast hardware dot product.

### Precision@K
An information retrieval metric measuring the proportion of retrieved chunks in the top $K$ results that are genuinely relevant to the query:
$$\text{Precision@K} = \frac{|\text{Relevant Chunks in Top } K|}{K}$$

### Prompt Injection
A cyberattack where an adversary crafts user input designed to manipulate an LLM into ignoring its original instructions, safety constraints, or developer guidelines, or forcing it to leak sensitive system prompts.

### Pydantic
A data validation and settings management library for Python based on standard type annotations. Pydantic validates incoming HTTP request payloads, serializes Python objects to JSON, and generates OpenAPI documentation automatically in FastAPI.

### PyPDFLoader
A document loader provided by `langchain_community` that parses physical PDF files from disk using `pypdf`, extracting page-by-page text content into LangChain `Document` objects with page metadata.

### Recall@K
An information retrieval metric measuring the proportion of all relevant chunks in the database that were successfully retrieved within the top $K$ results:
$$\text{Recall@K} = \frac{|\text{Relevant Chunks in Top } K|}{|\text{Total Relevant Chunks in Database}|}$$

### Reciprocal Rank Fusion (RRF)
An unsupervised rank aggregation algorithm used to combine ranked candidate lists from multiple distinct search systems (e.g., dense vector search and sparse BM25 search) without needing score normalization:
$$\text{RRF Score}(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$
Where $k=60$ is a standard smoothing constant.

### RecursiveCharacterTextSplitter
A text chunking utility in `langchain_text_splitters` that splits text hierarchically based on natural boundaries (`["\n\n", "\n", " ", ""]`), keeping paragraphs and sentences intact while strictly adhering to `chunk_size` and `chunk_overlap` constraints.

### Retrieval-Augmented Generation (RAG)
An AI architecture that enhances Large Language Model generation by dynamically querying an external knowledge store (vector DB, search engine) for relevant documents based on the user's prompt, and passing those retrieved documents as grounding context to the LLM.

### Semantic Caching
A performance and cost-optimization pattern that stores past queries and their generated responses in a vector cache (e.g., Redis). When a new query arrives, if its vector similarity to an existing cached query exceeds a threshold (e.g., $>0.96$), the cached answer is returned immediately ($\sim 15\text{ms}$), bypassing expensive retrieval and LLM inference.

### Server-Sent Events (SSE)
An HTTP standard (`Content-Type: text/event-stream`) allowing a web server to push real-time text updates to a browser over a persistent, unidirectional HTTP connection. Ideal for LLM token streaming.

### Sparse Retrieval
A search technique where documents and queries are represented as sparse, high-dimensional vectors based on exact token occurrences and vocabulary frequencies (e.g., BM25 and TF-IDF). Highly effective for exact keywords, proper nouns, and serial codes.

### Streamlit
An open-source Python framework for building interactive data applications and web frontends with pure Python, eliminating the need to write custom HTML, CSS, or JavaScript for internal tools and prototypes.

### Temperature
A hyperparameter that scales the logits in an LLM's softmax output layer before sampling the next token. A temperature of $0.0$ forces greedy deterministic decoding (always choosing the highest-probability token), which is essential for factual document question-answering.

### TF-IDF (Term Frequency - Inverse Document Frequency)
A foundational numerical statistic in information retrieval that reflects how important a word is to a document within a collection. Importance increases proportionally to the number of times a word appears in the document, offset by the frequency of the word across the entire corpus.

### Token / Subword Tokenizer
The fundamental unit of text processed by language models. Rather than operating on raw characters or whole words, models use subword tokenization algorithms (e.g., Byte-Pair Encoding or WordPiece) that break words into common syllables and stems (e.g., "unbelievable" $\to$ `["un", "believ", "able"]`). Typically, 1 token $\approx 0.75$ words in English.

### Uvicorn
A lightning-fast, production-grade ASGI web server implementation for Python, built on `uvloop` (a fast libuv-based event loop) and `httptools`. Uvicorn serves FastAPI applications and manages network socket I/O.

### Vector Database
A purpose-built database designed to store, manage, and query high-dimensional vector embeddings. Unlike relational databases that use B-Trees for exact scalar queries, vector databases use specialized indexing structures (such as HNSW graphs or inverted file lists) to execute fast Approximate Nearest Neighbor (ANN) search.

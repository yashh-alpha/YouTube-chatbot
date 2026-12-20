# YouTube RAG Chatbot 

A Conversational AI application that performs Retrieval-Augmented Generation (RAG) over YouTube video transcripts. Ingest any YouTube video link (or video ID), automatically extract transcripts, index them into an in-memory FAISS vector store, and have grounded, context-aware conversations with conversational memory.

---

##  Features

- **Flexible URL Parsing**: Supports standard YouTube links (`watch?v=`), short links (`youtu.be/`), Shorts (`/shorts/`), embed links (`/embed/`), and bare 11-character video IDs.
- **Multilingual Transcripts**: Fetches transcripts via LangChain's `YoutubeLoader` (defaults to English and Hindi: `['en', 'hi']`) without needing a YouTube Data API key.
- **Dynamic Thumbnail Preview**: Resolves and displays the highest-resolution thumbnail available for the loaded video.
- **Fast Local Embeddings**: Powered by Hugging Face's `BAAI/bge-small-en-v1.5` embeddings running locally via `sentence-transformers`.
- **In-Memory Vector Search**: Built with FAISS for fast similarity retrieval with video ID metadata filtering.
- **Grounded LCEL RAG Chain**: Formulated using LangChain Expression Language (LCEL) with strict context-grounded prompting and conversation history support.
- **Multiple Interfaces**:
  -  **Streamlit UI**: Full-featured chat interface with video previews and message history powered by Groq (`ChatGroq`).
  -  **CLI Interface**: Interactive terminal-based chat powered by Hugging Face (`ChatHuggingFace`).
  -  **FastAPI Backend**: Headless REST API (`/ingest` and `/chat` endpoints) for external integrations.

---

##  Project Structure

```text
youtube-rag-chatbot/
├── src/
│   ├── __init__.py
│   ├── config.py                 # Configuration settings (models, chunking params, top-k)
│   │
│   ├── ingestion/                # Video URL parsing and transcript extraction
│   │   ├── __init__.py
│   │   ├── url_parser.py         # Extracts video IDs and builds thumbnail URLs
│   │   └── transcript_loader.py  # Fetches video transcripts with LangChain YoutubeLoader
│   │
│   ├── rag/                      # RAG pipeline logic
│   │   ├── __init__.py
│   │   ├── chunker.py            # RecursiveCharacterTextSplitter chunking
│   │   ├── vectorstore.py        # In-memory FAISS vector store & retriever creation
│   │   ├── prompts.py            # Grounded QA prompt template with chat history
│   │   └── chain.py              # LCEL QA chain builder and query execution
│   │
│   └── app/                      # Application interfaces
│       ├── __init__.py
│       ├── streamlit_app.py      # Streamlit web UI with Groq LLM
│       ├── cli.py                # Terminal chat interface with Hugging Face LLM
│       └── api.py                # FastAPI server (/ingest, /chat endpoints)
│
├── .gitignore
├── requirements.txt              # Project dependencies
└── README.md                     # Documentation
```

---

##  How It Works

1. **Ingest & Parse**: The user inputs a YouTube URL. `extract_video_id` isolates the 11-character identifier.
2. **Fetch Transcript**: `YoutubeLoader` retrieves available captions/transcripts in supported languages (English/Hindi).
3. **Chunking**: Transcripts are segmented into manageable chunks (default: 1000 characters with 200 character overlap) to preserve local semantic context.
4. **Embedding & Indexing**: Chunks are embedded using `BAAI/bge-small-en-v1.5` and loaded into an in-memory FAISS index.
5. **Retrieval**: User queries trigger semantic similarity search retrieving top-$k$ relevant chunks (default: $k=4$).
6. **Augmented Generation**: Retrieved chunks and chat history are passed to the LLM with a strict prompt requiring answers to be grounded exclusively in transcript facts.

---

##  Getting Started

### 1. Prerequisites

- Python 3.10+
- A [Groq API Key](https://console.groq.com/) (for Streamlit app) or a [Hugging Face Token](https://huggingface.co/settings/tokens) (for CLI)

### 2. Clone Repository & Create Virtual Environment

```bash
git clone <repository-url>
cd youtube-rag-chatbot

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the root directory:

```env
# Required for Streamlit app (Groq-based LLM)
GROQ_API_KEY=your_groq_api_key_here

# Required for CLI app (Hugging Face endpoint)
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token_here
```

---

##  Running the Application

### Option A: Streamlit Web UI (Recommended)

Run the interactive web application:

```bash
streamlit run src/app/streamlit_app.py
```

- Enter any YouTube link (e.g., `https://www.youtube.com/watch?v=...`) or Video ID.
- Click **Load Video** to fetch transcripts and initialize the index.
- Ask questions in the chat box with full multi-turn conversational context.

### Option B: Terminal CLI

Run the interactive terminal chat:

```bash
python -m src.app.cli
```

- Provide the YouTube URL when prompted.
- Chat directly in your console. Type `exit` or `quit` to end the session.

### Option C: FastAPI REST Server

Start the API server:

```bash
uvicorn src.app.api:app --reload --port 8000
```

#### API Endpoints:

- **Ingest Video Transcript**
  ```bash
  curl -X POST "http://localhost:8000/ingest" \
       -H "Content-Type: application/json" \
       -d '{"url": "https://www.youtube.com/watch?v=VIDEO_ID"}'
  ```
  *Response:*
  ```json
  {"video_id": "VIDEO_ID", "chunks": 24}
  ```

- **Query Chatbot**
  ```bash
  curl -X POST "http://localhost:8000/chat" \
       -H "Content-Type: application/json" \
       -d '{"video_id": "VIDEO_ID", "question": "What is the key takeaway?"}'
  ```
  *Response:*
  ```json
  {"answer": "..."}
  ```

---

##  Configuration

Application parameters can be adjusted in [`src/config.py`](src/config.py):

| Parameter | Default Value | Description |
|-----------|---------------|-------------|
| `CHAT_MODEL` | `"openai/gpt-oss-20b"` | LLM model identifier for Groq / Hugging Face |
| `EMBEDDING_MODEL` | `"BAAI/bge-small-en-v1.5"` | Hugging Face embedding model |
| `CHUNK_SIZE` | `1000` | Target chunk size in characters |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive text chunks |
| `TOP_K` | `4` | Number of relevant chunks retrieved per query |

---

##  License

This project is open-source and available under the [MIT License](LICENSE).

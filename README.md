# YouTube RAG Chatbot

A conversational AI chatbot that answers questions about YouTube video transcripts using Retrieval-Augmented Generation (RAG).

## Overview

This project implements a RAG pipeline that:
1. Fetches transcripts from YouTube videos using the YouTube Transcript API
2. Chunks and embeds the transcript text
3. Stores embeddings in a vector database (FAISS)
4. Retrieves relevant chunks in response to user questions
5. Generates grounded answers using a language model

## Project Structure

```
youtube-rag-chatbot/
├── .env                        # API keys (LLM, embeddings, tracing)
├── .env.example                # Template for required environment variables
├── .gitignore                  # Ignores .env, __pycache__, and local vector stores
├── requirements.txt            # Python dependencies
├── README.md                   # Setup and usage instructions
│
├── data/                       # Local persisted artifacts (gitignored)
│   ├── transcripts/            # Cached raw transcripts/JSON
│   └── vectorstore/            # Persisted FAISS index files
│
├── src/                        # Core application package
│   ├── __init__.py
│   ├── config.py               # Central settings (model names, chunk size, paths)
│   │
│   ├── ingestion/              # YouTube loading & preprocessing
│   │   ├── __init__.py
│   │   ├── url_parser.py       # Extracts/validates video IDs from URLs
│   │   └── transcript_loader.py# Fetches transcripts + metadata
│   │
│   ├── rag/                    # Chunking, embeddings, retrieval & chain logic
│   │   ├── __init__.py
│   │   ├── chunker.py          # Splits transcripts while preserving metadata
│   │   ├── vectorstore.py      # Builds, loads, and updates vector DB
│   │   ├── prompts.py          # System/RAG prompt templates
│   │   └── chain.py            # LCEL RAG chain + chat history handling
│   │
│   └── app/                    # Entry points
│       ├── __init__.py
│       ├── cli.py              # Quick terminal chat loop for testing
│       ├── streamlit_app.py    # Web chat UI with video URL input
│       └── api.py              # REST endpoints (/ingest, /chat)
│
└── tests/                      # Unit & integration tests
    ├── test_url_parser.py
    ├── test_chunker.py
    └── test_rag_chain.py
```

## Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd youtube-rag-chatbot
   ```

2. **Create and activate virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

   Required keys:
   - `OPENAI_API_KEY` - Your OpenAI API key
   - `YOUTUBE_API_KEY` - Your YouTube Data API v3 key

## Usage

### CLI Chat Interface
```bash
python -m src.app.cli --url <youtube-video-url>
```

### Streamlit Web UI
```bash
streamlit run src/app/streamlit_app.py
```

### REST API Server
```bash
uvicorn src.app.api:app --reload
```

Then use the endpoints:
- `POST /ingest` - Build vector store from video transcript
- `POST /chat` - Query the chatbot with your question

## Architecture

### Ingestion Pipeline
1. **URL Parsing** - Extracts and validates YouTube video IDs from URLs
2. **Transcript Loading** - Fetches transcripts via YouTube Transcript API
3. **Caching** - Stores raw transcripts locally for future use

### RAG Pipeline
1. **Chunking** - Splits text into overlapping chunks with timestamp metadata
2. **Embedding** - Converts chunks to embeddings using OpenAI embeddings
3. **Vector Store** - FAISS index for efficient similarity search
4. **Retrieval** - Finds relevant chunks based on query embeddings
5. **Generation** - LLM generates grounded answers with citations

## Testing

```bash
pytest tests/ -v
```

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `OPENAI_API_KEY` | OpenAI API key for LLM and embeddings | Yes |
| `OPENAI_EMBEDDING_MODEL` | Embedding model to use | No (default: text-embedding-3-large) |
| `OPENAI_LLM_MODEL` | LLM model for generation | No (default: gpt-4o) |
| `YOUTUBE_API_KEY` | YouTube Data API key | Yes |
| `LANGCHAIN_API_KEY` | LangChain tracing key | No |
| `LANGCHAIN_TRACING_V2` | Enable LangChain tracing | No |
| `CHUNK_SIZE` | Size of text chunks | No (default: 1000) |
| `CHUNK_OVERLAP` | Overlap between chunks | No (default: 200) |

## License

MIT License

## Author

Claude Sonnet 5.5 - Built with Claude Code
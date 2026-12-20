import requests
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import CHAT_MODEL, EMBEDDING_MODEL
from src.ingestion.transcript_loader import load_transcripts
from src.rag.chain import ask_question, build_qa_chain
from src.rag.chunker import split_documents
from src.rag.vectorstore import create_retriever

st.set_page_config(page_title="YouTube RAG Chatbot", page_icon="🎬", layout="wide")
st.title("YouTube RAG Chatbot")


def resolve_thumbnail_url(video_id: str) -> str:
    """Return the highest-resolution available YouTube thumbnail URL."""
    candidates = [
        f"https://img.youtube.com/vi/{video_id}/maxresdefault.jpg",
        f"https://img.youtube.com/vi/{video_id}/sddefault.jpg",
        f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg",
    ]
    for candidate in candidates:
        try:
            resp = requests.head(candidate, timeout=3)
            content_length = int(resp.headers.get("Content-Length", "0"))
            # YouTube occasionally returns a tiny placeholder on 200 for missing maxres
            if resp.status_code == 200 and content_length > 2000:
                return candidate
        except requests.RequestException:
            continue
    return candidates[-1]


@st.cache_resource
def get_models():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    llm = ChatGroq(
        model=CHAT_MODEL,
        temperature=0.3,
    )
    return embeddings, llm


embeddings, llm = get_models()

# Initialize session state on first load
if "chain" not in st.session_state:
    st.session_state.chain = None
if "video_id" not in st.session_state:
    st.session_state.video_id = None
if "thumbnail_url" not in st.session_state:
    st.session_state.thumbnail_url = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# Main-page video setup: input + button on the left, thumbnail on the right
input_col, thumb_col = st.columns([2, 1], vertical_alignment="center")

with input_col:
    url = st.text_input("YouTube URL or Video ID", placeholder="https://www.youtube.com/watch?v=...")
    if st.button("Load Video", type="primary"):
        if not url.strip():
            st.warning("Please paste a YouTube URL first.")
        else:
            with st.spinner("Loading transcript and building index..."):
                docs = load_transcripts(url.strip())
                chunks = split_documents(docs)
                video_id = docs[0].metadata["video_id"]
                retriever = create_retriever(chunks, embeddings, video_id=video_id)
                st.session_state.chain = build_qa_chain(retriever, llm)
                st.session_state.video_id = video_id
                st.session_state.thumbnail_url = resolve_thumbnail_url(video_id)
                st.session_state.messages = []
            st.success(f"Loaded video: {video_id}")

with thumb_col:
    if st.session_state.thumbnail_url:
        st.image(
            st.session_state.thumbnail_url,
            caption=f"Video ID: {st.session_state.video_id}",
            width="stretch",
        )
    else:
        st.caption("Thumbnail will appear here once a video is loaded.")

st.divider()

# Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
question = st.chat_input("Ask a question about the loaded video...")
if question:
    if st.session_state.chain is None:
        st.error("Load a YouTube video above first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        history = [
            HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
            for m in st.session_state.messages[:-1]
        ]

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = ask_question(st.session_state.chain, question, history)
            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})

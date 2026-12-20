from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.ingestion.transcript_loader import load_transcript
from src.rag.chain import ask_question, build_qa_chain
from src.rag.chunker import split_documents
from src.rag.vectorstore import create_retriever

app = FastAPI(title="YouTube RAG API")


SESSIONS: dict[str, object] = {}


class IngestRequest(BaseModel):
    url: str


class ChatRequest(BaseModel):
    video_id: str
    question: str


@app.post("/ingest")
def ingest_video(req: IngestRequest):
    try:
        docs = load_transcript(req.url)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    video_id = docs[0].metadata["video_id"]
    chunks = split_documents(docs)

    
    retriever = create_retriever(chunks, app.state.embeddings, video_id=video_id)
    SESSIONS[video_id] = build_qa_chain(retriever, app.state.llm)
    return {"video_id": video_id, "chunks": len(chunks)}


@app.post("/chat")
def chat(req: ChatRequest):
    chain = SESSIONS.get(req.video_id)
    if chain is None:
        raise HTTPException(status_code=404, detail="Video not ingested yet.")
    answer = ask_question(chain, req.question, chat_history=[])
    return {"answer": answer}

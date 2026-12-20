from langchain_core.messages import AIMessage, HumanMessage
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFaceEndpoint

from src.config import CHAT_MODEL, EMBEDDING_MODEL
from src.ingestion.transcript_loader import load_transcripts
from src.rag.chain import ask_question, build_qa_chain
from src.rag.chunker import split_documents
from src.rag.vectorstore import create_retriever

def main():
    
    embeddings = HuggingFaceEmbeddings(model_name = EMBEDDING_MODEL)

    endpoint = HuggingFaceEndpoint(
        repo_id=CHAT_MODEL,
        task = "text-generation",
        max_new_tokens=512,
        provider="auto"
    )

    llm = ChatHuggingFace(llm = endpoint)

    url = input("Paste YouTube URL: ").strip()
    print("Loading transcripts and building index...")
    docs = load_transcripts(url)
    chunks = split_documents(docs)

    video_id = docs[0].metadata["video_id"]
    retriever = create_retriever(chunks, embeddings, video_id = video_id)
    chain = build_qa_chain(retriever, llm)

    chat_history = []
    print("Ready! Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit", ""}:
            break
            
        answer = ask_question(chain, question, chat_history)
        print(f"\nBot: {answer}\n")

        chat_history.append(HumanMessage(content = question))
        chat_history.append(AIMessage(content = answer))


if __name__ == "__main__":
    main()
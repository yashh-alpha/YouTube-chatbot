from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever

from src.config import TOP_K

def create_retriever(chunks: list[Document], embeddings: Embeddings, video_id: str | None = None) -> VectorStoreRetriever:
    '''build an in memory FAISS index and return a retriever'''

    vectorstore = FAISS.from_documents(chunks, embeddings)

    search_kwargs: dict = {"k": TOP_K}

    if video_id:
        search_kwargs["filter"] = {"video_id": video_id}

    return vectorstore.as_retriever(search_kwargs = search_kwargs)
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.vectorstores import VectorStoreRetriever

from src.rag.prompts import QA_PROMPT

def _flatten_docs(items) -> list[Document]:
    flat: list[Document] = []
    for item in items:
        if isinstance(item, list):
            flat.extend(_flatten_docs(item))
        else:
            flat.append(item)
    return flat

def _format_docs(docs) -> str:
    """Combine retrieved chunks into a single text block for the prompt."""
    parts: list[str] = []
    for doc in _flatten_docs(docs):
        if hasattr(doc, "page_content"):
            parts.append(doc.page_content)
        elif isinstance(doc, dict) and "page_content" in doc:
            parts.append(str(doc["page_content"]))
        else:
            parts.append(str(doc))
    return "\n\n".join(parts)

def build_qa_chain(retriever: VectorStoreRetriever, llm: BaseChatModel):
    """Build a RAG chain that retrieves context and answers with chat history."""

    return (RunnablePassthrough.assign(context = RunnableLambda(lambda x: x["question"]) | retriever | _format_docs ) | QA_PROMPT | llm | StrOutputParser())


def ask_question(chain, question: str, chat_history: list[BaseMessage] | None = None) -> str:
    '''Ask a question against the chain.'''

    return chain.invoke(
        {
            "question": question,
            "chat_history": chat_history or []
        }
    )
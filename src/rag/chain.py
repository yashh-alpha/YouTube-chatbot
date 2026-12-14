from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.vectorstores import VectorStoreRetriever

from src.rag.prompts import QA_PROMPT

def _format_docs(docs: list[Document]) -> str:
    """Combine retrieved chunks into a single text block for the prompt."""

    return "\n\n".join(docs.page_content for doc in docs)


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
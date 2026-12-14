from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the user's question using ONLY the transcript context below. "
            "If the context does not contain the answer, say you don't know.\n\n"
            "Context:\n{context}",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}")
    ]
)
from langchain_community.document_loaders import YoutubeLoader
from langchain_core.documents import Document

from src.ingestion.url_parser import extract_video_id

def load_transcripts(url_or_id: str, language: list[str] | None = None) -> list[Document]:
    """Fetch a YouTube video's transcript as LangChain Document objects."""

    video_id = extract_video_id(url_or_id)

    loader = YoutubeLoader(
        video_id = video_id,
        language = language or ['en','hi'],
        add_video_info = False
    )

    docs = loader.load()

    # tag every document with vidoe_id 

    for doc in docs:
        doc.metadata['video_id'] = video_id
        doc.metadata['source'] = f"https://www.youtube.com/watch?v={video_id}"

    return docs
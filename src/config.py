from dotenv import load_dotenv

load_dotenv()

CHAT_MODEL = "openai/gpt-oss-20b"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4
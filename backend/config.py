from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
VECTOR_DIMENSION = 384
TOP_K = 3

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

VECTOR_STORE_DIR = BASE_DIR / "vector_data"

GEMINI_MODEL = "gemini-3.5-flash-lite"
API_TITLE = "AI-Powered RAG Chatbot"
API_VERSION = "1.0.0"


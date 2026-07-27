from pydantic_settings import BaseSettings
import os

class Settings(BaseSettings):
    PROJECT_NAME: str = "Cost-Efficient RAG Application"
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    VECTOR_STORE_PATH: str = "./data/lancedb_store"
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    DEFAULT_CHUNK_SIZE: int = 500
    DEFAULT_CHUNK_OVERLAP: int = 50

    class Config:
        env_file = ".env"

settings = Settings()

# Ensure directories exist
os.makedirs(os.path.dirname(settings.VECTOR_STORE_PATH), exist_ok=True)
os.makedirs("data/raw_documents", exist_ok=True)

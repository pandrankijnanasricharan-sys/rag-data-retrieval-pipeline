from dataclasses import dataclass
import os

@dataclass
class Settings:
    data_dir: str = "data"
    storage_dir: str = "storage"
    embedding_provider: str = "hashing"
    embedding_model: str = "gemini-embedding-001"
    generation_model: str = "gemini-2.5-flash"
    gemini_api_key: str | None = None
    embedding_dimension: int = 384
    default_top_k: int = 5

    @classmethod
    def from_env(cls):
        return cls(
            data_dir=os.getenv("DATA_DIR", "data"),
            storage_dir=os.getenv("STORAGE_DIR", "storage"),
            embedding_provider=os.getenv("EMBEDDING_PROVIDER", "hashing").lower(),
            embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
            generation_model=os.getenv("GEMINI_GENERATION_MODEL", "gemini-2.5-flash"),
            gemini_api_key=os.getenv("GEMINI_API_KEY"),
            embedding_dimension=int(os.getenv("EMBEDDING_DIMENSION", "384")),
            default_top_k=int(os.getenv("DEFAULT_TOP_K", "5")),
        )

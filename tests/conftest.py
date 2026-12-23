import pytest
from pathlib import Path
from retrieval.config import Settings
from retrieval.embeddings import HashingEmbedder
from retrieval.pipeline import RetrievalPipeline

@pytest.fixture
def pipeline(tmp_path):
    settings = Settings(data_dir=str(tmp_path/"data"), storage_dir=str(tmp_path/"store"),
                        embedding_provider="hashing", embedding_dimension=384)
    return RetrievalPipeline(settings=settings, embedder=HashingEmbedder(384))

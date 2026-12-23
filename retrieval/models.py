from dataclasses import dataclass, asdict
from typing import Any

@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    document_name: str
    text: str
    chunk_index: int
    parent_id: str | None = None
    page: int | None = None
    metadata: dict[str, Any] | None = None

    def to_dict(self):
        return asdict(self)

@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float
    method: str

    def to_dict(self):
        return {"chunk": self.chunk.to_dict(), "score": self.score, "method": self.method}

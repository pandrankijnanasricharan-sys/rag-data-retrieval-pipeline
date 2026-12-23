import re
import hashlib
from .models import Chunk

def _split_recursive(text: str, size: int, overlap: int) -> list[str]:
    """Recursive character splitter with paragraph, line, sentence and word boundaries."""
    separators = ["\n\n", "\n", ". ", " ", ""]
    pieces = [text]
    for sep in separators:
        if all(len(p) <= size for p in pieces):
            break
        next_pieces = []
        for piece in pieces:
            if len(piece) <= size:
                next_pieces.append(piece)
            elif not sep:
                next_pieces.extend(piece[i:i+size] for i in range(0, len(piece), max(1, size-overlap)))
            else:
                parts = piece.split(sep)
                current = ""
                for part in parts:
                    candidate = (current + sep + part) if current else part
                    if len(candidate) > size and current:
                        next_pieces.append(current)
                        tail = current[-overlap:] if overlap else ""
                        current = tail + (sep if tail else "") + part
                    else:
                        current = candidate
                if current:
                    next_pieces.append(current)
        pieces = next_pieces
    return [p.strip() for p in pieces if p.strip()]

def make_chunks(records: list[dict], document_id: str, document_name: str,
                strategy: str = "recursive", chunk_size: int = 700,
                overlap: int = 100) -> tuple[list[Chunk], list[Chunk]]:
    """Return (retrieval children, parent chunks)."""
    strategy = strategy.lower()
    children, parents = [], []
    for record_no, record in enumerate(records):
        text = re.sub(r"\s+", " ", record.get("text", "")).strip()
        if not text:
            continue
        if strategy == "sentence":
            units = re.split(r"(?<=[.!?])\s+", text)
            pieces, current = [], ""
            for unit in units:
                candidate = (current + " " + unit).strip()
                if len(candidate) > chunk_size and current:
                    pieces.append(current); current = unit
                else:
                    current = candidate
            if current: pieces.append(current)
        elif strategy == "fixed":
            step = max(1, chunk_size - overlap)
            pieces = [text[i:i+chunk_size].strip() for i in range(0, len(text), step)]
        elif strategy == "recursive":
            pieces = _split_recursive(text, chunk_size, overlap)
        else:
            raise ValueError("strategy must be fixed, recursive, or sentence")
        for i, piece in enumerate(pieces):
            pid = hashlib.sha1(f"{document_id}:{record_no}:{i}:parent".encode()).hexdigest()[:16]
            parent = Chunk(pid, document_id, document_name, piece, i,
                           page=record.get("page"), metadata={"level": "parent"})
            parents.append(parent)
            # Child chunks are smaller, allowing precise retrieval and parent context expansion.
            child_pieces = _split_recursive(piece, max(120, chunk_size // 2), min(30, overlap // 2))
            for j, child_text in enumerate(child_pieces or [piece]):
                cid = hashlib.sha1(f"{pid}:{j}:child".encode()).hexdigest()[:16]
                children.append(Chunk(cid, document_id, document_name, child_text, len(children),
                                      parent_id=pid, page=record.get("page"),
                                      metadata={"level": "child", "parent_index": i}))
    return children, parents

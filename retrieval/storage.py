import json, sqlite3
from pathlib import Path
import numpy as np
from .models import Chunk

class Repository:
    def __init__(self, storage_dir):
        self.root = Path(storage_dir); self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "retrieval.sqlite3"
        self.vector_path = self.root / "vectors.npy"
        self._init_db()

    def _connect(self):
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self):
        with self._connect() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY, document_id TEXT, document_name TEXT,
                text TEXT, chunk_index INTEGER, parent_id TEXT, page INTEGER, metadata TEXT)""")
            con.execute("""CREATE TABLE IF NOT EXISTS parents (
                parent_id TEXT PRIMARY KEY, document_id TEXT, document_name TEXT,
                text TEXT, chunk_index INTEGER, page INTEGER, metadata TEXT)""")
            con.execute("""CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY, document_name TEXT, sha256 TEXT UNIQUE,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")

    def add_document(self, document_id, document_name, sha256, children, parents, vectors):
        with self._connect() as con:
            existing = con.execute("SELECT document_id FROM documents WHERE sha256=?", (sha256,)).fetchone()
            if existing:
                return False
            con.execute("INSERT INTO documents(document_id, document_name, sha256) VALUES(?,?,?)",
                        (document_id, document_name, sha256))
            for c in children:
                con.execute("INSERT OR REPLACE INTO chunks VALUES(?,?,?,?,?,?,?,?)",
                    (c.chunk_id,c.document_id,c.document_name,c.text,c.chunk_index,c.parent_id,c.page,json.dumps(c.metadata or {})))
            for p in parents:
                con.execute("INSERT OR REPLACE INTO parents VALUES(?,?,?,?,?,?,?)",
                    (p.chunk_id,p.document_id,p.document_name,p.text,p.chunk_index,p.page,json.dumps(p.metadata or {})))
        old = self.load_vectors()
        combined = np.vstack([old, vectors]) if old.size else vectors
        np.save(self.vector_path, combined.astype("float32"))
        return True

    def load_vectors(self):
        if not self.vector_path.exists():
            return np.zeros((0, 0), dtype="float32")
        return np.load(self.vector_path).astype("float32")

    def chunks(self):
        with self._connect() as con:
            rows = con.execute("SELECT * FROM chunks ORDER BY rowid").fetchall()
        return [Chunk(r["chunk_id"],r["document_id"],r["document_name"],r["text"],r["chunk_index"],
                      r["parent_id"],r["page"],json.loads(r["metadata"] or "{}")) for r in rows]

    def parents_by_ids(self, ids):
        if not ids: return []
        with self._connect() as con:
            rows = con.execute(f"SELECT * FROM parents WHERE parent_id IN ({','.join('?' for _ in ids)})", ids).fetchall()
        lookup = {r["parent_id"]: r for r in rows}
        out = []
        for pid in ids:
            r = lookup.get(pid)
            if r:
                out.append(Chunk(r["parent_id"],r["document_id"],r["document_name"],r["text"],r["chunk_index"],
                                 page=r["page"],metadata=json.loads(r["metadata"] or "{}")))
        return out

    def documents(self):
        with self._connect() as con:
            return [dict(r) for r in con.execute("SELECT document_id, document_name, created_at FROM documents ORDER BY created_at DESC")]

    def clear(self):
        with self._connect() as con:
            con.execute("DELETE FROM chunks"); con.execute("DELETE FROM parents"); con.execute("DELETE FROM documents")
        if self.vector_path.exists(): self.vector_path.unlink()

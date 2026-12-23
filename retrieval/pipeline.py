import hashlib
from pathlib import Path
import numpy as np
from .config import Settings
from .loaders import load_document
from .chunking import make_chunks
from .embeddings import build_embedder
from .storage import Repository
from .retrievers import dense_search, bm25_search, reciprocal_rank_fusion, weighted_fusion, mmr_search
from .models import RetrievalResult
from .multi_query import multi_query_search
from .reranking import CrossEncoderReranker

class RetrievalPipeline:
    """Ingestion + multiple interchangeable retrieval strategies."""
    def __init__(self, settings=None, embedder=None):
        self.settings = settings or Settings.from_env()
        self.repo = Repository(self.settings.storage_dir)
        self.embedder = embedder or build_embedder(self.settings)

    def ingest_file(self, path, chunk_strategy="recursive", chunk_size=700, overlap=100):
        path = Path(path)
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        document_id = sha[:16]
        records = load_document(path)
        children, parents = make_chunks(records, document_id, path.name, chunk_strategy, chunk_size, overlap, self.embedder)
        if not children:
            raise ValueError(f"No extractable text found in {path.name}")
        vectors = self.embedder.embed_documents([c.text for c in children])
        added = self.repo.add_document(document_id, path.name, sha, children, parents, vectors)
        return {"added": added, "document": path.name, "chunks": len(children), "parents": len(parents)}

    def ingest_folder(self, folder, **kwargs):
        results = []
        for path in sorted(Path(folder).rglob("*")):
            if path.is_file() and path.suffix.lower() in {".txt",".md",".pdf",".docx"}:
                try: results.append(self.ingest_file(path, **kwargs))
                except Exception as exc: results.append({"document":path.name,"error":str(exc)})
        return results

    def retrieve(self, query, method="hybrid_rrf", top_k=5, dense_weight=0.5, document_name=None):
        chunks = self.repo.chunks()
        vectors = self.repo.load_vectors()
        dense = dense_search(query,chunks,vectors,self.embedder,top_k=max(top_k*3,top_k),document_name=document_name)
        sparse = bm25_search(query,chunks,top_k=max(top_k*3,top_k),document_name=document_name)
        method = method.lower()
        if method == "dense": return dense[:top_k]
        if method == "bm25": return sparse[:top_k]
        if method == "hybrid_rrf": return reciprocal_rank_fusion([dense,sparse],top_k)
        if method == "hybrid_weighted": return weighted_fusion(dense,sparse,top_k,dense_weight)
        if method == "mmr": return mmr_search(query,chunks,vectors,self.embedder,top_k)
        if method == "parent_child":
            child_hits = dense[:max(top_k*3,top_k)]
            parent_ids = list(dict.fromkeys(r.chunk.parent_id for r in child_hits if r.chunk.parent_id))
            parents = self.repo.parents_by_ids(parent_ids)
            return [RetrievalResult(p, 1.0/(i+1), "parent_child") for i,p in enumerate(parents[:top_k])]
        if method == "multi_query":
            client = None
            if self.settings.gemini_api_key:
                from google import genai
                client = genai.Client(api_key=self.settings.gemini_api_key)
            return multi_query_search(query, lambda q, top_k: reciprocal_rank_fusion([
                dense_search(q,chunks,vectors,self.embedder,top_k=top_k,document_name=document_name),
                bm25_search(q,chunks,top_k=top_k,document_name=document_name)],top_k=top_k), top_k, client, self.settings.generation_model)
        if method == "rerank":
            candidates = reciprocal_rank_fusion([dense,sparse],top_k=max(top_k*4,20))
            reranker = CrossEncoderReranker()
            return reranker.rerank(query,candidates,top_k)
        raise ValueError("Unknown method. Choose dense, bm25, hybrid_rrf, hybrid_weighted, mmr, parent_child, multi_query, rerank.")

    def answer(self, query, method="hybrid_rrf", top_k=5):
        results = self.retrieve(query, method, top_k)
        if not results:
            return {"answer":"I could not find relevant information in the indexed documents.","sources":[]}
        context = "\n\n".join(f"[{i}] {r.chunk.text}" for i,r in enumerate(results,1))
        if not self.settings.gemini_api_key:
            return {"answer":"Gemini generation is disabled. Review the retrieved context below or configure GEMINI_API_KEY to generate a grounded answer.",
                    "context":context,"sources":[r.to_dict() for r in results]}
        from google import genai
        client = genai.Client(api_key=self.settings.gemini_api_key)
        prompt = ("Answer only using the context. If the answer is not supported, say so. "
                  "Cite claims with [1], [2], etc. Do not invent facts.\n\n"
                  f"QUESTION: {query}\n\nCONTEXT:\n{context}")
        response = client.models.generate_content(model=self.settings.generation_model, contents=prompt)
        return {"answer":response.text,"context":context,"sources":[r.to_dict() for r in results]}

    def documents(self):
        return self.repo.documents()

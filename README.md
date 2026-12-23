# RAG Data Retrieval Pipeline — Advanced Edition

A modular, offline-testable RAG retrieval system with multiple chunking and retrieval strategies, persistent metadata/vector storage, evaluation metrics and a Streamlit comparison interface. This upgrade expands the existing Week 2 project while retaining parent-child retrieval and both fusion approaches.

## Capabilities

### Document ingestion and chunking
- PDF, DOCX, TXT and Markdown ingestion.
- Fixed-size, recursive, sentence-based, Markdown-aware and embedding-assisted semantic chunking.
- Parent-child chunk generation is retained for every strategy.
- SHA-256 duplicate detection; SQLite document/chunk metadata.

### Retrieval
- Dense cosine similarity (FAISS acceleration when installed; NumPy fallback).
- BM25 sparse retrieval.
- Hybrid Reciprocal Rank Fusion (RRF) and weighted score fusion.
- Maximal Marginal Relevance (MMR).
- Multi-query retrieval with Gemini-generated alternatives when configured and deterministic offline fallback.
- Optional cross-encoder reranking using `sentence-transformers`.
- Parent-child retrieval: match child passages and return parent context.

### Evaluation and interface
- Precision@K, Recall@K, HitRate@K, MRR and NDCG@K.
- Streamlit ingestion/retrieval interface and CLI.
- Offline hashing embeddings for tests; Gemini embeddings and grounded answer generation when configured.

## Setup (Windows PowerShell)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```
The default hashing embedder is deterministic and works offline; it is a baseline, not a neural semantic embedding model. For Gemini, set `EMBEDDING_PROVIDER=gemini`, `GEMINI_API_KEY=...` and `EMBEDDING_DIMENSION=768` in `.env`. Never commit `.env`.

For cross-encoder reranking install the optional dependency: `pip install sentence-transformers`. Its first use may download the selected model. Without it, the `rerank` method reports a clear dependency error; other retrieval methods remain usable.

## Run
```powershell
python ingest.py data/sample/knowledge_base.txt --strategy recursive
streamlit run app.py
python query.py "How does BM25 work?" --method bm25
python query.py "Explain hybrid retrieval" --method hybrid_rrf
python query.py "Explain semantic chunking" --method multi_query
python query.py "What is MMR?" --method mmr
python query.py "Explain parent child retrieval" --method parent_child
python query.py "Explain vector search" --method rerank
```

Supported chunking strategies: `fixed`, `recursive`, `sentence`, `markdown`, `semantic`. Supported retrieval methods: `dense`, `bm25`, `hybrid_rrf`, `hybrid_weighted`, `mmr`, `parent_child`, `multi_query`, `rerank`.

## Tests
```powershell
pytest -q
```
Tests use offline embeddings and do not require a Gemini key. Add a labelled query set with relevant chunk IDs for meaningful retrieval-quality comparisons; do not treat feature count as a substitute for measured accuracy.

## Architecture
```text
Documents -> Loaders -> Chunking (5 strategies) -> Child/Parent chunks
                                      |
                              Embeddings -> Vector store
                                      |
 Query -> Dense / BM25 -> Fusion / MMR / Multi-query / Rerank
                                      |
                          Ranked passages + source metadata
                                      |
                        Optional grounded Gemini answer
```

## Storage and limitations
- SQLite stores document, parent and child metadata; vectors are stored in `storage/vectors.npy`.
- FAISS is an optional acceleration path; NumPy cosine similarity is the portable fallback.
- Semantic chunking uses the configured embedding provider to identify low-similarity sentence boundaries; if unavailable or failing, it safely falls back to recursive splitting.
- Multi-query uses Gemini for alternative query generation when configured; otherwise it uses deterministic variants.
- Cross-encoder reranking is optional and requires `sentence-transformers` plus model availability.
- Benchmark accuracy, live Gemini calls and large-corpus performance must be measured in the target environment.

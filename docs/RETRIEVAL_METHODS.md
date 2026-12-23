# Retrieval methods

- **Dense:** cosine similarity over configured document/query embeddings.
- **BM25:** lexical term matching with inverse document frequency.
- **Hybrid RRF:** rank-based fusion; robust when dense and sparse score scales differ.
- **Hybrid weighted:** min-max normalized dense and sparse scores with a configurable dense weight.
- **MMR:** balances query relevance and diversity to reduce redundant context.
- **Parent-child:** searches smaller child chunks and expands hits to their parent passages.
- **Multi-query:** generates alternative phrasings (Gemini when configured; deterministic offline fallback otherwise), retrieves each, then fuses ranks.
- **Cross-encoder reranking:** retrieves a candidate pool with hybrid search and reorders it using a cross-encoder. Requires optional `sentence-transformers`; not loaded unless selected.

Dense retrieval uses FAISS IndexFlatIP when the optional `faiss-cpu` package is installed and NumPy cosine similarity otherwise. SQLite persists document/chunk metadata and NumPy persists the vector matrix.

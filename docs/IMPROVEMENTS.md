# Upgrade notes

This release expands the previous Week 2 retrieval pipeline while preserving its existing parent-child retrieval, dense/BM25 retrieval, RRF and weighted fusion, MMR, SQLite metadata, NumPy vector persistence, Gemini integration, CLI, Streamlit interface and offline test fixture.

Added:
- Five chunking modes: fixed, recursive, sentence, Markdown-aware and embedding-assisted semantic.
- Multi-query retrieval with Gemini-generated variants when configured and an offline deterministic fallback.
- Optional cross-encoder reranking (install `sentence-transformers` to enable it).
- HitRate@K evaluation metric.
- Chunking Lab and Retrieval Lab tabs in Streamlit.
- Expanded tests for new chunking and multi-query functionality.

Validation performed for this archive: `python -m pytest -q` (11 passed) and `python -m compileall -q retrieval app.py ingest.py query.py` (passed). Gemini live API calls and optional cross-encoder model downloads were not exercised in this environment.

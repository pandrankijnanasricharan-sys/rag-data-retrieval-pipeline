# Test coverage

Automated offline tests cover:
- BM25 keyword retrieval.
- Dense retrieval path.
- Reciprocal Rank Fusion result merging.
- Weighted fusion behavior.
- Parent-child context expansion.
- Duplicate document detection.
- SQLite document metadata persistence.
- Precision@K, Recall@K, MRR and NDCG@K calculations.

Live Gemini API behavior and large-scale performance are not covered by offline tests.

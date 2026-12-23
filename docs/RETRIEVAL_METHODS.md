# Retrieval methods — implementation notes

## Dense retrieval
A query embedding is compared with each child-chunk embedding using cosine similarity. Embeddings are normalized before matrix multiplication.

## Sparse retrieval (BM25)
The BM25 score uses term frequency, inverse document frequency and document-length normalization. It is useful when exact terms matter.

## Hybrid retrieval
Two independent ranked lists are produced:
- Dense list: semantic similarity.
- Sparse list: lexical relevance.

RRF adds `1 / (c + rank)` for each occurrence of a chunk across result lists. Weighted fusion first min-max normalizes each result list and then combines scores using `dense_weight`.

## MMR
Maximum Marginal Relevance repeatedly selects the candidate with the best relevance-diversity trade-off. The `diversity` parameter controls the redundancy penalty.

## Parent-child retrieval
Smaller child chunks are embedded and searched. Their parent IDs are used to return the larger parent passages, preserving more context for downstream generation.

import re
import numpy as np
from collections import Counter
from .models import RetrievalResult

def tokens(text):
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())

def dense_search(query, chunks, vectors, embedder, top_k=5, document_name=None):
    if not chunks or len(vectors) != len(chunks): return []
    q = embedder.embed_query(query)
    qn = np.linalg.norm(q)
    if qn: q = q / qn
    mat = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    # Use FAISS IndexFlatIP when installed; otherwise keep a NumPy cosine-similarity fallback.
    try:
        import faiss
        index = faiss.IndexFlatIP(mat.shape[1])
        index.add(np.ascontiguousarray(mat.astype("float32")))
        scores, indices = index.search(np.ascontiguousarray(q.reshape(1, -1).astype("float32")), len(chunks))
        scores, indices = scores[0], indices[0]
    except ImportError:
        scores = mat @ q
        indices = np.argsort(scores)[::-1]
        scores = scores[indices]
    results = []
    for idx, score in zip(indices, scores):
        if int(idx) < 0:
            continue
        c = chunks[int(idx)]
        if document_name and c.document_name != document_name: continue
        results.append(RetrievalResult(c, float(score), "dense"))
        if len(results) == top_k: break
    return results

def bm25_search(query, chunks, top_k=5, document_name=None, k1=1.5, b=0.75):
    eligible = [(i,c) for i,c in enumerate(chunks) if not document_name or c.document_name == document_name]
    if not eligible: return []
    corpus = [tokens(c.text) for _,c in eligible]
    lengths = [len(x) for x in corpus]
    avgdl = sum(lengths) / max(1, len(lengths))
    qterms = tokens(query)
    n = len(corpus); scores = []
    for doc_tokens, dl in zip(corpus, lengths):
        tf = Counter(doc_tokens); score = 0.0
        for term in qterms:
            df = sum(1 for d in corpus if term in set(d))
            if not df: continue
            idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
            denom = tf[term] + k1 * (1 - b + b * dl / max(avgdl, 1))
            score += idf * tf[term] * (k1 + 1) / max(denom, 1e-12)
        scores.append(score)
    order = np.argsort(scores)[::-1][:top_k]
    return [RetrievalResult(eligible[int(i)][1], float(scores[int(i)]), "bm25")
            for i in order if scores[int(i)] > 0]

def reciprocal_rank_fusion(result_lists, top_k=5, c=60):
    fused = {}
    lookup = {}
    for results in result_lists:
        for rank, result in enumerate(results, start=1):
            key = result.chunk.chunk_id
            fused[key] = fused.get(key, 0.0) + 1.0 / (c + rank)
            lookup[key] = result.chunk
    ordered = sorted(fused, key=fused.get, reverse=True)[:top_k]
    return [RetrievalResult(lookup[k], fused[k], "rrf") for k in ordered]

def weighted_fusion(dense, sparse, top_k=5, dense_weight=0.5):
    """Min-max normalize each channel, then combine scores."""
    def normalize(items):
        if not items: return {}
        vals = [r.score for r in items]; lo, hi = min(vals), max(vals)
        return {r.chunk.chunk_id: (r.score-lo)/(hi-lo) if hi > lo else 1.0 for r in items}
    d, s = normalize(dense), normalize(sparse)
    lookup = {r.chunk.chunk_id:r.chunk for r in dense+sparse}
    scores = {}
    for key in set(d) | set(s):
        scores[key] = dense_weight*d.get(key,0.0) + (1-dense_weight)*s.get(key,0.0)
    return [RetrievalResult(lookup[k], scores[k], "weighted") for k in sorted(scores,key=scores.get,reverse=True)[:top_k]]

def mmr_search(query, chunks, vectors, embedder, top_k=5, fetch_k=20, diversity=0.35):
    candidates = dense_search(query, chunks, vectors, embedder, fetch_k)
    if not candidates: return []
    q = embedder.embed_query(query); q = q / max(np.linalg.norm(q), 1e-12)
    by_id = {c.chunk_id:i for i,c in enumerate(chunks)}
    chosen, remaining = [], list(candidates)
    while remaining and len(chosen) < top_k:
        best, best_score = None, -1e9
        for item in remaining:
            idx = by_id[item.chunk.chunk_id]
            relevance = float(vectors[idx] @ q / max(np.linalg.norm(vectors[idx]),1e-12))
            redundancy = max([float(vectors[idx] @ vectors[by_id[x.chunk.chunk_id]] /
                                max(np.linalg.norm(vectors[idx])*np.linalg.norm(vectors[by_id[x.chunk.chunk_id]]),1e-12))
                             for x in chosen], default=0.0)
            score = (1-diversity)*relevance - diversity*redundancy
            if score > best_score: best, best_score = item, score
        chosen.append(RetrievalResult(best.chunk, best_score, "mmr")); remaining.remove(best)
    return chosen

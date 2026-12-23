import math

def precision_at_k(retrieved_ids, relevant_ids, k):
    top = retrieved_ids[:k]
    return sum(x in relevant_ids for x in top) / max(k, 1)

def hit_rate_at_k(retrieved_ids, relevant_ids, k):
    return 1.0 if any(x in relevant_ids for x in retrieved_ids[:k]) else 0.0

def recall_at_k(retrieved_ids, relevant_ids, k):
    if not relevant_ids: return 0.0
    return sum(x in relevant_ids for x in retrieved_ids[:k]) / len(relevant_ids)

def reciprocal_rank(retrieved_ids, relevant_ids):
    for rank, item in enumerate(retrieved_ids, 1):
        if item in relevant_ids: return 1.0 / rank
    return 0.0

def ndcg_at_k(retrieved_ids, relevant_ids, k):
    dcg = sum((1.0 / math.log2(i+2)) for i,x in enumerate(retrieved_ids[:k]) if x in relevant_ids)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(i+2) for i in range(ideal_hits))
    return dcg / idcg if idcg else 0.0

def evaluate_retriever(pipeline, test_cases, method="hybrid_rrf", k=5):
    rows = []
    for case in test_cases:
        results = pipeline.retrieve(case["query"], method=method, top_k=k)
        ids = [r.chunk.chunk_id for r in results]
        relevant = set(case["relevant_chunk_ids"])
        rows.append({
            "query":case["query"],
            "precision_at_k":precision_at_k(ids,relevant,k),
            "recall_at_k":recall_at_k(ids,relevant,k),
            "hit_rate_at_k":hit_rate_at_k(ids,relevant,k),
            "mrr":reciprocal_rank(ids,relevant),
            "ndcg_at_k":ndcg_at_k(ids,relevant,k)
        })
    keys = ["precision_at_k","recall_at_k","hit_rate_at_k","mrr","ndcg_at_k"]
    return {"method":method,"k":k,"queries":rows,
            "average":{key:sum(r[key] for r in rows)/max(len(rows),1) for key in keys}}

from retrieval.evaluation import precision_at_k, recall_at_k, reciprocal_rank, ndcg_at_k, hit_rate_at_k

def test_retrieval_metrics():
    retrieved=["a","x","b"]; relevant={"a","b"}
    assert precision_at_k(retrieved,relevant,3)==2/3
    assert recall_at_k(retrieved,relevant,3)==1.0
    assert hit_rate_at_k(retrieved,relevant,3)==1.0
    assert hit_rate_at_k(["x"],relevant,1)==0.0
    assert reciprocal_rank(retrieved,relevant)==1.0
    assert 0 < ndcg_at_k(retrieved,relevant,3) <= 1.0

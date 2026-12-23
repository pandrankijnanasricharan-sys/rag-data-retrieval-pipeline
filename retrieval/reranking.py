from .models import RetrievalResult

class CrossEncoderReranker:
    """Optional sentence-transformers cross-encoder reranker. Model is loaded only when used."""
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("Install optional dependency sentence-transformers to use reranking.") from exc
        self.model=CrossEncoder(model_name)
    def rerank(self, query, results, top_k=5):
        if not results: return []
        pairs=[[query,r.chunk.text] for r in results]
        scores=self.model.predict(pairs)
        ranked=sorted(zip(results,scores),key=lambda x:float(x[1]),reverse=True)[:top_k]
        return [RetrievalResult(r.chunk,float(score),"cross_encoder") for r,score in ranked]

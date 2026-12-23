from retrieval.retrievers import bm25_search, reciprocal_rank_fusion, weighted_fusion
from retrieval.models import Chunk, RetrievalResult

def make_result(cid, text, score, method="dense"):
    c = Chunk(cid,"d","doc.txt",text,0)
    return RetrievalResult(c,score,method)

def test_bm25_finds_exact_keyword(pipeline, tmp_path):
    p=tmp_path/"facts.txt"
    p.write_text("FAISS is a library for efficient similarity search.\n\nBM25 is a sparse ranking algorithm.",encoding="utf-8")
    pipeline.ingest_file(p)
    results=pipeline.retrieve("BM25 sparse ranking",method="bm25",top_k=3)
    assert results and "BM25" in results[0].chunk.text

def test_dense_retrieval_returns_results(pipeline,tmp_path):
    p=tmp_path/"facts.txt"; p.write_text("Vector search compares embeddings. SQLite stores metadata.",encoding="utf-8")
    pipeline.ingest_file(p)
    assert pipeline.retrieve("vector search",method="dense",top_k=2)

def test_hybrid_rrf_returns_deduplicated_results():
    a=make_result("a","alpha",0.9); b=make_result("b","beta",0.8)
    fused=reciprocal_rank_fusion([[a,b],[b,a]],top_k=2)
    assert len(fused)==2 and fused[0].chunk.chunk_id in {"a","b"}

def test_weighted_fusion_respects_dense_weight():
    d=[make_result("a","alpha",0.9),make_result("b","beta",0.1)]
    s=[make_result("b","beta",10),make_result("a","alpha",1)]
    result=weighted_fusion(d,s,top_k=2,dense_weight=1.0)
    assert result[0].chunk.chunk_id=="a"

def test_parent_child_returns_parent_context(pipeline,tmp_path):
    p=tmp_path/"long.txt"
    p.write_text(("Retrieval systems use dense vectors and keyword matching. " * 40),encoding="utf-8")
    pipeline.ingest_file(p,chunk_size=300,overlap=30)
    result=pipeline.retrieve("dense vectors",method="parent_child",top_k=2)
    assert result and result[0].chunk.metadata["level"]=="parent"

def test_duplicate_file_is_skipped(pipeline,tmp_path):
    p=tmp_path/"same.txt"; p.write_text("same content",encoding="utf-8")
    first=pipeline.ingest_file(p); second=pipeline.ingest_file(p)
    assert first["added"] is True and second["added"] is False

def test_document_metadata_is_persisted(pipeline,tmp_path):
    p=tmp_path/"manual.md"; p.write_text("A retrieval pipeline returns relevant passages.",encoding="utf-8")
    pipeline.ingest_file(p)
    docs=pipeline.documents()
    assert docs and docs[0]["document_name"]=="manual.md"


def test_markdown_chunking_preserves_heading(pipeline,tmp_path):
    p=tmp_path/"guide.md"; p.write_text("# Overview\nRAG combines retrieval and generation.\n\n## Storage\nFAISS stores vectors.",encoding="utf-8")
    result=pipeline.ingest_file(p,chunk_strategy="markdown",chunk_size=300,overlap=20)
    assert result["chunks"] >= 1
    assert any("# Overview" in c.text or "## Storage" in c.text for c in pipeline.repo.chunks())

def test_semantic_chunking_falls_back_or_splits(pipeline,tmp_path):
    p=tmp_path/"semantic.txt"; p.write_text(("Dense retrieval compares vector embeddings. "*8)+("SQLite stores relational metadata. "*8),encoding="utf-8")
    result=pipeline.ingest_file(p,chunk_strategy="semantic",chunk_size=180,overlap=20)
    assert result["chunks"] >= 1

def test_multi_query_retrieval_offline(pipeline,tmp_path):
    p=tmp_path/"queries.txt"; p.write_text("BM25 is a sparse keyword retrieval ranking method. Vector search uses dense embeddings.",encoding="utf-8")
    pipeline.ingest_file(p)
    assert pipeline.retrieve("BM25 keyword ranking",method="multi_query",top_k=2)

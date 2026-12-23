import streamlit as st
from dotenv import load_dotenv
from retrieval import RetrievalPipeline
from retrieval.config import Settings

load_dotenv()
st.set_page_config(page_title="Data Retrieval Pipelines", page_icon="🔎", layout="wide")
st.title("🔎 Data Retrieval Pipelines")
st.caption("Compare dense, BM25, hybrid, MMR, multi-query, reranking and parent-child retrieval.")
pipeline = RetrievalPipeline()
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Ingest documents", "Retrieve", "Indexed documents", "Chunking Lab", "Retrieval Lab"])
with tab1:
    uploads = st.file_uploader("Upload PDF, DOCX, TXT or Markdown files", type=["pdf","docx","txt","md"], accept_multiple_files=True)
    strategy = st.selectbox("Chunking strategy", ["recursive","fixed","sentence","markdown","semantic"])
    size = st.slider("Chunk size", 200, 1500, 700, 50)
    overlap = st.slider("Overlap", 0, 250, 100, 10)
    if st.button("Ingest uploaded files", type="primary"):
        if not uploads: st.warning("Upload at least one document.")
        else:
            import tempfile, os
            for upload in uploads:
                suffix = "." + upload.name.split(".")[-1]
                with tempfile.NamedTemporaryFile(delete=False,suffix=suffix) as f:
                    f.write(upload.getvalue()); temp_path=f.name
                try: st.write(pipeline.ingest_file(temp_path,strategy,size,overlap) | {"original_name":upload.name})
                finally: os.unlink(temp_path)
with tab2:
    query = st.text_input("Ask a question or enter search terms")
    method = st.selectbox("Retrieval pipeline", ["hybrid_rrf","hybrid_weighted","dense","bm25","mmr","parent_child","multi_query","rerank"])
    top_k = st.slider("Top K",1,10,5)
    weight = st.slider("Dense weight (weighted fusion)",0.0,1.0,0.5,0.05)
    if st.button("Retrieve", type="primary", disabled=not query.strip()):
        results = pipeline.retrieve(query,method,top_k,weight)
        if not results: st.info("No results. Ingest documents first.")
        for rank,result in enumerate(results,1):
            with st.expander(f"[{rank}] {result.chunk.document_name} · {result.method} · {result.score:.4f}", expanded=rank==1):
                st.write(result.chunk.text)
                st.caption(f"Page: {result.chunk.page or 'N/A'} | Chunk: {result.chunk.chunk_id} | Parent: {result.chunk.parent_id or 'N/A'}")
        if st.button("Generate grounded Gemini answer", key="generate_answer"):
            st.json(pipeline.answer(query,method,top_k))
with tab3:
    docs = pipeline.documents()
    if docs: st.dataframe(docs, use_container_width=True)
    else: st.info("No documents indexed yet.")
st.sidebar.header("Available retrieval methods")
st.sidebar.markdown("- **Dense:** embedding similarity\n- **BM25:** keyword relevance\n- **Hybrid RRF:** rank fusion\n- **Hybrid weighted:** normalized score fusion\n- **MMR:** relevance + diversity\n- **Parent-child:** retrieve small child chunks, return parent context")
st.sidebar.caption("For semantic embeddings set EMBEDDING_PROVIDER=gemini and GEMINI_API_KEY in .env.")

with tab4:
    st.subheader("Chunking strategy comparison")
    sample_text = st.text_area("Paste a document excerpt", height=180, key="chunk_lab_text")
    lab_size = st.slider("Lab chunk size", 150, 1200, 500, 50, key="lab_size")
    if st.button("Compare chunking strategies", disabled=not sample_text.strip()):
        from retrieval.chunking import make_chunks
        from retrieval.embeddings import build_embedder
        from retrieval.config import Settings
        settings = Settings.from_env()
        embedder = build_embedder(settings)
        for strategy_name in ["fixed", "recursive", "sentence", "markdown", "semantic"]:
            children, parents = make_chunks([{"text": sample_text}], "lab", "pasted-text", strategy_name, lab_size, 60, embedder)
            with st.expander(f"{strategy_name.title()} · {len(parents)} parent chunks / {len(children)} child chunks"):
                for idx, chunk in enumerate(parents[:8], 1):
                    st.markdown(f"**Chunk {idx}** · {len(chunk.text)} characters")
                    st.write(chunk.text)
with tab5:
    st.subheader("Retrieval strategy comparison")
    lab_query = st.text_input("Enter a query to compare retrieval methods", key="retrieval_lab_query")
    lab_k = st.slider("Results per method", 1, 10, 3, key="retrieval_lab_k")
    if st.button("Run retrieval comparison", disabled=not lab_query.strip()):
        import pandas as pd
        comparison_methods = ["dense", "bm25", "hybrid_rrf", "hybrid_weighted", "mmr", "parent_child", "multi_query"]
        rows = []
        for candidate_method in comparison_methods:
            try:
                found = pipeline.retrieve(lab_query, candidate_method, lab_k)
                for rank, item in enumerate(found, 1):
                    rows.append({"method": candidate_method, "rank": rank, "document": item.chunk.document_name, "score": round(item.score, 4), "text": item.chunk.text[:300]})
            except Exception as exc:
                rows.append({"method": candidate_method, "rank": "ERROR", "document": "", "score": "", "text": str(exc)})
        if rows: st.dataframe(rows, use_container_width=True)
        else: st.info("No results. Ingest documents first.")

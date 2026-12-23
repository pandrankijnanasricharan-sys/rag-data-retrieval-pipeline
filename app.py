import streamlit as st
from dotenv import load_dotenv
from retrieval import RetrievalPipeline
from retrieval.config import Settings

load_dotenv()
st.set_page_config(page_title="Data Retrieval Pipelines", page_icon="🔎", layout="wide")
st.title("🔎 Data Retrieval Pipelines")
st.caption("Compare dense, sparse, hybrid, MMR and parent-child retrieval.")
pipeline = RetrievalPipeline()
tab1, tab2, tab3 = st.tabs(["Ingest documents", "Retrieve", "Indexed documents"])
with tab1:
    uploads = st.file_uploader("Upload PDF, DOCX, TXT or Markdown files", type=["pdf","docx","txt","md"], accept_multiple_files=True)
    strategy = st.selectbox("Chunking strategy", ["recursive","sentence","fixed"])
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
    method = st.selectbox("Retrieval pipeline", ["hybrid_rrf","hybrid_weighted","dense","bm25","mmr","parent_child"])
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

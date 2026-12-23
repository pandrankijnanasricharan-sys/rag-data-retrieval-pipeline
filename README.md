# Week 2 — Data Retrieval Pipelines

A modular Python project demonstrating and comparing multiple retrieval strategies for document question answering. It is designed as the retrieval-focused companion to a RAG ingestion project.

## Retrieval methods

| Method | How it works | Best suited for |
|---|---|---|
| Dense | Embedding similarity search | Semantic matches and paraphrases |
| Sparse (BM25) | Term-frequency / inverse-document-frequency ranking | Exact terms, names and technical keywords |
| Hybrid RRF | Combines dense and BM25 ranked lists using Reciprocal Rank Fusion | Balanced retrieval without score-scale assumptions |
| Hybrid weighted | Combines min-max normalized dense and BM25 scores | Tunable retrieval balance |
| MMR | Selects relevant but less redundant passages | Diverse context |
| Parent-child | Finds small child passages and returns their larger parent context | Precise matching with context preservation |

The project also includes retrieval evaluation metrics: Precision@K, Recall@K, MRR and NDCG@K.

## Architecture

1. Load PDF, DOCX, TXT or Markdown documents.
2. Split documents into parent passages and smaller child passages.
3. Create embeddings for child passages.
4. Persist chunk metadata and document records in SQLite; persist vectors in NumPy format.
5. Run one or more retrieval strategies.
6. Optionally generate a grounded Gemini answer with numbered source references.

## Project structure

```text
Week2_Data_Retrieval_Pipelines/
├── app.py
├── ingest.py
├── query.py
├── requirements.txt
├── .env.example
├── README.md
├── retrieval/
│   ├── config.py
│   ├── models.py
│   ├── loaders.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── storage.py
│   ├── retrievers.py
│   ├── pipeline.py
│   └── evaluation.py
├── tests/
├── data/sample/
└── docs/
```

## Windows setup (VS Code / PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

The default `hashing` embedding provider works offline and is intended for local demonstration and tests. It is a deterministic lexical baseline, **not a neural semantic embedding model**.

For Gemini embeddings and answer generation, edit `.env`:

```env
EMBEDDING_PROVIDER=gemini
GEMINI_API_KEY=your_key_here
EMBEDDING_DIMENSION=768
```

Never commit `.env` or share your API key. Keep it local.

## Run the project

Ingest the included sample:

```powershell
python ingest.py data/sample/knowledge_base.txt
```

Ingest a folder:

```powershell
python ingest.py path\to\documents --strategy recursive --chunk-size 700 --overlap 100
```

Start the UI:

```powershell
streamlit run app.py
```

Try the CLI:

```powershell
python query.py "How does BM25 work?" --method bm25
python query.py "How does hybrid retrieval combine results?" --method hybrid_rrf
python query.py "What is MMR?" --method mmr
python query.py "Explain parent child retrieval" --method parent_child
python query.py "What is dense retrieval?" --method hybrid_rrf --answer
```

## Running tests

```powershell
pytest -q
```

The tests use a deterministic offline embedding provider. They do not require a Gemini API key or network access.

## Evaluation metrics

- **Precision@K:** fraction of the top K retrieved results that are relevant.
- **Recall@K:** fraction of all relevant results found in the top K.
- **MRR:** reciprocal rank of the first relevant result.
- **NDCG@K:** ranking quality that rewards relevant results appearing earlier.

These metrics are implemented in `retrieval/evaluation.py`. For a meaningful evaluation, create a labeled test set with representative queries and relevant chunk IDs from your own documents.

## Notes and limitations

- Dense retrieval quality depends on the selected embedding provider. Use Gemini for semantic embeddings; the offline hashing provider is only a lightweight baseline.
- Dense search uses FAISS `IndexFlatIP` when `faiss-cpu` is installed; otherwise it falls back to NumPy cosine similarity. The fallback keeps Windows setup and offline tests simple. For a large production corpus, persist and reuse the FAISS index rather than rebuilding it for each query.
- BM25 is implemented directly in this project to keep scoring behavior transparent and avoid an extra dependency.
- Gemini API calls, live document parsing for every file format, and large-scale performance have to be verified in the target environment.
- This project demonstrates retrieval pipelines; it is not a production security-reviewed service.

## Reference

The project concepts are informed by the internship reference repository's RAG, recursive BM25 and parent-child examples. This implementation is independently organized and documented for the Week 2 task.

import argparse, json
from dotenv import load_dotenv
from retrieval import RetrievalPipeline

def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Query the retrieval pipelines.")
    parser.add_argument("query")
    parser.add_argument("--method", choices=["dense","bm25","hybrid_rrf","hybrid_weighted","mmr","parent_child","multi_query","rerank"], default="hybrid_rrf")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--dense-weight", type=float, default=0.5)
    parser.add_argument("--answer", action="store_true", help="Generate a grounded Gemini answer if API key is configured")
    args = parser.parse_args()
    pipeline = RetrievalPipeline()
    if args.answer:
        print(json.dumps(pipeline.answer(args.query,args.method,args.top_k),indent=2,ensure_ascii=False))
    else:
        for i,result in enumerate(pipeline.retrieve(args.query,args.method,args.top_k,args.dense_weight),1):
            print(f"\n[{i}] {result.chunk.document_name} | page={result.chunk.page} | score={result.score:.4f} | {result.method}")
            print(result.chunk.text)

if __name__ == "__main__":
    main()

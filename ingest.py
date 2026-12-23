import argparse
from dotenv import load_dotenv
from retrieval import RetrievalPipeline

def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Ingest documents into the retrieval store.")
    parser.add_argument("path", help="A file or directory to ingest")
    parser.add_argument("--strategy", choices=["fixed","recursive","sentence","markdown","semantic"], default="recursive")
    parser.add_argument("--chunk-size", type=int, default=700)
    parser.add_argument("--overlap", type=int, default=100)
    args = parser.parse_args()
    pipeline = RetrievalPipeline()
    from pathlib import Path
    target = Path(args.path)
    if target.is_dir():
        result = pipeline.ingest_folder(target, chunk_strategy=args.strategy, chunk_size=args.chunk_size, overlap=args.overlap)
    else:
        result = pipeline.ingest_file(target, chunk_strategy=args.strategy, chunk_size=args.chunk_size, overlap=args.overlap)
    print(result)

if __name__ == "__main__":
    main()

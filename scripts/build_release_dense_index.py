"""Build a fresh, provenance-tagged model index without touching the working indexes."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import PROJECT_ROOT, settings
from src.data.chunking import load_chunks
from src.embeddings.dense_embedder import DenseEmbedder
from src.indexing.provenance import chunk_ids, fingerprint, publish_completion


def validate_destination(destination, protected):
    for path in protected:
        if destination == path or destination.is_relative_to(path) or path.is_relative_to(destination):
            raise ValueError(f"Release index must be separate from {path}.")
    if destination.exists():
        raise ValueError(f"Release index destination already exists: {destination}. Use a fresh directory.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    destination = args.output.resolve()
    try:
        validate_destination(destination, {
            Path(settings.chroma_persist_dir).resolve(),
            (PROJECT_ROOT / "data/indexes/chroma").resolve(),
            (PROJECT_ROOT / "data/indexes/bm25").resolve(),
            (PROJECT_ROOT / "data/processed").resolve(),
        })
        source = PROJECT_ROOT / "data/processed/chunks.parquet"
        corpus_sha256 = fingerprint(source)
        chunks = load_chunks(source)
        expected = chunk_ids(chunks)
        dense = DenseEmbedder(model_name=args.model, persist_dir=str(destination),
                              require_provenance=True, corpus_sha256=corpus_sha256)
        if dense.model is None:
            raise RuntimeError(f"Embedding model {args.model!r} could not load; no hash fallback was indexed.")
        destination.mkdir(parents=True, exist_ok=False)
        dense.add_documents(chunks)
        identity = dense.check_provenance(expected_identity=f"sentence_transformers:{args.model}")
        publish_completion(destination, dense.collection, source, corpus_sha256, identity, expected)
        print(json.dumps({**dense.get_collection_stats(), "corpus_sha256": corpus_sha256}, indent=2))
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Release index build failed: {exc}\n")


if __name__ == "__main__":
    main()

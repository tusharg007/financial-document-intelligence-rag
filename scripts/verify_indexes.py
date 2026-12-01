"""Verify dense ChromaDB and BM25 indexes built from real SEC chunks."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import PROJECT_ROOT, settings
from src.embeddings.dense_embedder import CORPUS_HASH_KEY, EMBEDDING_IDENTITY_KEY, DenseEmbedder
from src.embeddings.sparse_embedder import SparseEmbedder
from src.indexing.provenance import chunk_ids, fingerprint, verify_collection_ids, verify_completion


def _dense_stats(chroma_dir: Path, expected_ids: set[str], corpus_sha256: str, require_complete: bool) -> dict:
    if not (chroma_dir / "chroma.sqlite3").is_file():
        return {
            "exists": False,
            "count": 0,
            "sample_metadata": {},
            "error": "Dense index database does not exist.",
        }
    count = 0
    exists = False
    try:
        collection = DenseEmbedder(persist_dir=str(chroma_dir)).collection
        if collection is None:
            raise ValueError(f"Dense collection {settings.chroma_collection_name!r} does not exist in {chroma_dir}.")
        exists = True
        count = collection.count()
        if require_complete:
            metadata = collection.metadata or {}
            identity = metadata.get(EMBEDDING_IDENTITY_KEY)
            if not identity or metadata.get(CORPUS_HASH_KEY) != corpus_sha256:
                raise ValueError("Selected release collection lacks matching embedding and corpus provenance.")
            verify_completion(chroma_dir, collection, corpus_sha256, identity, expected_ids)
        else:
            verify_collection_ids(collection, expected_ids)
        sample = collection.get(limit=1, include=["metadatas", "documents"])
        sample_metadata = {}
        if sample.get("metadatas"):
            sample_metadata = sample["metadatas"][0] or {}
        if sample.get("documents"):
            sample_metadata["content_preview"] = (sample["documents"][0] or "")[:240]
        return {
            "exists": True,
            "count": count,
            "sample_metadata": sample_metadata,
            "error": "",
        }
    except Exception as exc:
        return {"exists": exists, "count": count, "sample_metadata": {}, "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chroma-dir", type=Path, default=Path(settings.chroma_persist_dir))
    parser.add_argument("--require-complete", action="store_true", help="Require the release build completion marker.")
    args = parser.parse_args()
    processed_dir = PROJECT_ROOT / "data" / "processed"
    chunks_path = processed_dir / "chunks.parquet"
    bm25_path = PROJECT_ROOT / "data" / "indexes" / "bm25" / "bm25_index.pkl"
    chroma_dir = args.chroma_dir.resolve()

    if not chunks_path.exists():
        raise SystemExit(f"Missing chunks parquet: {chunks_path}")

    expected_ids = chunk_ids(pd.read_parquet(chunks_path, columns=["doc_id"]).to_dict(orient="records"))
    corpus_sha256 = fingerprint(chunks_path) if args.require_complete else ""
    sparse = SparseEmbedder(persist_path=str(bm25_path))
    bm25_reload_works = sparse.load_index()
    bm25_count = len(sparse.documents) if bm25_reload_works else 0
    dense = _dense_stats(chroma_dir, expected_ids, corpus_sha256, args.require_complete)

    sample_bm25_metadata = {}
    if bm25_reload_works and sparse.documents:
        doc = sparse.documents[0]
        sample_bm25_metadata = {
            k: v for k, v in doc.items()
            if k not in {"content"} and isinstance(v, (str, int, float, bool))
        }
        sample_bm25_metadata["content_preview"] = str(doc.get("content", ""))[:240]

    mismatches = []
    if dense["count"] != len(expected_ids):
        mismatches.append(f"dense index count {dense['count']} != chunks.parquet count {len(expected_ids)}")
    if bm25_count != len(expected_ids):
        mismatches.append(f"BM25 index count {bm25_count} != chunks.parquet count {len(expected_ids)}")
    if dense.get("error"):
        mismatches.append(f"dense index error: {dense['error']}")
    if not bm25_reload_works:
        mismatches.append("BM25 reload failed in fresh SparseEmbedder object")

    report = {
        "number of chunks in chunks.parquet": len(expected_ids),
        "number of dense-indexed chunks": dense["count"],
        "number of BM25-indexed chunks": bm25_count,
        "dense index exists": dense["exists"],
        "BM25 index exists": bm25_path.exists(),
        "BM25 reload works in fresh object": bm25_reload_works,
        "dense index location": str(chroma_dir),
        "BM25 index location": str(bm25_path),
        "sample dense indexed document metadata": dense["sample_metadata"],
        "sample BM25 indexed document metadata": sample_bm25_metadata,
        "mismatch between chunk count and index count": mismatches,
    }
    print(json.dumps(report, indent=2, default=str))
    if mismatches:
        raise SystemExit("Index verification failed.")


if __name__ == "__main__":
    main()

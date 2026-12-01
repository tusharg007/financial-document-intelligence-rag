"""Exact dense-index inventory checks and atomic release completion markers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


RELEASE_MARKER_NAME = "findoc-release-complete.json"


def fingerprint(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def chunk_ids(chunks) -> set[str]:
    ids = [row.get("doc_id") for row in chunks]
    if not ids or any(not isinstance(doc_id, str) or not doc_id.strip() for doc_id in ids):
        raise ValueError("Expected nonempty string document IDs in chunks.parquet.")
    expected = set(ids)
    if len(expected) != len(ids):
        raise ValueError("Duplicate document IDs in chunks.parquet.")
    return expected


def verify_collection_ids(collection, expected: set[str]) -> int:
    count = collection.count()
    if count != len(expected):
        raise ValueError(f"Dense index count {count} does not match parquet count {len(expected)}.")
    remaining = expected.copy()
    for offset in range(0, count, 1000):
        for doc_id in collection.get(limit=1000, offset=offset, include=[])["ids"]:
            if doc_id not in remaining:
                raise ValueError(f"Dense index has an unexpected or duplicate document ID: {doc_id!r}.")
            remaining.remove(doc_id)
    if remaining or collection.count() != count:
        raise ValueError("Dense index inventory is incomplete or changed during verification.")
    return count


def _marker(collection, corpus_sha256, identity, count) -> dict:
    return {
        "version": 1, "collection_id": str(collection.id), "collection_name": collection.name,
        "corpus_sha256": corpus_sha256, "embedding_identity": identity, "document_count": count,
    }


def publish_completion(directory, collection, source, corpus_sha256, identity, expected) -> None:
    count = verify_collection_ids(collection, expected)
    if fingerprint(source) != corpus_sha256:
        raise ValueError("Corpus changed during the index build.")
    destination = Path(directory) / RELEASE_MARKER_NAME
    data = _marker(collection, corpus_sha256, identity, count)
    temp = None
    try:
        with NamedTemporaryFile(dir=destination.parent, prefix=".release-",
                                delete=False, mode="w", encoding="utf-8") as handle:
            temp = Path(handle.name)
            json.dump(data, handle)
        temp.replace(destination)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def verify_completion(directory, collection, corpus_sha256, identity, expected) -> None:
    try:
        data = json.loads((Path(directory) / RELEASE_MARKER_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Dense release completion marker is missing or invalid; build a fresh release index.") from exc
    if data != _marker(collection, corpus_sha256, identity, len(expected)):
        raise ValueError("Dense release completion marker does not match the selected collection and corpus.")
    verify_collection_ids(collection, expected)

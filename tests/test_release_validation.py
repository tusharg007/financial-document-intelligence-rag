from types import SimpleNamespace

import pytest

from scripts.benchmark_grounding import check_model_stack, stats
from scripts.build_release_dense_index import validate_destination
from scripts.verify_indexes import _dense_stats
from src.embeddings.dense_embedder import CORPUS_HASH_KEY, EMBEDDING_IDENTITY_KEY, HASH_IDENTITY, DenseEmbedder
from src.indexing.provenance import RELEASE_MARKER_NAME, fingerprint, publish_completion
from src.retrieval.pipeline import RetrievalPipeline


def test_dense_provenance_survives_reopen_and_rejects_equal_dimension_mismatch(tmp_path):
    directory = str(tmp_path / "model_index")
    dense = DenseEmbedder(persist_dir=directory, corpus_sha256="corpus-a")
    dense._model = False
    assert dense.add_documents([{"doc_id": "one", "content": "Revenue grew.", "ticker": "AAPL"}]) == 1
    fresh = DenseEmbedder(persist_dir=directory, require_provenance=True, corpus_sha256="corpus-a")
    model = fresh._model = object()
    assert fresh.collection.metadata[EMBEDDING_IDENTITY_KEY] == "stable_hash:blake2b-v1:384"
    assert fresh.collection.metadata[CORPUS_HASH_KEY] == "corpus-a"
    assert fresh.search("Revenue")[0]["doc_id"] == "one"
    assert fresh._model is model and fresh.embedding_backend == "stable_hash"
    with pytest.raises(RuntimeError, match="Expected index backend"):
        fresh.check_provenance(expected_identity="sentence_transformers:another-model")
    fresh.corpus_sha256 = "corpus-b"
    with pytest.raises(RuntimeError, match="corpus fingerprint"):
        fresh.search("Revenue")


def test_unknown_index_requires_explicit_backend_and_stays_read_only(tmp_path, monkeypatch):
    monkeypatch.delenv("SEC_LEGACY_DENSE_BACKEND", raising=False)
    dense = DenseEmbedder(persist_dir=str(tmp_path / "legacy"))
    dense._model = object()
    dense.client.create_collection(dense.collection_name).add(
        ids=["one"], embeddings=[[1.0] * 384], documents=["Unmarked legacy document"],
    )
    with pytest.raises(RuntimeError, match="provenance is unknown"):
        dense.search("legacy")
    dense.legacy_backend = "stable_hash"
    assert dense.search("legacy")[0]["doc_id"] == "one"
    assert dense.embedding_backend == "stable_hash"
    with pytest.raises(RuntimeError, match="provenance is unknown"):
        dense.add_documents([{"doc_id": "two", "content": "Never append mixed vectors."}])
    dense.require_provenance = True
    with pytest.raises(RuntimeError, match="provenance is unknown"):
        dense.search("legacy")


def test_unknown_index_falls_back_to_bm25(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("SEC_LEGACY_DENSE_BACKEND", raising=False)
    dense = DenseEmbedder(persist_dir=str(tmp_path / "unknown"))
    dense.client.create_collection(dense.collection_name).add(ids=["dense"], embeddings=[[1.0] * 384])
    sparse = SimpleNamespace(index_exists=lambda: True, search=lambda *args, **kwargs: [
        {"doc_id": "sparse", "content": "Revenue grew", "score": 1.0},
    ])
    results = RetrievalPipeline(dense_embedder=dense, sparse_embedder=sparse, use_reranker=False).retrieve("Revenue")
    assert [row["doc_id"] for row in results] == ["sparse"]
    assert dense._model is None
    assert "provenance is unknown" in caplog.text


def test_fresh_collection_reads_do_not_interfere_with_first_write(tmp_path):
    directory = tmp_path / "fresh"
    dense = DenseEmbedder(persist_dir=str(directory))
    dense._model = False
    assert not dense.collection_exists()
    assert dense.search("Revenue") == []
    assert dense.get_collection_stats()["total_documents"] == 0
    assert not directory.exists()
    assert dense.client.list_collections() == []
    assert not dense.collection_exists()
    assert dense.client.list_collections() == []
    dense.add_documents([{"doc_id": "one", "content": "Revenue grew", "ticker": "AAPL"}])
    assert dense.collection.metadata[EMBEDDING_IDENTITY_KEY] == HASH_IDENTITY


def test_release_paths_and_fallback_rejection(tmp_path):
    existing = tmp_path / "indexes" / "chroma"
    for protected in (existing, existing.parent, existing / "child"):
        with pytest.raises(ValueError, match="must be separate"):
            validate_destination(protected, [existing])
    validate_destination(tmp_path / "indexes" / "candidate", [existing])
    assert stats([100, 200]) == {"samples": 2, "p50": 150.0, "p95": 195.0}


def test_release_preflight_requires_marker_and_exact_parquet_ids(tmp_path):
    source = tmp_path / "corpus"
    source.write_bytes(b"synthetic corpus")
    corpus = fingerprint(source)
    directory = tmp_path / "release"
    dense = DenseEmbedder(model_name="embedding", persist_dir=str(directory), corpus_sha256=corpus)
    dense._model = object()
    identity = "sentence_transformers:embedding"
    collection = dense.client.create_collection(
        dense.collection_name, metadata={EMBEDDING_IDENTITY_KEY: identity, CORPUS_HASH_KEY: corpus},
    )
    collection.add(ids=["one"], embeddings=[[1.0] * 384])
    sparse = SimpleNamespace(documents=[{"doc_id": "one"}, {"doc_id": "two"}])
    pipeline = SimpleNamespace(dense=dense, reranker=SimpleNamespace(model_name="intended", model=object()),
                               require_sparse_index=lambda: None, sparse=sparse)
    expected = {"one", "two"}

    with pytest.raises(ValueError, match="completion marker is missing"):
        check_model_stack(pipeline, "embedding", "intended", expected)
    with pytest.raises(ValueError, match="index count"):
        publish_completion(directory, collection, source, corpus, identity, expected)
    assert not (directory / RELEASE_MARKER_NAME).exists()

    collection.add(ids=["foreign"], embeddings=[[1.0] * 384])
    with pytest.raises(ValueError, match="unexpected or duplicate document ID"):
        publish_completion(directory, collection, source, corpus, identity, expected)
    assert not (directory / RELEASE_MARKER_NAME).exists()

    collection.delete(ids=["foreign"])
    collection.add(ids=["two"], embeddings=[[1.0] * 384])
    publish_completion(directory, collection, source, corpus, identity, expected)
    check_model_stack(pipeline, "embedding", "intended", expected)
    sparse.documents[1]["doc_id"] = "stale"
    with pytest.raises(ValueError, match="BM25 index document IDs do not match"):
        check_model_stack(pipeline, "embedding", "intended", expected)
    assert _dense_stats(directory, expected, corpus, True)["error"] == ""
    with pytest.raises(RuntimeError, match="immutable"):
        dense.add_documents([{"doc_id": "one", "content": "Do not replace."}])
    pipeline.reranker.model = None
    with pytest.raises(RuntimeError, match="fallback reranker"):
        check_model_stack(pipeline, "embedding", "intended", expected)
    collection.delete(ids=["two"])
    with pytest.raises(ValueError, match="index count"):
        check_model_stack(pipeline, "embedding", "intended", expected)
    assert _dense_stats(directory, expected, corpus, True)["count"] == 1

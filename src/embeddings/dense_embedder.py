"""
Dense embedding module using sentence-transformers and ChromaDB.

Provides vector storage and similarity search for financial documents.
"""
import os
import time
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import hashlib
import math
import re

from src.utils.logger import get_logger
from config.settings import settings
from src.indexing.provenance import RELEASE_MARKER_NAME

logger = get_logger("dense_embedder")

EMBEDDING_IDENTITY_KEY = "findoc_embedding_identity"
CORPUS_HASH_KEY = "findoc_corpus_sha256"
LEGACY_BACKEND_ENV = "SEC_LEGACY_DENSE_BACKEND"
HASH_IDENTITY = "stable_hash:blake2b-v1:384"


class DenseProvenanceError(RuntimeError):
    pass


class DenseEmbedder:
    """
    Dense embedding and retrieval using sentence-transformers + ChromaDB.
    
    Uses all-MiniLM-L6-v2 for fast, lightweight embeddings that run on CPU.
    Stores vectors in ChromaDB for persistent similarity search.
    """

    def __init__(
        self,
        model_name: str = None,
        collection_name: str = None,
        persist_dir: str = None,
        *,
        require_provenance: bool = False,
        corpus_sha256: Optional[str] = None,
    ):
        self.model_name = model_name or settings.embedding_model_id
        self.collection_name = collection_name or settings.chroma_collection_name
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        
        self._model = None
        self._client = None
        self._collection = None
        self.embedding_backend = "not_used"
        self.require_provenance = require_provenance
        self.corpus_sha256 = corpus_sha256
        self.legacy_backend = os.getenv(LEGACY_BACKEND_ENV, "").strip()

    @property
    def embedding_identity(self) -> str:
        if self.model is None:
            return HASH_IDENTITY
        return f"sentence_transformers:{self.model_name}"

    def check_provenance(self, *, writing: bool = False, expected_identity: str | None = None) -> str:
        collection = self._open_collection(writing=writing)
        if collection is None:
            raise DenseProvenanceError("Dense collection does not exist.")
        metadata = collection.metadata or {}
        stored = metadata.get(EMBEDDING_IDENTITY_KEY)
        if not stored:
            if writing or self.require_provenance or expected_identity or not self.legacy_backend:
                raise DenseProvenanceError(
                    "Dense index embedding provenance is unknown. Rebuild it or, for ordinary reads only, "
                    f"set {LEGACY_BACKEND_ENV} to its known backend ('stable_hash' or 'sentence_transformers:<model>')."
                )
            stored = HASH_IDENTITY if self.legacy_backend == "stable_hash" else self.legacy_backend
        if self.corpus_sha256 and metadata.get(CORPUS_HASH_KEY) != self.corpus_sha256:
            raise DenseProvenanceError("Dense index corpus fingerprint does not match chunks.parquet.")
        if expected_identity and stored != expected_identity:
            raise DenseProvenanceError(f"Expected index backend {expected_identity!r}, found {stored!r}.")
        if stored == HASH_IDENTITY:
            return HASH_IDENTITY
        configured = f"sentence_transformers:{self.model_name}"
        if stored != configured or self.model is None:
            raise DenseProvenanceError(f"Dense index uses {stored!r}, which the configured model {self.model_name!r} cannot serve.")
        return configured

    @property
    def model(self):
        """Lazy-load the sentence-transformer model."""
        if self._model is False:
            return None
        if self._model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            start = time.time()
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            except Exception as e:
                logger.warning(
                    "Dense embedding model unavailable (%s); using deterministic "
                    "stable-hash dense embeddings for local indexing.", e
                )
                self.embedding_backend = "stable_hash"
                self._model = False
                return None
            elapsed = time.time() - start
            logger.info(f"Model loaded in {elapsed:.2f}s")
        return self._model

    def _stable_hash_embed(self, text: str, dimension: int = 384) -> List[float]:
        """Create a deterministic dense vector without downloading model weights."""
        vector = [0.0] * dimension
        tokens = re.findall(r"\b[\w\-]+\b", (text or "").lower())
        if not tokens:
            return vector
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vector))
        if norm:
            vector = [v / norm for v in vector]
        return vector

    @property
    def client(self):
        """Lazy-load ChromaDB client."""
        if self._client is None:
            try:
                import chromadb
                from chromadb.config import Settings as ChromaSettings
            except Exception as e:
                raise RuntimeError(
                    "ChromaDB import failed. Install compatible chromadb and "
                    "OpenTelemetry dependencies. Original error: "
                    f"{e}"
                ) from e
            
            Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=self.persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False)
            )
            logger.info(f"ChromaDB initialized at {self.persist_dir}")
        return self._client

    @property
    def collection(self):
        """Open an existing collection without creating it."""
        return self._open_collection()

    def _open_collection(self, *, writing: bool = False):
        if self._collection is None:
            if not writing and self._client is None and not (Path(self.persist_dir) / "chroma.sqlite3").is_file():
                return None
            client = self.client
            from chromadb.errors import NotFoundError

            try:
                self._collection = client.get_collection(self.collection_name)
            except NotFoundError:
                if not writing:
                    return None
                metadata = {"hnsw:space": "cosine", EMBEDDING_IDENTITY_KEY: self.embedding_identity}
                if self.corpus_sha256:
                    metadata[CORPUS_HASH_KEY] = self.corpus_sha256
                self._collection = client.get_or_create_collection(name=self.collection_name, metadata=metadata)
            logger.info(
                f"Collection '{self.collection_name}' has "
                f"{self._collection.count()} documents"
            )
        return self._collection

    def embed_texts(self, texts: List[str], *, identity: str | None = None) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embedding vectors
        """
        if not texts:
            return []
        
        start = time.time()
        model = None if identity == HASH_IDENTITY else self.model
        if model is None:
            self.embedding_backend = "stable_hash"
            embeddings = [self._stable_hash_embed(text) for text in texts]
            elapsed = time.time() - start
            logger.info(
                "Embedded %s texts with stable-hash fallback in %.2fs",
                len(texts),
                elapsed,
            )
            return embeddings
        self.embedding_backend = "sentence_transformers"
        embeddings = model.encode(
            texts,
            show_progress_bar=len(texts) > 10,
            batch_size=32,
            normalize_embeddings=True
        )
        elapsed = time.time() - start
        logger.info(f"Embedded {len(texts)} texts in {elapsed:.2f}s")
        
        return embeddings.tolist()

    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        batch_size: int = 100
    ) -> int:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of document dicts with 'content' and metadata
            batch_size: Number of documents to process at once
            
        Returns:
            Number of documents added
        """
        if not documents:
            return 0

        if (Path(self.persist_dir) / RELEASE_MARKER_NAME).exists():
            raise RuntimeError("Completed release index is immutable; build into a fresh directory.")
        identity = self.check_provenance(writing=True)
        total_added = 0
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            
            ids = [doc.get("doc_id", f"doc_{i+j}") for j, doc in enumerate(batch)]
            texts = [doc["content"] for doc in batch]
            
            # Build metadata (ChromaDB only supports str, int, float, bool)
            metadatas = []
            for doc in batch:
                meta = {}
                for key, value in doc.items():
                    if key in ("content", "doc_id"):
                        continue
                    if isinstance(value, (str, int, float, bool)):
                        meta[key] = value
                metadatas.append(meta)

            # Generate embeddings
            embeddings = self.embed_texts(texts, identity=identity)
            if not embeddings or len(embeddings) != len(texts):
                raise RuntimeError(
                    f"Embedding generation failed for batch starting at {i}; "
                    f"expected {len(texts)} vectors, got {len(embeddings)}"
                )

            # Upsert to ChromaDB
            self.collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas
            )
            
            total_added += len(batch)
            logger.info(f"Added batch {i//batch_size + 1}: {len(batch)} documents")

        logger.info(f"Total documents in collection: {self.collection.count()}")
        return total_added

    def search(
        self,
        query: str,
        top_k: int = None,
        where: Dict = None,
        where_document: Dict = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents.
        
        Args:
            query: Search query text
            top_k: Number of results to return
            where: Metadata filter (ChromaDB format)
            where_document: Document content filter
            
        Returns:
            List of matching documents with scores
        """
        top_k = top_k or settings.dense_top_k
        collection = self.collection
        count = collection.count() if collection is not None else 0
        if not count:
            return []
        identity = self.check_provenance()
        
        embeddings = self.embed_texts([query], identity=identity)
        if not embeddings:
            return []
        query_embedding = embeddings[0]
        
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, count),
            "include": ["documents", "metadatas", "distances"]
        }
        
        if where:
            kwargs["where"] = where
        if where_document:
            kwargs["where_document"] = where_document

        results = collection.query(**kwargs)

        documents = []
        if results and results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                doc = {
                    "doc_id": results["ids"][0][i],
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": 1 - results["distances"][0][i],  # Convert distance to similarity
                    "retrieval_type": "dense"
                }
                documents.append(doc)

        logger.info(f"Dense search returned {len(documents)} results for: {query[:50]}...")
        return documents

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store."""
        collection = self.collection
        count = collection.count() if collection is not None else 0
        return {
            "total_documents": count,
            "collection_name": self.collection_name,
            "embedding_model": self.model_name,
            "embedding_backend": self.embedding_backend,
            "persist_dir": self.persist_dir,
        }

    def clear_collection(self):
        """Delete all documents from the collection."""
        try:
            self.client.delete_collection(self.collection_name)
            self._collection = None
            logger.info(f"Cleared collection '{self.collection_name}'")
        except Exception as e:
            logger.error(f"Error clearing collection: {e}")

    def collection_exists(self) -> bool:
        """Check if the collection has documents."""
        try:
            collection = self.collection
            return collection is not None and collection.count() > 0
        except Exception:
            return False


# Singleton embedder
_embedder = None

def get_dense_embedder() -> DenseEmbedder:
    """Get the global DenseEmbedder instance."""
    global _embedder
    if _embedder is None:
        _embedder = DenseEmbedder()
    return _embedder

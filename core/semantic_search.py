"""Semantic search helper using sentence-transformers multilingual embeddings.

This module provides `SemanticSearcher`, a light wrapper around a
`SentenceTransformer` model that encodes documents and performs cosine
similarity-based ranking for cross-lingual queries (English / Amharic).

Example integration (toggle between keyword and semantic search):

    from core.semantic_search import SemanticSearcher
    semantic = SemanticSearcher(model_name='paraphrase-multilingual-MiniLM-L12-v2')
    semantic.encode_documents([{'id': 1, 'text': 'Hello world'}, {'id': 2, 'text': 'ሰላም ልዑል'}])
    results = semantic.semantic_search('hello', top_k=5)

You can combine this with the existing TF-IDF/BM25 pipeline by calling
`IRCore.compute_bm25()` when the user picks 'Keyword Search' and
`SemanticSearcher.semantic_search()` when 'Semantic Search' is selected.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class SemanticSearcher:
    """Perform multilingual semantic search using sentence-transformers.

    The implementation is intentionally small and focused:
    - model is loaded lazily and reused
    - embeddings are normalized for fast dot-product similarity
    """

    _models: Dict[str, object] = {}

    def __init__(
        self,
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        min_similarity: float = 0.0,
        cache_dir: str = "semantic_cache",
    ):
        """Create a SemanticSearcher.

        Args:
            model_name: name or path of the sentence-transformers model.
        Raises:
            RuntimeError: if sentence-transformers is not installed.
        """
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except Exception as exc:  # pragma: no cover - environment dependent
            logger.exception("sentence-transformers is required for semantic search")
            raise RuntimeError("sentence-transformers package is required") from exc

        # Load models lazily and reuse only by exact model name.
        if model_name not in SemanticSearcher._models:
            try:
                SemanticSearcher._models[model_name] = SentenceTransformer(model_name)
                logger.info("Loaded SentenceTransformer model '%s'", model_name)
            except Exception:
                # re-raise with context
                logger.exception("Failed to load model %s", model_name)
                raise

        self.model_name = model_name
        self.model = SemanticSearcher._models[model_name]
        self.min_similarity = float(min_similarity)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.ids: List[int] = []
        self.docs: Dict[int, Dict] = {}
        self._doc_text_hashes: Dict[int, str] = {}
        self.embeddings: Optional[np.ndarray] = None

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vec, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vec / norms

    @staticmethod
    def _doc_text(d: Dict) -> str:
        if "text" in d:
            return str(d["text"])
        title = str(d.get("title", ""))
        content = str(d.get("content", ""))
        return f"{title}\n{content}".strip()

    @staticmethod
    def _text_hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _cache_path(self) -> Path:
        safe_model = self.model_name.replace("/", "_")
        return self.cache_dir / f"{safe_model}.npz"

    def _documents_signature(self, ids: List[int], text_hashes: Dict[int, str]) -> str:
        payload = {"ids": ids, "text_hashes": {str(i): text_hashes[i] for i in ids}}
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _persist_embeddings(self) -> None:
        if self.embeddings is None or not self.ids:
            return

        signature = self._documents_signature(self.ids, self._doc_text_hashes)
        metadata = {
            "model_name": self.model_name,
            "ids": self.ids,
            "doc_text_hashes": {str(k): v for k, v in self._doc_text_hashes.items()},
            "signature": signature,
        }
        np.savez_compressed(
            self._cache_path(),
            embeddings=self.embeddings,
            ids=np.array(self.ids, dtype=np.int64),
            metadata=json.dumps(metadata, ensure_ascii=True),
        )

    def load_cached_embeddings(self, docs: Iterable[Dict]) -> bool:
        path = self._cache_path()
        if not path.exists():
            return False

        requested_docs: Dict[int, Dict] = {}
        requested_hashes: Dict[int, str] = {}
        for d in docs:
            if not isinstance(d, dict) or "id" not in d:
                continue
            doc_id = int(d["id"])
            requested_docs[doc_id] = d
            requested_hashes[doc_id] = self._text_hash(self._doc_text(d))

        requested_ids = sorted(requested_docs)
        requested_signature = self._documents_signature(requested_ids, requested_hashes)

        try:
            loaded = np.load(path, allow_pickle=False)
            metadata = json.loads(str(loaded["metadata"].item()))
            if metadata.get("model_name") != self.model_name:
                return False
            if metadata.get("signature") != requested_signature:
                return False

            ids = [int(i) for i in loaded["ids"].tolist()]
            embeddings = np.array(loaded["embeddings"], dtype=np.float32)
            if embeddings.shape[0] != len(ids):
                return False

            self.ids = ids
            self.embeddings = embeddings
            self.docs = requested_docs
            self._doc_text_hashes = {int(k): v for k, v in metadata.get("doc_text_hashes", {}).items()}
            return True
        except Exception:
            logger.exception("Failed to load semantic embedding cache from %s", path)
            return False

    def encode_documents(self, docs: Iterable[Dict], incremental: bool = False) -> None:
        """Encode a collection of documents.

        Args:
            docs: iterable of dict-like objects with 'id' and 'text' keys.
        """
        incoming_docs: Dict[int, Dict] = {}
        incoming_text: Dict[int, str] = {}
        incoming_hashes: Dict[int, str] = {}
        for d in docs:
            if not isinstance(d, dict):
                continue
            if "id" not in d:
                continue
            doc_id = int(d["id"])
            text = self._doc_text(d)
            incoming_docs[doc_id] = d
            incoming_text[doc_id] = text
            incoming_hashes[doc_id] = self._text_hash(text)

        if not incoming_docs:
            if not incremental:
                self.embeddings = None
                self.ids = []
                self.docs = {}
                self._doc_text_hashes = {}
            return

        if incremental and self.embeddings is not None and self.ids:
            existing_index = {doc_id: idx for idx, doc_id in enumerate(self.ids)}
            new_items: List[str] = []
            new_ids: List[int] = []

            embeddings = np.array(self.embeddings, dtype=np.float32, copy=True)
            docs_map = dict(self.docs)
            text_hashes = dict(self._doc_text_hashes)

            for doc_id, text in incoming_text.items():
                docs_map[doc_id] = incoming_docs[doc_id]
                current_hash = incoming_hashes[doc_id]
                previous_hash = text_hashes.get(doc_id)

                if doc_id in existing_index and previous_hash == current_hash:
                    continue

                if doc_id in existing_index:
                    try:
                        emb = self.model.encode([text], convert_to_numpy=True, show_progress_bar=False)
                    except Exception as exc:  # pragma: no cover - external model
                        logger.exception("Failed to encode updated document")
                        raise RuntimeError("Encoding failed") from exc
                    emb = self._normalize(np.array(emb, dtype=np.float32))
                    embeddings[existing_index[doc_id]] = emb[0]
                    text_hashes[doc_id] = current_hash
                else:
                    new_items.append(text)
                    new_ids.append(doc_id)
                    text_hashes[doc_id] = current_hash

            if new_items:
                try:
                    new_emb = self.model.encode(new_items, convert_to_numpy=True, show_progress_bar=False)
                except Exception as exc:  # pragma: no cover - external model
                    logger.exception("Failed to encode incremental documents")
                    raise RuntimeError("Encoding failed") from exc
                new_emb = self._normalize(np.array(new_emb, dtype=np.float32))
                embeddings = np.vstack([embeddings, new_emb])
                self.ids.extend(new_ids)

            self.embeddings = embeddings
            self.docs = docs_map
            self._doc_text_hashes = text_hashes
            self._persist_embeddings()
            return

        ordered_ids = sorted(incoming_docs)
        items = [incoming_text[doc_id] for doc_id in ordered_ids]

        # Fast path for restart scenarios: load cache only when fully compatible.
        if self.load_cached_embeddings([incoming_docs[doc_id] for doc_id in ordered_ids]):
            return

        try:
            emb = self.model.encode(items, convert_to_numpy=True, show_progress_bar=False)
        except Exception as exc:  # pragma: no cover - external model
            logger.exception("Failed to encode documents")
            raise RuntimeError("Encoding failed") from exc

        emb = self._normalize(np.array(emb, dtype=np.float32))

        self.embeddings = emb
        self.ids = ordered_ids
        self.docs = {doc_id: incoming_docs[doc_id] for doc_id in ordered_ids}
        self._doc_text_hashes = {doc_id: incoming_hashes[doc_id] for doc_id in ordered_ids}
        self._persist_embeddings()

    def semantic_search(self, query: str, top_k: int = 10, min_similarity: Optional[float] = None) -> List[Dict]:
        """Search the indexed documents with a textual query.

        Args:
            query: the textual query (English or Amharic).
            top_k: number of top results to return.

        Returns:
            A list of dicts: [{ 'id': int, 'score': float, 'doc': dict }, ...]
        """
        if self.embeddings is None or not len(self.ids):
            return []

        if not isinstance(query, str) or not query.strip():
            return []

        try:
            q_emb = self.model.encode([query], convert_to_numpy=True, show_progress_bar=False)
        except Exception as exc:  # pragma: no cover - external model
            logger.exception("Failed to encode query")
            raise RuntimeError("Query encoding failed") from exc

        q_emb = self._normalize(np.array(q_emb, dtype=np.float32))

        # cosine similarity via dot product (embeddings normalized)
        scores = np.dot(self.embeddings, q_emb[0])
        threshold = self.min_similarity if min_similarity is None else float(min_similarity)

        # Filter poor matches before top-k ranking.
        filtered = [(i, float(score)) for i, score in enumerate(scores.tolist()) if score >= threshold and score >= 0.0]
        filtered.sort(key=lambda item: item[1], reverse=True)

        results: List[Dict] = []
        for i, score in filtered[:top_k]:
            doc_id = self.ids[i]
            results.append({"id": doc_id, "score": score, "doc": self.docs.get(doc_id)})

        return results


__all__ = ["SemanticSearcher"]

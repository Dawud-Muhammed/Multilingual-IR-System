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

import logging
from typing import Dict, Iterable, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class SemanticSearcher:
    """Perform multilingual semantic search using sentence-transformers.

    The implementation is intentionally small and focused:
    - model is loaded lazily and reused
    - embeddings are normalized for fast dot-product similarity
    """

    _model = None

    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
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

        # initialize model lazily at the class level to avoid repeated loads
        if SemanticSearcher._model is None:
            try:
                SemanticSearcher._model = SentenceTransformer(model_name)
                logger.info("Loaded SentenceTransformer model '%s'", model_name)
            except Exception:
                # re-raise with context
                logger.exception("Failed to load model %s", model_name)
                raise

        self.model = SemanticSearcher._model
        self.ids: List[int] = []
        self.docs: Dict[int, Dict] = {}
        self.embeddings: Optional[np.ndarray] = None

    def encode_documents(self, docs: Iterable[Dict]) -> None:
        """Encode a collection of documents.

        Args:
            docs: iterable of dict-like objects with 'id' and 'text' keys.
        """
        items = []
        ids = []
        for d in docs:
            if not isinstance(d, dict):
                continue
            if "id" not in d or "text" not in d:
                continue
            ids.append(int(d["id"]))
            items.append(str(d["text"]))
            self.docs[int(d["id"])] = d

        if not items:
            self.embeddings = None
            self.ids = []
            return

        try:
            emb = self.model.encode(items, convert_to_numpy=True, show_progress_bar=False)
        except Exception as exc:  # pragma: no cover - external model
            logger.exception("Failed to encode documents")
            raise RuntimeError("Encoding failed") from exc

        # normalize embeddings
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        emb = emb / norms

        self.embeddings = emb
        self.ids = ids

    def semantic_search(self, query: str, top_k: int = 10) -> List[Dict]:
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

        q_norm = np.linalg.norm(q_emb, axis=1, keepdims=True)
        q_norm[q_norm == 0] = 1.0
        q_emb = q_emb / q_norm

        # cosine similarity via dot product (embeddings normalized)
        scores = np.dot(self.embeddings, q_emb[0])
        # flatten and get top_k
        idx = np.argsort(-scores)[:top_k]
        results: List[Dict] = []
        for i in idx:
            doc_id = self.ids[i]
            score = float(scores[i])
            results.append({"id": doc_id, "score": score, "doc": self.docs.get(doc_id)})

        return results


__all__ = ["SemanticSearcher"]

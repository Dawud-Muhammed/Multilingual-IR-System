import logging
from math import log
from typing import Dict, Iterable, List, Tuple

from core.indexing import InvertedIndex


logger = logging.getLogger(__name__)


def compute_tf_idf_scores(index: InvertedIndex, query_tokens: Iterable[str]) -> Dict[int, float]:
    scores: Dict[int, float] = {}
    for term in query_tokens:
        idf = index.idf(term)
        postings = index.postings.get(term, {})
        for doc_id, tf in postings.items():
            scores[doc_id] = scores.get(doc_id, 0.0) + tf * idf
    return scores


def compute_bm25_scores(
    index: InvertedIndex,
    query_tokens: Iterable[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> Dict[int, float]:
    scores: Dict[int, float] = {}
    avgdl = index.average_document_length() or 1.0
    query_terms = list(query_tokens)

    for term in query_terms:
        postings = index.postings.get(term, {})
        if not postings:
            continue
        df = len(postings)
        idf = log((index.document_count - df + 0.5) / (df + 0.5) + 1)
        for doc_id, tf in postings.items():
            doc_len = index.doc_lengths.get(doc_id, 0)
            norm = tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avgdl))
            scores[doc_id] = scores.get(doc_id, 0.0) + idf * norm

    return scores


def rank_documents(scores: Dict[int, float], top_k: int = 10) -> List[Tuple[int, float]]:
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]

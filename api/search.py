import logging
import os
import re
from collections import defaultdict

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from core.indexing import build_index
from core.language_detection import detect_language
from core.preprocessing import preprocess_text
from core.retrieval import compute_bm25_scores, compute_tf_idf_scores, rank_documents
from core.semantic_search import SemanticSearcher
from core.translation import translate_text
from database import get_db
from models.document_model import Document


logger = logging.getLogger(__name__)
router = APIRouter()
DEFAULT_SEMANTIC_MODEL = os.getenv("SEMANTIC_MODEL_NAME", "paraphrase-multilingual-MiniLM-L12-v2")
DEFAULT_SEMANTIC_MIN_SIMILARITY = float(os.getenv("SEMANTIC_MIN_SIMILARITY", "0.05"))


def _load_documents(db: Session):
    return db.query(Document).all()


def _clean_content_for_frontend(text: str) -> str:
    if not text:
        return ""
    # Remove C0 and C1 control characters except for common whitespace (tab/newline/carriage)
    # This preserves all Unicode characters including Ge'ez range (\u1200-\u137F).
    cleaned = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F]+', ' ', text)
    # Normalize whitespace
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned


def _build_search_index(documents):
    tokenized_documents = {}
    for document in documents:
        tokenized_documents[document.id] = preprocess_text(document.content, document.language)
    return build_index(tokenized_documents)


def _build_result_payload(doc, score: float):
    cleaned = _clean_content_for_frontend(doc.content)
    return {
        "id": doc.id,
        "title": doc.title,
        "language": doc.language,
        "source": doc.source,
        "score": score,
        "snippet": cleaned[:240],
        "content": cleaned,
    }


@router.get("/search")
def search(
    q: str = Query(..., min_length=1),
    ranking: str = Query("bm25", pattern="^(bm25|tfidf|semantic)$"),
    top_k: int = Query(10, ge=1, le=50),
    min_similarity: float = Query(DEFAULT_SEMANTIC_MIN_SIMILARITY, ge=-1.0, le=1.0),
    db: Session = Depends(get_db),
):
    try:
        detected_language = detect_language(q)
        documents = _load_documents(db)
        if not documents:
            return {
                "query": q,
                "detected_language": detected_language,
                "results": [],
                "message": "No documents available",
            }

        document_lookup = {doc.id: doc for doc in documents}

        if ranking == "semantic":
            semantic_docs = [
                {
                    "id": doc.id,
                    "text": f"{doc.title or ''}\n{doc.content or ''}".strip(),
                    "title": doc.title,
                    "content": doc.content,
                    "language": doc.language,
                    "source": doc.source,
                }
                for doc in documents
            ]
            searcher = SemanticSearcher(
                model_name=DEFAULT_SEMANTIC_MODEL,
                min_similarity=min_similarity,
            )
            searcher.encode_documents(semantic_docs)
            semantic_ranked = searcher.semantic_search(q, top_k=top_k, min_similarity=min_similarity)
            results = []
            for hit in semantic_ranked:
                doc = document_lookup.get(hit["id"])
                if doc is None:
                    continue
                results.append(_build_result_payload(doc, float(hit["score"])))

            return {
                "query": q,
                "detected_language": detected_language,
                "ranking": ranking,
                "results": results,
            }

        index = _build_search_index(documents)

        query_by_language = {detected_language: q}
        if detected_language == "en":
            query_by_language["am"] = translate_text(q, "am")
        elif detected_language == "am":
            query_by_language["en"] = translate_text(q, "en")

        scores = defaultdict(float)
        for language, translated_query in query_by_language.items():
            query_tokens = preprocess_text(translated_query, language if language in {"en", "am"} else detected_language)
            if ranking == "tfidf":
                language_scores = compute_tf_idf_scores(index, query_tokens)
            else:
                language_scores = compute_bm25_scores(index, query_tokens)

            for doc_id, score in language_scores.items():
                scores[doc_id] += score

        ranked = rank_documents(scores, top_k=top_k)
        results = [_build_result_payload(document_lookup[doc_id], score) for doc_id, score in ranked]

        return {
            "query": q,
            "detected_language": detected_language,
            "ranking": ranking,
            "results": results,
        }
    except Exception as exc:
        logger.exception("Search failed: %s", exc)
        raise HTTPException(status_code=500, detail="Search failed") from exc

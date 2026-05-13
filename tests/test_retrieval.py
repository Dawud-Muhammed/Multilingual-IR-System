from core.indexing import build_index
from core.retrieval import compute_bm25_scores, compute_tf_idf_scores


def test_retrieval_scores_documents():
    index = build_index({1: ["search", "engine", "search"], 2: ["other", "text"]})
    tfidf = compute_tf_idf_scores(index, ["search"])
    bm25 = compute_bm25_scores(index, ["search"])
    assert tfidf[1] > 0
    assert bm25[1] > 0

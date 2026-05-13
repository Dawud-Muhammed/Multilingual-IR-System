from typing import Dict, Iterable, List, Sequence


def precision_at_k(retrieved: Sequence[int], relevant: Iterable[int], k: int) -> float:
    relevant_set = set(relevant)
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    return sum(1 for doc_id in top_k if doc_id in relevant_set) / len(top_k)


def recall(retrieved: Sequence[int], relevant: Iterable[int]) -> float:
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    return sum(1 for doc_id in retrieved if doc_id in relevant_set) / len(relevant_set)


def evaluate_queries(results: Dict[str, List[int]], relevance: Dict[str, List[int]], k: int = 10) -> Dict[str, float]:
    precisions = []
    recalls = []

    for query_id, retrieved in results.items():
        relevant = relevance.get(query_id, [])
        precisions.append(precision_at_k(retrieved, relevant, k))
        recalls.append(recall(retrieved[:k], relevant))

    return {
        "precision_at_k": sum(precisions) / len(precisions) if precisions else 0.0,
        "recall": sum(recalls) / len(recalls) if recalls else 0.0,
    }

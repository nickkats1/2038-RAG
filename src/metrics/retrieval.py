import numpy as np

def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """
    Proportion of relevant chunks found in the top-k.
    For a single relevant chunk per question: returns 0 or 1.
    For multiple relevant chunks (multi-hop): returns the proportion retrieved.
    """
    top_k = set(retrieved_ids[:k])
    if not relevant_ids:
        return 0.0
    return len(top_k & relevant_ids) / len(relevant_ids)




def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """Compute reciprocal rank for a single query."""
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0

def mean_reciprocal_rank(queries: list[dict]) -> float:
    """Compute MRR across multiple queries.

    Each query dict has 'retrieved' (list) and 'relevant' (set).
    """
    rr_scores = [
        reciprocal_rank(q["retrieved"], q["relevant"])
        for q in queries
    ]
    return sum(rr_scores) / len(rr_scores)





def dcg_at_k(relevance_scores: list[float], k: int) -> float:
    """Compute DCG@k."""
    scores = np.array(relevance_scores[:k])
    positions = np.arange(1, len(scores) + 1)
    return np.sum(scores / np.log2(positions + 1))


def ndcg_at_k(retrieved_relevance: list[float], k: int, n_relevant: int) -> float:
    """Compute NDCG@k for binary relevance.

    Args:
        retrieved_relevance: 1.0 or 0.0 per result, in retrieval order.
        k: Number of top results to consider.
        n_relevant: How many relevant items exist, whether or not they were retrieved.
    """
    ideal_dcg = dcg_at_k([1.0] * min(k, n_relevant), k)
    if ideal_dcg == 0:
        return 0.0
    return dcg_at_k(retrieved_relevance, k) / ideal_dcg

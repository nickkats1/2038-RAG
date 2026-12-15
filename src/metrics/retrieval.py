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


def ndcg_at_k(retrieved_relevance: list[float], k: int) -> float:
    """Compute NDCG@k.

    Args:
        retrieved_relevance: Relevance scores in retrieval order.
            e.g., [3, 0, 2, 1] means the first result has relevance 3,
            second has 0, third has 2, fourth has 1.
        k: Number of top results to consider.
    """
    actual_dcg = dcg_at_k(retrieved_relevance, k)
    ideal_order = sorted(retrieved_relevance, reverse=True)
    ideal_dcg = dcg_at_k(ideal_order, k)

    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg






def evaluate_retrieval_dataset(
    eval_dataset: list[dict],
    retriever,
    k: int,
) -> dict:
    """
    eval_dataset: list of dicts with 'question' and 'relevant_chunk_ids'.
    retriever: your retriever with an invoke() method that returns Documents.
    """
    recall_scores = []
    failures = []

    for sample in eval_dataset:
        results = retriever.invoke(sample["question"])
        retrieved_ids = [doc.metadata["chunk_id"] for doc in results[:k]]
        relevant_ids = set(sample["relevant_chunk_ids"])

        score = recall_at_k(retrieved_ids, relevant_ids, k)
        recall_scores.append(score)

        if score < 1.0:
            failures.append({
                "question": sample["question"],
                "expected": list(relevant_ids),
                "got": retrieved_ids,
                "score": score,
            })

    mean_recall = sum(recall_scores) / len(recall_scores)
    return {
        f"recall@{k}": round(mean_recall, 3),
        "n_questions": len(eval_dataset),
        "n_failures": len(failures),
        "failures": failures,
    }


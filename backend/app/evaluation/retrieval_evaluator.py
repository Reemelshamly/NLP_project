def evaluate_retrieval(retrieved_results, relevant_ids, k=5):
    """
    Evaluate retrieval quality using Precision@K, Recall@K,
    F1@K, MRR, and Hit Rate@K.
    """

    if not isinstance(retrieved_results, list):
        raise TypeError("retrieved_results must be a list")

    if not isinstance(relevant_ids, (list, set, tuple)):
        raise TypeError("relevant_ids must be a list, set, or tuple")

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")

    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty")

    relevant_ids = set(relevant_ids)

    if any(not isinstance(item, dict) or "id" not in item
           for item in retrieved_results):
        raise ValueError("Every retrieved result must contain an id")

    top_results = retrieved_results[:k]
    retrieved_ids = [result["id"] for result in top_results]

    relevant_retrieved = sum(
        1 for item_id in retrieved_ids if item_id in relevant_ids
    )

    precision = relevant_retrieved / k
    recall = relevant_retrieved / len(relevant_ids)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    reciprocal_rank = 0.0

    for rank, item_id in enumerate(retrieved_ids, start=1):
        if item_id in relevant_ids:
            reciprocal_rank = 1 / rank
            break

    hit_rate = 1.0 if relevant_retrieved > 0 else 0.0

    return {
        "precision_at_k": round(precision, 6),
        "recall_at_k": round(recall, 6),
        "f1_at_k": round(f1, 6),
        "mrr": round(reciprocal_rank, 6),
        "hit_rate_at_k": round(hit_rate, 6),
        "k": k,
        "retrieved_count": len(top_results),
        "relevant_retrieved_count": relevant_retrieved,
        "relevant_count": len(relevant_ids)
    }
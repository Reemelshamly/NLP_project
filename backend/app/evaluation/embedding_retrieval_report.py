import json
from pathlib import Path

from backend.app.evaluation.embedding_evaluator import evaluate_embeddings
from backend.app.evaluation.retrieval_evaluator import evaluate_retrieval


def generate_embedding_retrieval_report(
    embedding_model,
    texts,
    retrieved_results,
    relevant_ids,
    output_path="embedding_retrieval_report.json",
    k=5,
    related_pairs=None,
    unrelated_pairs=None
):
    """
    Generate a combined embedding and retrieval evaluation report.
    """

    embedding_metrics = evaluate_embeddings(
        embedding_model=embedding_model,
        texts=texts,
        related_pairs=related_pairs,
        unrelated_pairs=unrelated_pairs
    )

    retrieval_metrics = evaluate_retrieval(
        retrieved_results=retrieved_results,
        relevant_ids=relevant_ids,
        k=k
    )

    report = {
        "embedding_evaluation": embedding_metrics,
        "retrieval_evaluation": retrieval_metrics
    }

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return report
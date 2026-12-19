
import csv
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Each English sentence is paired with its Arabic equivalent.
PAIRS = [
    (
        "Artificial intelligence helps computers learn.",
        "الذكاء الاصطناعي يساعد أجهزة الكمبيوتر على التعلم."
    ),
    (
        "The weather is sunny today.",
        "الطقس مشمس اليوم."
    ),
    (
        "A doctor treats patients in a hospital.",
        "يعالج الطبيب المرضى في المستشفى."
    ),
    (
        "Natural language processing analyzes human language.",
        "معالجة اللغة الطبيعية تحلل اللغة البشرية."
    ),
    (
        "Students study mathematics at school.",
        "يدرس الطلاب الرياضيات في المدرسة."
    ),
    (
        "Water is essential for human life.",
        "الماء ضروري لحياة الإنسان."
    ),
]

# Additional documents act as distractors.
ARABIC_DISTRACTORS = [
    "تحب العائلة قضاء العطلة على الشاطئ.",
    "تسبح الأسماك في أعماق البحار.",
    "تنتج النباتات الأكسجين من خلال عملية البناء الضوئي.",
]

ENGLISH_DISTRACTORS = [
    "The family enjoys spending holidays at the beach.",
    "Fish swim in the depths of the sea.",
    "Plants produce oxygen through photosynthesis.",
]


def evaluate_direction(model, queries, documents, relevant_ids, direction):
    query_embeddings = model.encode(
        queries,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    document_embeddings = model.encode(
        documents,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    similarities = np.dot(query_embeddings, document_embeddings.T)

    ranks = []
    results = []

    for i, scores in enumerate(similarities):
        ranking = np.argsort(scores)[::-1]
        relevant_rank = int(np.where(ranking == relevant_ids[i])[0][0]) + 1

        ranks.append(relevant_rank)

        results.append({
            "direction": direction,
            "query": queries[i],
            "expected_document": documents[relevant_ids[i]],
            "top_document": documents[int(ranking[0])],
            "correct_rank": relevant_rank,
            "top_similarity": float(scores[ranking[0]]),
            "correct_document_retrieved_first": relevant_rank == 1
        })

    recall_at_1 = float(np.mean([rank <= 1 for rank in ranks]))
    recall_at_3 = float(np.mean([rank <= 3 for rank in ranks]))
    mrr = float(np.mean([1.0 / rank for rank in ranks]))

    metrics = {
        "direction": direction,
        "queries": len(queries),
        "documents": len(documents),
        "recall_at_1": recall_at_1,
        "recall_at_3": recall_at_3,
        "mrr": mrr,
        "average_correct_rank": float(np.mean(ranks))
    }

    return metrics, results


def main():
    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    english_documents = [pair[0] for pair in PAIRS]
    arabic_documents = [pair[1] for pair in PAIRS]

    # English queries searching an Arabic document collection.
    english_to_arabic_queries = english_documents
    arabic_corpus = arabic_documents + ARABIC_DISTRACTORS
    arabic_relevant_ids = list(range(len(PAIRS)))

    # Arabic queries searching an English document collection.
    arabic_to_english_queries = arabic_documents
    english_corpus = english_documents + ENGLISH_DISTRACTORS
    english_relevant_ids = list(range(len(PAIRS)))

    metrics_1, results_1 = evaluate_direction(
        model,
        english_to_arabic_queries,
        arabic_corpus,
        arabic_relevant_ids,
        "English-to-Arabic"
    )

    metrics_2, results_2 = evaluate_direction(
        model,
        arabic_to_english_queries,
        english_corpus,
        english_relevant_ids,
        "Arabic-to-English"
    )

    all_metrics = [metrics_1, metrics_2]
    all_results = results_1 + results_2

    output = {
        "model": MODEL_NAME,
        "evaluation": "Cross-language document retrieval",
        "metrics": all_metrics,
        "results": all_results
    }

    reports_dir = Path("backend/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    json_path = reports_dir / "multilingual_retrieval.json"
    csv_path = reports_dir / "multilingual_retrieval.csv"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=4)

    with open(csv_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)

    print("\nMULTILINGUAL RETRIEVAL RESULTS")

    for metric in all_metrics:
        print(f"\n{metric['direction']}")
        print(f"Recall@1: {metric['recall_at_1']:.4f}")
        print(f"Recall@3: {metric['recall_at_3']:.4f}")
        print(f"MRR:      {metric['mrr']:.4f}")
        print(f"Average correct rank: {metric['average_correct_rank']:.2f}")

    print(f"\nJSON report saved to: {json_path}")
    print(f"CSV report saved to: {csv_path}")


if __name__ == "__main__":
    main()

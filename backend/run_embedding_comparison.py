import csv
import json
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


MODELS = {
    "MiniLM": "sentence-transformers/all-MiniLM-L6-v2",
    "Multilingual_MiniLM": (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ),
    "Multilingual_E5": "intfloat/multilingual-e5-small",
}

# label = 1: semantically related
# label = 0: semantically unrelated
# Includes English and Arabic examples.

PAIRS = [
    # English positive pairs
    (
        "Artificial intelligence helps computers learn.",
        "Machine learning allows computers to learn from data.",
        1, "English",
    ),
    (
        "Natural language processing analyzes human language.",
        "NLP enables computers to understand human language.",
        1, "English",
    ),
    (
        "The weather is sunny today.",
        "It is a beautiful day with sunshine.",
        1, "English",
    ),
    (
        "A doctor treats patients in a hospital.",
        "Medical professionals provide healthcare to sick people.",
        1, "English",
    ),

    # English negative pairs
    (
        "Artificial intelligence is transforming technology.",
        "I enjoy eating pizza for dinner.",
        0, "English",
    ),
    (
        "Machine learning is useful in healthcare.",
        "The football team won the championship.",
        0, "English",
    ),
    (
        "Natural language processing works with text.",
        "A car engine converts fuel into motion.",
        0, "English",
    ),
    (
        "The doctor examined the patient.",
        "The airplane flew above the clouds.",
        0, "English",
    ),

    # Arabic positive pairs
    (
        "الذكاء الاصطناعي يساعد أجهزة الكمبيوتر على التعلم.",
        "تستطيع أنظمة التعلم الآلي التعلم من البيانات.",
        1, "Arabic",
    ),
    (
        "معالجة اللغة الطبيعية تحلل اللغة البشرية.",
        "تساعد تقنيات معالجة اللغات الحاسوبية على فهم النصوص.",
        1, "Arabic",
    ),
    (
        "الطقس مشمس اليوم.",
        "الشمس ساطعة والجو جميل اليوم.",
        1, "Arabic",
    ),
    (
        "يعالج الطبيب المرضى في المستشفى.",
        "يقدم الأطباء الرعاية الصحية للأشخاص المرضى.",
        1, "Arabic",
    ),

    # Arabic negative pairs
    (
        "الذكاء الاصطناعي يطور التكنولوجيا.",
        "أحب تناول البيتزا في المساء.",
        0, "Arabic",
    ),
    (
        "التعلم الآلي مفيد في المجال الطبي.",
        "فاز فريق كرة القدم بالبطولة.",
        0, "Arabic",
    ),
    (
        "معالجة اللغة الطبيعية تتعامل مع النصوص.",
        "محرك السيارة يحول الوقود إلى حركة.",
        0, "Arabic",
    ),
    (
        "ذهب الطالب إلى المدرسة.",
        "تسبح الأسماك في أعماق البحار.",
        0, "Arabic",
    ),

    # Cross-language positive pairs
    (
        "Artificial intelligence helps computers learn.",
        "الذكاء الاصطناعي يساعد أجهزة الكمبيوتر على التعلم.",
        1, "Cross-language",
    ),
    (
        "The weather is sunny today.",
        "الطقس مشمس اليوم.",
        1, "Cross-language",
    ),
    (
        "A doctor treats patients in a hospital.",
        "يعالج الطبيب المرضى في المستشفى.",
        1, "Cross-language",
    ),
    (
        "Natural language processing analyzes human language.",
        "معالجة اللغة الطبيعية تحلل اللغة البشرية.",
        1, "Cross-language",
    ),

    # Cross-language negative pairs
    (
        "Artificial intelligence helps computers learn.",
        "أحب تناول البيتزا في المساء.",
        0, "Cross-language",
    ),
    (
        "The weather is sunny today.",
        "فاز فريق كرة القدم بالبطولة.",
        0, "Cross-language",
    ),
    (
        "A doctor treats patients in a hospital.",
        "تسبح الأسماك في أعماق البحار.",
        0, "Cross-language",
    ),
    (
        "Natural language processing analyzes human language.",
        "محرك السيارة يحول الوقود إلى حركة.",
        0, "Cross-language",
    ),

]



def cosine_similarity(a, b):
    # Embeddings are normalized, so dot product = cosine similarity.
    return float(np.dot(a, b))


def evaluate_model(model_name, model_path):
    print(f"\nLoading {model_name}...")

    start = time.perf_counter()
    model = SentenceTransformer(model_path)
    load_time = time.perf_counter() - start

    dimension = model.get_embedding_dimension()

    query_texts = [pair[0] for pair in PAIRS]
    passage_texts = [pair[1] for pair in PAIRS]

    # E5 requires different prefixes for queries and passages.
    if "e5" in model_name.lower():
        query_texts = [f"query: {text}" for text in query_texts]
        passage_texts = [f"passage: {text}" for text in passage_texts]

    # Warm-up: exclude initial execution overhead from benchmark.
    model.encode(
        ["Benchmark warm-up sentence."],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    # Measure repeated encoding and calculate average time.
    repetitions = 3
    encoding_times = []

    for _ in range(repetitions):
        start = time.perf_counter()

        query_embeddings = model.encode(
            query_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        passage_embeddings = model.encode(
            passage_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        encoding_times.append(time.perf_counter() - start)

    average_encoding_time = float(np.mean(encoding_times))

    positive_scores = []
    negative_scores = []

    language_results = {
    "English": {"positive": [], "negative": []},
    "Arabic": {"positive": [], "negative": []},
    "Cross-language": {"positive": [], "negative": []},
    }

    pair_results = []

    for i, (_, _, label, language) in enumerate(PAIRS):
        score = cosine_similarity(
            query_embeddings[i],
            passage_embeddings[i],
        )

        if label == 1:
            positive_scores.append(score)
            language_results[language]["positive"].append(score)
        else:
            negative_scores.append(score)
            language_results[language]["negative"].append(score)

        pair_results.append({
            "language": language,
            "label": label,
            "similarity": round(score, 4),
        })

    positive_mean = float(np.mean(positive_scores))
    negative_mean = float(np.mean(negative_scores))

    language_metrics = {}

    for language, scores in language_results.items():
        positive = float(np.mean(scores["positive"]))
        negative = float(np.mean(scores["negative"]))

        language_metrics[language] = {
            "positive_similarity": round(positive, 4),
            "negative_similarity": round(negative, 4),
            "similarity_gap": round(positive - negative, 4),
        }

    result = {
        "name": model_name,
        "model": model_path,
        "dimension": int(dimension),
        "loading_time_seconds": round(load_time, 4),
        "average_encoding_time_seconds": round(
            average_encoding_time, 4
        ),
        "positive_similarity": round(positive_mean, 4),
        "negative_similarity": round(negative_mean, 4),
        "similarity_gap": round(
            positive_mean - negative_mean, 4
        ),
        "language_metrics": language_metrics,
        "embeddings_shape": [
            len(PAIRS),
            int(dimension),
        ],
        "pairs_evaluated": len(PAIRS),
        "pair_results": pair_results,
    }

    print(json.dumps(result, indent=4, ensure_ascii=False))

    return result


def main():
    results = []

    for name, path in MODELS.items():
        results.append(evaluate_model(name, path))

    # Rank models by similarity gap.
    results.sort(
        key=lambda item: item["similarity_gap"],
        reverse=True,
    )

    for rank, result in enumerate(results, start=1):
        result["rank"] = rank

    report_dir = Path("backend/reports")
    report_dir.mkdir(parents=True, exist_ok=True)

    # JSON report
    json_path = report_dir / "embedding_comparison.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # CSV summary report
    csv_path = report_dir / "embedding_comparison.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        fieldnames = [
            "rank",
            "name",
            "model",
            "dimension",
            "loading_time_seconds",
            "average_encoding_time_seconds",
            "positive_similarity",
            "negative_similarity",
            "similarity_gap",
            "english_similarity_gap",
            "arabic_similarity_gap",
            "cross_language_similarity_gap",
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for result in results:
            writer.writerow({
                "rank": result["rank"],
                "name": result["name"],
                "model": result["model"],
                "dimension": result["dimension"],
                "loading_time_seconds": result["loading_time_seconds"],
                "average_encoding_time_seconds": (
                    result["average_encoding_time_seconds"]
                ),
                "positive_similarity": result["positive_similarity"],
                "negative_similarity": result["negative_similarity"],
                "similarity_gap": result["similarity_gap"],
                "english_similarity_gap": (
                    result["language_metrics"]["English"]["similarity_gap"]
                ),
                "arabic_similarity_gap": (
                    result["language_metrics"]["Arabic"]["similarity_gap"]
                ),
                "cross_language_similarity_gap": (
                    result["language_metrics"]["Cross-language"]["similarity_gap"]
                ),
            })

    print("\n" + "=" * 55)
    print("EMBEDDING MODEL RANKING")
    print("=" * 55)

    for result in results:
        print(
            f"{result['rank']}. {result['name']} "
            f"| Gap: {result['similarity_gap']} "
            f"| Dimension: {result['dimension']}"
        )

    print(f"\nJSON report saved to: {json_path}")
    print(f"CSV report saved to: {csv_path}")


if __name__ == "__main__":
    main()
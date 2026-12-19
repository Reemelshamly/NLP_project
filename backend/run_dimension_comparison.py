
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity


MODEL_NAME = "all-MiniLM-L6-v2"
DIMENSIONS = [384, 256, 128, 64]

SENTENCE_PAIRS = [
    ("A cat is sleeping on the sofa.", "A kitten is resting on a couch.", 1),
    ("The weather is sunny today.", "It is a bright and sunny day.", 1),
    ("Machine learning helps computers learn.", "AI systems can learn from data.", 1),
    ("The student is reading a book.", "A learner is studying a textbook.", 1),
    ("I enjoy eating fresh apples.", "My favorite fruit is an apple.", 1),
    ("The car is driving down the road.", "A vehicle is moving along the street.", 1),
    ("The dog is playing in the garden.", "A puppy is having fun outside.", 1),
    ("She is cooking dinner.", "She is preparing an evening meal.", 1),

    ("A cat is sleeping on the sofa.", "The airplane is flying over the ocean.", 0),
    ("The weather is sunny today.", "A computer needs more memory.", 0),
    ("Machine learning helps computers learn.", "The flowers are growing in the garden.", 0),
    ("The student is reading a book.", "The football team won the match.", 0),
    ("I enjoy eating fresh apples.", "The train arrived at the station.", 0),
    ("The car is driving down the road.", "The baby is sleeping in the bedroom.", 0),
    ("The dog is playing in the garden.", "The company announced its new product.", 0),
    ("She is cooking dinner.", "The mountain is covered with snow.", 0),
]


def main():
    output_dir = Path("backend/reports")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {MODEL_NAME}")

    start = time.perf_counter()
    model = SentenceTransformer(MODEL_NAME)
    loading_time = time.perf_counter() - start

    # Synthetic sentences used only to fit PCA.
    # These are not part of the evaluation pairs.
    pca_training_sentences = [
        f"Example sentence number {i} about natural language processing, "
        f"machine learning, artificial intelligence, and text analysis."
        for i in range(1, 501)
    ]

    evaluation_sentences = list(dict.fromkeys(
        sentence
        for pair in SENTENCE_PAIRS
        for sentence in pair[:2]
    ))

    all_sentences = evaluation_sentences + pca_training_sentences

    print("Generating original embeddings...")

    start = time.perf_counter()
    all_embeddings = model.encode(
        all_sentences,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    encoding_time = time.perf_counter() - start

    original_dim = all_embeddings.shape[1]

    evaluation_embeddings = all_embeddings[:len(evaluation_sentences)]

    sentence_index = {
        sentence: index
        for index, sentence in enumerate(evaluation_sentences)
    }

    results = []

    for dimension in DIMENSIONS:
        print(f"Evaluating dimension: {dimension}")

        if dimension == original_dim:
            reduced_embeddings = evaluation_embeddings.copy()
            reduction_method = "Original embeddings"

        else:
            pca = PCA(
                n_components=dimension,
                random_state=42
            )

            pca.fit(all_embeddings)

            reduced_embeddings = pca.transform(
                evaluation_embeddings
            )

            reduction_method = "PCA"

            norms = np.linalg.norm(
                reduced_embeddings,
                axis=1,
                keepdims=True
            )

            reduced_embeddings = reduced_embeddings / np.maximum(
                norms, 1e-12
            )

        similarities = []
        labels = []

        for first, second, label in SENTENCE_PAIRS:
            first_vector = reduced_embeddings[
                sentence_index[first]
            ].reshape(1, -1)

            second_vector = reduced_embeddings[
                sentence_index[second]
            ].reshape(1, -1)

            similarity = cosine_similarity(
                first_vector,
                second_vector
            )[0][0]

            similarities.append(float(similarity))
            labels.append(label)

        positive_scores = [
            score for score, label in zip(similarities, labels)
            if label == 1
        ]

        negative_scores = [
            score for score, label in zip(similarities, labels)
            if label == 0
        ]

        positive_mean = float(np.mean(positive_scores))
        negative_mean = float(np.mean(negative_scores))

        similarity_gap = positive_mean - negative_mean

        bytes_per_vector = dimension * 4

        storage_reduction = (
            1 - dimension / original_dim
        ) * 100

        results.append({
            "dimension": dimension,
            "method": reduction_method,
            "positive_similarity": positive_mean,
            "negative_similarity": negative_mean,
            "similarity_gap": similarity_gap,
            "bytes_per_vector_float32": bytes_per_vector,
            "storage_reduction_percent": storage_reduction,
            "loading_time_seconds": loading_time,
            "encoding_time_seconds": encoding_time,
        })

    results.sort(
        key=lambda item: item["dimension"],
        reverse=True
    )

    json_path = output_dir / "dimension_comparison.json"
    csv_path = output_dir / "dimension_comparison.csv"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    pd.DataFrame(results).to_csv(
        csv_path,
        index=False
    )

    print("\nDIMENSION COMPARISON RESULTS")
    print("-" * 70)

    for result in results:
        print(
            f"Dimension: {result['dimension']} | "
            f"Method: {result['method']} | "
            f"Positive: {result['positive_similarity']:.4f} | "
            f"Negative: {result['negative_similarity']:.4f} | "
            f"Gap: {result['similarity_gap']:.4f} | "
            f"Storage reduction: "
            f"{result['storage_reduction_percent']:.1f}%"
        )

    print(f"\nSaved: {json_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()

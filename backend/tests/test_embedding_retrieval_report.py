import json
import numpy as np

from backend.app.evaluation.embedding_retrieval_report import (
    generate_embedding_retrieval_report
)


class MockEmbeddingModel:
    def generate_embeddings(self, texts, input_type="passage"):
        vectors = {
            "machine learning": [1.0, 0.0, 0.0],
            "deep learning": [0.9, 0.1, 0.0],
        }

        if not texts:
            return np.empty((0, 3), dtype=np.float32)

        return np.array(
            [vectors[text] for text in texts],
            dtype=np.float32
        )


def test_report_generation(tmp_path):
    output_file = tmp_path / "evaluation_report.json"

    report = generate_embedding_retrieval_report(
        embedding_model=MockEmbeddingModel(),
        texts=["machine learning", "deep learning"],
        retrieved_results=[
            {"id": "chunk1"},
            {"id": "chunk2"},
        ],
        relevant_ids=["chunk1"],
        output_path=str(output_file),
        k=2,
        related_pairs=[
            ("machine learning", "deep learning")
        ]
    )

    assert "embedding_evaluation" in report
    assert "retrieval_evaluation" in report
    assert report["retrieval_evaluation"]["precision_at_k"] == 0.5
    assert report["retrieval_evaluation"]["recall_at_k"] == 1.0
    assert output_file.exists()

    with output_file.open("r", encoding="utf-8") as file:
        saved_report = json.load(file)

    assert saved_report == report


def test_report_creates_missing_directory(tmp_path):
    output_file = tmp_path / "reports" / "nested" / "report.json"

    generate_embedding_retrieval_report(
        embedding_model=MockEmbeddingModel(),
        texts=["machine learning"],
        retrieved_results=[{"id": "chunk1"}],
        relevant_ids=["chunk1"],
        output_path=str(output_file),
        k=1
    )

    assert output_file.exists()
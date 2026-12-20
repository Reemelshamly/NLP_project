import pytest

from backend.app.evaluation.retrieval_evaluator import evaluate_retrieval


def test_perfect_retrieval():
    results = [
        {"id": "1"},
        {"id": "2"},
        {"id": "3"},
    ]

    metrics = evaluate_retrieval(results, ["1", "2"], k=3)

    assert metrics["precision_at_k"] == pytest.approx(2 / 3)
    assert metrics["recall_at_k"] == 1.0
    assert metrics["f1_at_k"] == pytest.approx(0.8)
    assert metrics["mrr"] == 1.0
    assert metrics["hit_rate_at_k"] == 1.0


def test_no_relevant_results():
    results = [
        {"id": "4"},
        {"id": "5"},
    ]

    metrics = evaluate_retrieval(results, ["1", "2"], k=2)

    assert metrics["precision_at_k"] == 0.0
    assert metrics["recall_at_k"] == 0.0
    assert metrics["f1_at_k"] == 0.0
    assert metrics["mrr"] == 0.0
    assert metrics["hit_rate_at_k"] == 0.0


def test_mrr_uses_first_relevant_result():
    results = [
        {"id": "4"},
        {"id": "2"},
        {"id": "1"},
    ]

    metrics = evaluate_retrieval(results, ["1", "2"], k=3)

    assert metrics["mrr"] == 0.5


def test_k_limits_retrieved_results():
    results = [
        {"id": "4"},
        {"id": "1"},
        {"id": "2"},
    ]

    metrics = evaluate_retrieval(results, ["1", "2"], k=1)

    assert metrics["retrieved_count"] == 1
    assert metrics["precision_at_k"] == 0.0
    assert metrics["recall_at_k"] == 0.0


def test_invalid_retrieved_results():
    with pytest.raises(TypeError):
        evaluate_retrieval("invalid", ["1"], k=5)


def test_invalid_relevant_ids():
    with pytest.raises(TypeError):
        evaluate_retrieval([], "1", k=5)


def test_empty_relevant_ids():
    with pytest.raises(ValueError):
        evaluate_retrieval([], [], k=5)


def test_invalid_k():
    with pytest.raises(ValueError):
        evaluate_retrieval([], ["1"], k=0)


def test_missing_result_id():
    with pytest.raises(ValueError):
        evaluate_retrieval([{"text": "hello"}], ["1"], k=5)
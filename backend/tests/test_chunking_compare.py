
import pytest

from backend.app.chunking.chunking_compare import evaluate_chunking


def test_evaluate_chunking_returns_all_strategies():

    text = (
        "Natural language processing is important. "
        "Machine learning helps computers understand language. "
        "Semantic chunking groups related sentences. "
    ) * 10

    results = evaluate_chunking(text, chunk_size=200)

    assert set(results.keys()) == {
        "fixed_size",
        "recursive",
        "semantic"
    }


def test_evaluation_metrics_exist():

    text = "This is a test sentence. " * 20

    results = evaluate_chunking(text, chunk_size=100)

    for strategy in results.values():
        assert "number_of_chunks" in strategy
        assert "average_chunk_length" in strategy
        assert "minimum_chunk_length" in strategy
        assert "maximum_chunk_length" in strategy
        assert "processing_time_seconds" in strategy
        assert "chunks" in strategy


def test_empty_text():

    results = evaluate_chunking("", chunk_size=100)

    for strategy in results.values():
        assert strategy["number_of_chunks"] == 0
        assert strategy["average_chunk_length"] == 0
        assert strategy["chunks"] == []


def test_invalid_input():

    with pytest.raises(TypeError):
        evaluate_chunking(123)


def test_invalid_chunk_size():

    with pytest.raises(ValueError):
        evaluate_chunking("Some text", chunk_size=0)


def test_invalid_overlap():

    with pytest.raises(ValueError):
        evaluate_chunking("Some text", chunk_size=100, overlap=100)


def test_invalid_similarity_threshold():

    with pytest.raises(ValueError):
        evaluate_chunking("Some text", similarity_threshold=2)

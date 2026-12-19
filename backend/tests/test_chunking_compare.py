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



def test_new_evaluation_metrics_exist():
    text = (
        "Natural language processing is interesting. "
        "Machine learning helps computers understand language. "
        "Semantic chunking groups related sentences. "
    ) * 5

    results = evaluate_chunking(text, chunk_size=200)

    for strategy in results.values():
        assert "chunk_size_unit" in strategy
        assert "average_chunk_size" in strategy
        assert "minimum_chunk_size" in strategy
        assert "maximum_chunk_size" in strategy
        assert "empty_chunks" in strategy
        assert "duplicate_chunks" in strategy
        assert "text_coverage" in strategy
        assert "chunks_within_size_limit" in strategy
        assert "chunk_size_limit_compliance" in strategy


def test_chunk_size_units_are_correct():
    text = "This is a sample sentence. " * 10

    results = evaluate_chunking(text, chunk_size=100)

    assert results["fixed_size"]["chunk_size_unit"] == "words"
    assert results["recursive"]["chunk_size_unit"] == "characters"
    assert results["semantic"]["chunk_size_unit"] == "characters"


def test_coverage_is_between_zero_and_one():
    text = "Natural language processing helps computers understand text."

    results = evaluate_chunking(text, chunk_size=30, overlap=10)

    for strategy in results.values():
        assert 0 <= strategy["text_coverage"] <= 1


def test_chunk_quality_metrics_are_non_negative():
    text = "This is a sample sentence. " * 10

    results = evaluate_chunking(text, chunk_size=100)

    for strategy in results.values():
        assert strategy["empty_chunks"] >= 0
        assert strategy["duplicate_chunks"] >= 0
        assert strategy["chunks_within_size_limit"] >= 0
        assert 0 <= strategy["chunk_size_limit_compliance"] <= 1


def test_empty_text_has_full_coverage():
    results = evaluate_chunking("", chunk_size=100)

    for strategy in results.values():
        assert strategy["text_coverage"] == 1.0
        assert strategy["number_of_chunks"] == 0
        assert strategy["chunk_size_limit_compliance"] == 1.0

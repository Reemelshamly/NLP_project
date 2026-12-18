
import pytest

from backend.app.chunking.fixed_size_chunker import fixed_size_chunking


def test_fixed_size_chunking():
    text = " ".join([f"word{i}" for i in range(10)])

    chunks = fixed_size_chunking(
        text,
        chunk_size=4,
        overlap=2
    )

    assert len(chunks) == 4
    assert chunks[0] == "word0 word1 word2 word3"
    assert chunks[1] == "word2 word3 word4 word5"


def test_empty_text():
    assert fixed_size_chunking("") == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        fixed_size_chunking("hello world", chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        fixed_size_chunking("hello world", chunk_size=4, overlap=4)


def test_negative_overlap():
    with pytest.raises(ValueError):
        fixed_size_chunking("hello world", chunk_size=4, overlap=-1)


def test_non_string_input():
    with pytest.raises(TypeError):
        fixed_size_chunking(123)


def test_single_chunk():
    chunks = fixed_size_chunking(
        "hello world",
        chunk_size=5,
        overlap=1
    )

    assert chunks == ["hello world"]

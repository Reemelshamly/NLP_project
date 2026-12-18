
import pytest

from backend.app.chunking.recursive_chunker import (
    recursive_character_chunking
)


def test_recursive_chunking():
    text = (
        "First paragraph.\n\n"
        "Second paragraph.\n\n"
        "Third paragraph."
    )

    chunks = recursive_character_chunking(
        text,
        chunk_size=30,
        overlap=0
    )

    assert len(chunks) > 1
    assert all(len(chunk) <= 30 for chunk in chunks)


def test_empty_text():
    assert recursive_character_chunking("") == []


def test_whitespace_text():
    assert recursive_character_chunking("   \n\n  ") == []


def test_single_chunk():
    text = "Hello NLP project"

    chunks = recursive_character_chunking(
        text,
        chunk_size=100,
        overlap=10
    )

    assert chunks == [text]


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        recursive_character_chunking("Hello", chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        recursive_character_chunking(
            "Hello world",
            chunk_size=10,
            overlap=10
        )


def test_negative_overlap():
    with pytest.raises(ValueError):
        recursive_character_chunking(
            "Hello world",
            chunk_size=10,
            overlap=-1
        )


def test_non_string_input():
    with pytest.raises(TypeError):
        recursive_character_chunking(123)


def test_character_fallback():
    text = "abcdefghijklmnop"

    chunks = recursive_character_chunking(
        text,
        chunk_size=5,
        overlap=0
    )

    assert "".join(chunks) == text
    assert all(len(chunk) <= 5 for chunk in chunks)


def test_custom_separators():
    text = "First|Second|Third"

    chunks = recursive_character_chunking(
        text,
        chunk_size=10,
        overlap=0,
        separators=["|", ""]
    )

    assert all(len(chunk) <= 10 for chunk in chunks)


def test_invalid_separators():
    with pytest.raises(ValueError):
        recursive_character_chunking(
            "Hello world",
            separators=[" ", "\n"]
        )


def test_chunks_do_not_exceed_chunk_size():
    text = (
        "This is a long paragraph that needs "
        "to be divided into smaller chunks."
    )

    chunks = recursive_character_chunking(
        text,
        chunk_size=15,
        overlap=5
    )

    assert len(chunks) > 1
    assert all(len(chunk) <= 15 for chunk in chunks)

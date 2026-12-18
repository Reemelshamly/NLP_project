
import pytest

from backend.app.ingestion.txt_loader import extract_txt_text
from backend.app.ingestion.text_cleaner import normalize_text


def test_extract_txt_text(tmp_path):
    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "Natural Language Processing",
        encoding="utf-8"
    )

    result = extract_txt_text(str(file_path))

    assert result["text"] == "Natural Language Processing"


def test_missing_txt():
    with pytest.raises(FileNotFoundError):
        extract_txt_text("missing.txt")


def test_invalid_file_type(tmp_path):
    file_path = tmp_path / "sample.pdf"
    file_path.write_text("Hello")

    with pytest.raises(ValueError):
        extract_txt_text(str(file_path))


def test_text_normalization():
    text = "  Hello   World  \n\n\n  NLP Project  "

    result = normalize_text(text)

    assert result == "Hello World\n\nNLP Project"


def test_unicode_normalization():
    text = "Cafe\u0301"

    result = normalize_text(text)

    assert result == "Café"


def test_remove_null_characters():
    text = "Hello\x00 World"

    result = normalize_text(text)

    assert result == "Hello World"


def test_windows_encoding_fallback(tmp_path):
    file_path = tmp_path / "windows.txt"

    file_path.write_bytes(
        "Café".encode("cp1252")
    )

    result = extract_txt_text(str(file_path))

    assert result["text"] == "Café"

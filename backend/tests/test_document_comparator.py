"""Tests for multi-document comparison."""

import json

import pytest

from backend.app.generation.document_comparator import DocumentComparator


class FakeLLM:
    """Fake LLM client for offline tests."""

    def __init__(self, response):
        self.response = response
        self.messages = None

    def generate(self, messages):
        self.messages = messages
        return self.response


def make_comparison(documents=None):
    """Build a valid comparison response for the supplied documents."""

    if documents is None:
        documents = {
            "Document A": "Text about topic A.",
            "Document B": "Text about topic B.",
        }

    return {
        "summary": "Both documents discuss related topics.",
        "similarities": ["Both documents discuss technology."],
        "differences": ["They focus on different applications."],
        "unique_points": {
            name: [f"Unique point from {name}."]
            for name in documents
        },
    }


def make_comparator(response=None):
    if response is None:
        response = json.dumps(make_comparison())

    return DocumentComparator(FakeLLM(response))


def test_compare_two_documents_successfully():
    documents = {
        "Document A": "The first document discusses AI.",
        "Document B": "The second document discusses machine learning.",
    }
    llm = FakeLLM(json.dumps(make_comparison(documents)))
    comparator = DocumentComparator(llm)

    result = comparator.compare_documents(documents)

    assert result["summary"]
    assert isinstance(result["similarities"], list)
    assert isinstance(result["differences"], list)
    assert set(result["unique_points"]) == set(documents)


def test_compare_three_documents_successfully():
    documents = {
        "Document A": "Content about AI.",
        "Document B": "Content about robotics.",
        "Document C": "Content about data science.",
    }
    llm = FakeLLM(json.dumps(make_comparison(documents)))
    comparator = DocumentComparator(llm)

    result = comparator.compare_documents(documents)

    assert len(result["unique_points"]) == 3
    assert set(result["unique_points"]) == set(documents)


def test_prompt_contains_document_names_and_content():
    documents = {
        "Research A": "Content about neural networks.",
        "Research B": "Content about language models.",
    }
    llm = FakeLLM(json.dumps(make_comparison(documents)))
    comparator = DocumentComparator(llm)

    comparator.compare_documents(documents)

    prompt = llm.messages[1]["content"]
    assert "Research A" in prompt
    assert "Research B" in prompt
    assert "neural networks" in prompt
    assert "language models" in prompt
    assert "similarities" in prompt
    assert "differences" in prompt


def test_rejects_invalid_llm_client():
    with pytest.raises(TypeError):
        DocumentComparator(None)

    with pytest.raises(TypeError):
        DocumentComparator(object())


def test_rejects_non_mapping_documents():
    comparator = make_comparator()

    with pytest.raises(TypeError, match="mapping"):
        comparator.compare_documents("not a mapping")


def test_requires_at_least_two_documents():
    comparator = make_comparator()

    with pytest.raises(ValueError, match="At least two"):
        comparator.compare_documents({"Only document": "Some text."})


@pytest.mark.parametrize("documents", [
    {"": "Some text.", "Document B": "Other text."},
    {"   ": "Some text.", "Document B": "Other text."},
])
def test_rejects_empty_document_names(documents):
    comparator = make_comparator()

    with pytest.raises(ValueError, match="names"):
        comparator.compare_documents(documents)


@pytest.mark.parametrize("documents", [
    {"Document A": "", "Document B": "Other text."},
    {"Document A": "   ", "Document B": "Other text."},
])
def test_rejects_empty_document_text(documents):
    comparator = make_comparator()

    with pytest.raises(ValueError, match="non-empty text"):
        comparator.compare_documents(documents)


def test_rejects_document_names_that_duplicate_after_stripping():
    comparator = make_comparator()

    documents = {
        "Document A": "First text.",
        " Document A ": "Second text.",
    }

    with pytest.raises(ValueError, match="unique"):
        comparator.compare_documents(documents)


def test_rejects_non_string_llm_response():
    llm = FakeLLM({"summary": "Not a string"})
    comparator = DocumentComparator(llm)

    with pytest.raises(TypeError, match="must be a string"):
        comparator.compare_documents({
            "Document A": "Text A.",
            "Document B": "Text B.",
        })


def test_rejects_empty_llm_response():
    comparator = make_comparator("")

    with pytest.raises(ValueError, match="empty response"):
        comparator.compare_documents({
            "Document A": "Text A.",
            "Document B": "Text B.",
        })


def test_rejects_invalid_json_response():
    comparator = make_comparator("This is not JSON")

    with pytest.raises(ValueError, match="invalid JSON"):
        comparator.compare_documents({
            "Document A": "Text A.",
            "Document B": "Text B.",
        })


@pytest.mark.parametrize("response", [
    json.dumps(["not", "an", "object"]),
    json.dumps("not an object"),
    json.dumps(None),
])
def test_rejects_non_object_json_response(response):
    comparator = make_comparator(response)

    with pytest.raises(ValueError, match="JSON object"):
        comparator.compare_documents({
            "Document A": "Text A.",
            "Document B": "Text B.",
        })


def test_rejects_empty_summary():
    data = make_comparison()
    data["summary"] = "   "
    comparator = make_comparator(json.dumps(data))

    with pytest.raises(ValueError, match="summary"):
        comparator.compare_documents({
            "Document A": "Text A.",
            "Document B": "Text B.",
        })


@pytest.mark.parametrize("field", ["similarities", "differences"])
def test_rejects_non_list_comparison_fields(field):
    data = make_comparison()
    data[field] = "not a list"
    comparator = make_comparator(json.dumps(data))

    with pytest.raises(ValueError, match=field):
        comparator.compare_documents({
            "Document A": "Text A.",
            "Document B": "Text B.",
        })


@pytest.mark.parametrize("field", ["similarities", "differences"])
@pytest.mark.parametrize("invalid_items", [
    ["   "],
    [""],
    [123],
    [None],
])
def test_rejects_invalid_items_in_comparison_lists(field, invalid_items):
    data = make_comparison()
    data[field] = invalid_items
    comparator = make_comparator(json.dumps(data))

    with pytest.raises(ValueError, match=field):
        comparator.compare_documents({
            "Document A": "Text A.",
            "Document B": "Text B.",
        })


def test_rejects_non_object_unique_points():
    data = make_comparison()
    data["unique_points"] = ["not", "an", "object"]
    comparator = make_comparator(json.dumps(data))

    with pytest.raises(ValueError, match="unique_points"):
        comparator.compare_documents({
            "Document A": "Text A.",
            "Document B": "Text B.",
        })


@pytest.mark.parametrize("unique_points", [
    {"Document A": ["Point A"]},
    {
        "Document A": ["Point A"],
        "Document B": ["Point B"],
        "Unexpected document": ["Extra point"],
    },
])
def test_rejects_missing_or_extra_document_names(unique_points):
    data = make_comparison()
    data["unique_points"] = unique_points
    comparator = make_comparator(json.dumps(data))

    with pytest.raises(ValueError, match="exactly"):
        comparator.compare_documents({
            "Document A": "Text A.",
            "Document B": "Text B.",
        })


def test_rejects_non_list_unique_points_for_a_document():
    data = make_comparison()
    data["unique_points"]["Document A"] = "not a list"
    comparator = make_comparator(json.dumps(data))

    with pytest.raises(ValueError, match="must be a list"):
        comparator.compare_documents({
            "Document A": "Text A.",
            "Document B": "Text B.",
        })


@pytest.mark.parametrize("invalid_points", [
    [""],
    ["   "],
    [123],
    [None],
])
def test_rejects_invalid_unique_point_entries(invalid_points):
    data = make_comparison()
    data["unique_points"]["Document A"] = invalid_points
    comparator = make_comparator(json.dumps(data))

    with pytest.raises(ValueError, match="unique point"):
        comparator.compare_documents({
            "Document A": "Text A.",
            "Document B": "Text B.",
        })


def test_strips_whitespace_from_valid_result():
    data = {
        "summary": "  Overall summary.  ",
        "similarities": ["  Shared point.  "],
        "differences": ["  Different point.  "],
        "unique_points": {
            "Document A": ["  Point A.  "],
            "Document B": ["  Point B.  "],
        },
    }
    comparator = make_comparator(json.dumps(data))

    result = comparator.compare_documents({
        "Document A": "Text A.",
        "Document B": "Text B.",
    })

    assert result["summary"] == "Overall summary."
    assert result["similarities"] == ["Shared point."]
    assert result["differences"] == ["Different point."]
    assert result["unique_points"]["Document A"] == ["Point A."]


import pytest

from backend.app.generation.summarizer import DocumentSummarizer


class FakeLLM:
    def __init__(self, responses=None):
        self.responses = list(responses or ["Summary"])
        self.calls = []

    def generate(self, messages):
        self.calls.append(messages)

        if not self.responses:
            return "Unexpected extra call"

        return self.responses.pop(0)


def test_summarize_short_document():
    llm = FakeLLM(["This is the document summary."])
    summarizer = DocumentSummarizer(llm)

    result = summarizer.summarize_document("This is a short document.")

    assert result == "This is the document summary."
    assert len(llm.calls) == 1


def test_default_chunking_reduces_llm_calls_and_reports_progress():
    llm = FakeLLM([
        "First section summary.",
        "Second section summary.",
        "Combined document summary.",
    ])
    progress = []
    summarizer = DocumentSummarizer(llm)
    text = " ".join(f"word{index}" for index in range(1000))

    result = summarizer.summarize_document(
        text,
        progress_callback=lambda stage, completed, total: progress.append(
            (stage, completed, total)
        ),
    )

    assert result == "Combined document summary."
    assert len(llm.calls) == 3
    assert progress == [
        ("summarizing", 1, 2),
        ("summarizing", 2, 2),
        ("combining", 0, 2),
    ]


def test_summarize_long_document():
    llm = FakeLLM([
        "First section summary.",
        "Second section summary.",
        "Combined document summary.",
    ])

    summarizer = DocumentSummarizer(
        llm,
        chunk_size=4,
        overlap=0,
    )

    text = " ".join(f"word{i}" for i in range(8))
    result = summarizer.summarize_document(text)

    assert result == "Combined document summary."
    assert len(llm.calls) == 3
    assert "First section summary." in llm.calls[2][1]["content"]
    assert "Second section summary." in llm.calls[2][1]["content"]


def test_long_document_reduces_summaries_in_bounded_batches():
    class RepeatingLLM:
        def __init__(self):
            self.calls = []

        def generate(self, messages):
            self.calls.append(messages)
            return "Brief section summary."

    llm = RepeatingLLM()
    summarizer = DocumentSummarizer(
        llm,
        chunk_size=1,
        overlap=0,
    )
    text = " ".join(f"word{index}" for index in range(65))

    result = summarizer.summarize_document(text)

    reduction_prompts = [
        call[1]["content"]
        for call in llm.calls
        if "Section summaries:" in call[1]["content"]
    ]
    assert result == "Brief section summary."
    assert len(reduction_prompts) > 1
    assert all(
        sum(
            line.startswith("Section ")
            and line.endswith(":")
            and line[len("Section "):-1].isdigit()
            for line in prompt.splitlines()
        ) <= 8
        for prompt in reduction_prompts
    )


def test_invalid_llm_client():
    with pytest.raises(TypeError):
        DocumentSummarizer(object())


def test_non_string_document():
    summarizer = DocumentSummarizer(FakeLLM())

    with pytest.raises(TypeError):
        summarizer.summarize_document(123)


def test_empty_document():
    summarizer = DocumentSummarizer(FakeLLM())

    with pytest.raises(ValueError):
        summarizer.summarize_document("   ")


def test_non_string_llm_response():
    llm = FakeLLM([None])
    summarizer = DocumentSummarizer(llm)

    with pytest.raises(TypeError):
        summarizer.summarize_document("Some document text.")


def test_empty_llm_response():
    llm = FakeLLM(["   "])
    summarizer = DocumentSummarizer(llm)

    with pytest.raises(ValueError):
        summarizer.summarize_document("Some document text.")


def test_chunk_size_must_be_positive():
    with pytest.raises(ValueError):
        DocumentSummarizer(FakeLLM(), chunk_size=0)


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        DocumentSummarizer(
            FakeLLM(),
            chunk_size=10,
            overlap=10,
        )


def test_summary_is_stripped():
    llm = FakeLLM(["  Clean summary.  "])
    summarizer = DocumentSummarizer(llm)

    result = summarizer.summarize_document("Short document.")

    assert result == "Clean summary."

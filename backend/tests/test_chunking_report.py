
import json

from backend.app.chunking.chunking_report import generate_chunking_report


def test_generate_chunking_report(tmp_path):

    text = (
        "Natural language processing is interesting. "
        "Machine learning helps computers understand text. "
        "Semantic chunking groups related sentences. "
    ) * 5

    output_file = tmp_path / "report.json"

    report = generate_chunking_report(
        text=text,
        output_path=str(output_file),
        chunk_size=200
    )

    assert output_file.exists()

    assert "configuration" in report
    assert "comparison" in report

    assert "fixed_size" in report["comparison"]
    assert "recursive" in report["comparison"]
    assert "semantic" in report["comparison"]


def test_report_contains_valid_json(tmp_path):

    text = "This is a sample document. " * 10

    output_file = tmp_path / "report.json"

    generate_chunking_report(
        text=text,
        output_path=str(output_file)
    )

    with open(output_file, encoding="utf-8") as file:
        data = json.load(file)

    assert "comparison" in data

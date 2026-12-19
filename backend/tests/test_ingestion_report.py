
import json

from backend.app.evaluation.ingestion_report import generate_ingestion_report


def test_generate_ingestion_report(tmp_path):
    extracted_content = [
        {"page_number": 1, "text": "Natural language processing is useful."},
        {"page_number": 2, "text": "Machine learning processes language."}
    ]

    output_path = tmp_path / "reports" / "ingestion_report.json"

    report = generate_ingestion_report(
        extracted_content=extracted_content,
        output_path=str(output_path),
        expected_text=(
            "Natural language processing is useful. "
            "Machine learning processes language."
        ),
        document_metadata={"document_name": "sample.pdf"},
        location_key="page_number",
        processing_time_seconds=0.25
    )

    assert output_path.exists()
    assert report["evaluation"]["total_items"] == 2
    assert report["evaluation"]["non_empty_items"] == 2
    assert report["evaluation"]["location_preserved"] is True
    assert report["evaluation"]["metadata_preserved"] is False
    assert report["evaluation"]["processing_time_seconds"] == 0.25


def test_report_contains_valid_json(tmp_path):
    extracted_content = [
        {"page_number": 1, "text": "Sample document content."}
    ]

    output_path = tmp_path / "ingestion_report.json"

    generate_ingestion_report(
        extracted_content=extracted_content,
        output_path=str(output_path)
    )

    with output_path.open("r", encoding="utf-8") as file:
        loaded_report = json.load(file)

    assert "configuration" in loaded_report
    assert "evaluation" in loaded_report
    assert loaded_report["evaluation"]["total_items"] == 1


def test_report_records_configuration(tmp_path):
    output_path = tmp_path / "ingestion_report.json"

    report = generate_ingestion_report(
        extracted_content=[{"text": "Test content"}],
        output_path=str(output_path),
        document_metadata={"source": "test.pdf"},
        location_key="page_number"
    )

    assert report["configuration"]["expected_text_provided"] is False
    assert report["configuration"]["metadata_keys"] == ["source"]
    assert report["configuration"]["location_key"] == "page_number"

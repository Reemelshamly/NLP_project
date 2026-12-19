import json
from pathlib import Path

from backend.app.evaluation.ingestion_evaluator import evaluate_ingestion


def generate_ingestion_report(
    extracted_content,
    output_path: str = "ingestion_report.json",
    expected_text: str = None,
    document_metadata: dict = None,
    location_key: str = None,
    processing_time_seconds: float = None
) -> dict:
    """Generate and save a JSON report for document ingestion evaluation."""

    results = evaluate_ingestion(
        extracted_content=extracted_content,
        expected_text=expected_text,
        document_metadata=document_metadata,
        location_key=location_key,
        processing_time_seconds=processing_time_seconds
    )

    report = {
        "configuration": {
            "expected_text_provided": expected_text is not None,
            "metadata_keys": (
                list(document_metadata.keys())
                if document_metadata is not None
                else []
            ),
            "location_key": location_key,
            "processing_time_seconds": processing_time_seconds
        },
        "evaluation": results
    }

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    return report

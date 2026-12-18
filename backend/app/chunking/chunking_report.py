
import json
from pathlib import Path

from backend.app.chunking.chunking_compare import evaluate_chunking


def generate_chunking_report(
    text: str,
    output_path: str = "chunking_report.json",
    chunk_size: int = 500,
    overlap: int = 50,
    similarity_threshold: float = 0.5
) -> dict:

    results = evaluate_chunking(
        text=text,
        chunk_size=chunk_size,
        overlap=overlap,
        similarity_threshold=similarity_threshold
    )

    report = {
        "configuration": {
            "chunk_size": chunk_size,
            "overlap": overlap,
            "similarity_threshold": similarity_threshold
        },
        "comparison": results
    }

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    return report


import sys
from pathlib import Path

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.chunking.chunking_report import generate_chunking_report


# Locate the sample document
document_path = PROJECT_ROOT / "backend" / "tests" / "sample_document.txt"

if not document_path.exists():
    raise FileNotFoundError(
        f"Sample document not found: {document_path}"
    )

text = document_path.read_text(encoding="utf-8")

# Generate comparison report
report_path = PROJECT_ROOT / "backend" / "reports" / "chunking_report.json"

report = generate_chunking_report(
    text=text,
    output_path=str(report_path),
    chunk_size=200,
    overlap=30,
    similarity_threshold=0.5
)

print("\n===== CHUNKING COMPARISON =====")

for strategy, metrics in report["comparison"].items():
    print(f"\nStrategy: {strategy}")
    print(f"Number of chunks: {metrics['number_of_chunks']}")
    print(f"Average length: {metrics['average_chunk_length']}")
    print(f"Processing time: {metrics['processing_time_seconds']} seconds")

print("\nReport saved successfully!")
print(f"Location: {report_path}")

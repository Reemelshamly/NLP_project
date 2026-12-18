
from pathlib import Path
from pypdf import PdfReader


def extract_pdf_text(file_path: str) -> list[dict]:
    """
    Extract text from a PDF document page by page.

    Args:
        file_path: Path to the PDF document.

    Returns:
        A list containing extracted text and page metadata.
    """

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("The provided file must be a PDF.")

    reader = PdfReader(str(pdf_path))

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        extracted_pages.append({
            "page_number": page_number,
            "text": text.strip()
        })

    return extracted_pages

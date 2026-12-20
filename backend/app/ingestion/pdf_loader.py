from typing import List

from langchain_community.document_loaders import PyPDFLoader


def extract_pdf_text(file_path: str) -> list[dict]:
    """
    Extract text from a PDF document page by page using LangChain's PyPDFLoader.

    Args:
        file_path: Path to the PDF document.

    Returns:
        A list containing extracted text and page metadata.
    """

    from pathlib import Path

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("The provided file must be a PDF.")

    loader = PyPDFLoader(str(pdf_path))
    documents = loader.load()

    extracted_pages = []
    for page_number, doc in enumerate(documents, start=1):
        extracted_pages.append({
            "page_number": page_number,
            "text": (doc.page_content or "").strip()
        })

    return extracted_pages

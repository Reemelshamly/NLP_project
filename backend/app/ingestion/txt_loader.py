from pathlib import Path

from langchain_community.document_loaders import TextLoader


def extract_txt_text(file_path: str) -> dict:
    """
    Extract and normalize text from a TXT document using LangChain's TextLoader.

    Tries UTF-8 first and Windows-1252 as a fallback.

    Returns:
        Dictionary containing the extracted text.
    """

    txt_path = Path(file_path)

    if not txt_path.exists():
        raise FileNotFoundError(
            f"TXT file not found: {file_path}"
        )

    if txt_path.suffix.lower() != ".txt":
        raise ValueError("The provided file must be a TXT file.")

    loader = TextLoader(str(txt_path), encoding="utf-8-sig")
    try:
        documents = loader.load()
    except (UnicodeDecodeError, RuntimeError):
        loader = TextLoader(str(txt_path), encoding="cp1252")
        documents = loader.load()

    if not documents:
        raise ValueError("Unable to decode the TXT file.")

    return {
        "text": documents[0].page_content,
    }


from pathlib import Path

from backend.app.ingestion.text_cleaner import normalize_text


def extract_txt_text(file_path: str) -> dict:
    """
    Extract and normalize text from a TXT document.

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

    try:
        text = txt_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = txt_path.read_text(encoding="cp1252")
        except UnicodeDecodeError as error:
            raise ValueError(
                "Unable to decode the TXT file."
            ) from error

    return {
        "text": normalize_text(text)
    }

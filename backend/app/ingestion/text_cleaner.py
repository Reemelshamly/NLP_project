
import re
import unicodedata


def normalize_text(text: str) -> str:
    """
    Clean and normalize extracted document text.

    - Normalize Unicode characters.
    - Remove null characters.
    - Normalize line endings.
    - Remove unnecessary spaces and tabs.
    - Preserve meaningful paragraph breaks.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    # Normalize Unicode characters
    text = unicodedata.normalize("NFC", text)

    # Remove null characters
    text = text.replace("\x00", "")

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove unnecessary spaces and tabs
    lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in text.split("\n")
    ]

    text = "\n".join(lines)

    # Limit consecutive blank lines to two
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()

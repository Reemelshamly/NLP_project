
from typing import List


def recursive_character_chunking(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
    separators: List[str] = None
) -> List[str]:
    """
    Split text recursively using a hierarchy of separators.

    Args:
        text: Input document text.
        chunk_size: Maximum number of characters per chunk.
        overlap: Number of overlapping characters.
        separators: Separators used for recursive splitting.

    Returns:
        List of text chunks.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0:
        raise ValueError("overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    if not text.strip():
        return []

    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    if not isinstance(separators, list):
        raise TypeError("separators must be a list")

    if not all(isinstance(separator, str) for separator in separators):
        raise TypeError("all separators must be strings")

    if not separators or separators[-1] != "":
        raise ValueError("separators must end with an empty string")

    def split_recursively(text_part: str, separator_index: int) -> List[str]:

        if len(text_part) <= chunk_size:
            return [text_part] if text_part else []

        if separator_index >= len(separators):
            return [
                text_part[i:i + chunk_size]
                for i in range(0, len(text_part), chunk_size)
            ]

        separator = separators[separator_index]

        if separator == "":
            pieces = list(text_part)
        else:
            pieces = text_part.split(separator)

        if len(pieces) == 1:
            return split_recursively(text_part, separator_index + 1)

        chunks = []
        current = ""

        for piece in pieces:
            candidate = (
                current + separator + piece
                if current else piece
            )

            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.extend(
                        split_recursively(current, separator_index + 1)
                    )

                current = piece

                if len(current) > chunk_size:
                    chunks.extend(
                        split_recursively(current, separator_index + 1)
                    )
                    current = ""

        if current:
            chunks.extend(
                split_recursively(current, separator_index + 1)
            )

        return chunks

    base_chunks = split_recursively(text, 0)


    if overlap == 0:
        return [chunk.strip() for chunk in base_chunks if chunk.strip()]

    result = []

    for chunk in base_chunks:
        remaining = chunk

        while remaining:
            prefix = result[-1][-overlap:] if result else ""
            available = chunk_size - len(prefix)

            current = remaining[:available]
            remaining = remaining[available:]

            new_chunk = (prefix + current).strip()

            if new_chunk:
                result.append(new_chunk)

    return result


from pptx import Presentation


def extract_pptx_text(file_path: str) -> list[dict]:
    """
    Extract text from a PowerPoint presentation slide by slide.

    Uses python-pptx for extraction, returning LangChain-compatible
    document dictionaries.

    Args:
        file_path: Path to the PPTX document.

    Returns:
        A list containing extracted text and slide metadata.
    """

    from pathlib import Path

    pptx_path = Path(file_path)

    if not pptx_path.exists():
        raise FileNotFoundError(
            f"PPTX file not found: {file_path}"
        )

    if pptx_path.suffix.lower() != ".pptx":
        raise ValueError("The provided file must be a PPTX.")

    presentation = Presentation(str(pptx_path))

    extracted_slides = []

    for slide_number, slide in enumerate(
        presentation.slides, start=1
    ):
        slide_text = []

        for shape in slide.shapes:
            if shape.has_text_frame:
                text = shape.text.strip()

                if text:
                    slide_text.append(text)

            if shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        text = cell.text.strip()

                        if text:
                            slide_text.append(text)

        extracted_slides.append({
            "slide_number": slide_number,
            "text": "\n".join(slide_text),
        })

    return extracted_slides

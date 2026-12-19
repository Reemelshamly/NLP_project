"""Multi-document comparison using an injected LLM."""

import json
from typing import Any, Dict, List, Mapping


class DocumentComparator:
    """Compare multiple documents and validate the comparison results."""

    def __init__(self, llm_client: Any):
        if llm_client is None or not callable(
            getattr(llm_client, "generate", None)
        ):
            raise TypeError(
                "llm_client must provide a callable generate(messages) method"
            )

        self.llm_client = llm_client

    def _validate_documents(
        self,
        documents: Mapping[str, str],
    ) -> Dict[str, str]:
        """Validate and normalize the named documents."""

        if not isinstance(documents, Mapping):
            raise TypeError("documents must be a mapping of names to text")

        if len(documents) < 2:
            raise ValueError("At least two documents are required")

        validated = {}

        for name, text in documents.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Document names must be non-empty strings")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Document '{name}' must contain non-empty text"
                )

            normalized_name = name.strip()

            if normalized_name in validated:
                raise ValueError("Document names must be unique")

            validated[normalized_name] = text.strip()

        return validated

    def _build_messages(
        self,
        documents: Dict[str, str],
    ) -> List[Dict[str, str]]:
        """Build the document-comparison prompt."""

        system_prompt = (
            "You are an expert document comparison assistant. "
            "Compare documents using only the information provided. "
            "Do not invent facts or use outside knowledge. "
            "Distinguish shared information from document-specific "
            "information. Be objective, clear, and concise. "
            "Return valid JSON only, without Markdown fences."
        )

        document_sections = []

        for name, text in documents.items():
            document_sections.append(
                f"Document name: {name}\nContent:\n{text}"
            )

        combined_documents = "\n\n".join(document_sections)

        user_prompt = f"""
Compare the following {len(documents)} documents.

Identify:
1. An overall summary of the comparison.
2. Important similarities shared by the documents.
3. Important differences between the documents.
4. Unique points found in each individual document.

Return JSON in exactly this structure:

{{
    "summary": "Overall comparison summary.",
    "similarities": [
        "A similarity shared by the documents."
    ],
    "differences": [
        "A key difference between the documents."
    ],
    "unique_points": {{
        "Document name": [
            "A point unique to this document."
        ]
    }}
}}

Include every supplied document name as a key in unique_points.
Use empty lists when no similarities, differences, or unique
points can be identified. Do not omit any document.

Documents:

{combined_documents}
"""

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _validate_comparison(
        self,
        data: Any,
        document_names: List[str],
    ) -> Dict[str, Any]:
        """Validate the structure and contents of a comparison."""

        if not isinstance(data, dict):
            raise ValueError(
                "Comparison response must be a JSON object"
            )

        summary = data.get("summary")
        similarities = data.get("similarities")
        differences = data.get("differences")
        unique_points = data.get("unique_points")

        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Comparison summary must be a non-empty string")

        for field_name, field_value in (
            ("similarities", similarities),
            ("differences", differences),
        ):
            if not isinstance(field_value, list):
                raise ValueError(f"'{field_name}' must be a list")

            if any(
                not isinstance(item, str) or not item.strip()
                for item in field_value
            ):
                raise ValueError(
                    f"Every item in '{field_name}' must be a non-empty string"
                )

        if not isinstance(unique_points, dict):
            raise ValueError("'unique_points' must be an object")

        if set(unique_points.keys()) != set(document_names):
            raise ValueError(
                "'unique_points' must contain exactly the supplied "
                "document names"
            )

        validated_unique_points = {}

        for name in document_names:
            points = unique_points[name]

            if not isinstance(points, list):
                raise ValueError(
                    f"Unique points for '{name}' must be a list"
                )

            if any(
                not isinstance(point, str) or not point.strip()
                for point in points
            ):
                raise ValueError(
                    f"Every unique point for '{name}' "
                    "must be a non-empty string"
                )

            validated_unique_points[name] = [
                point.strip() for point in points
            ]

        return {
            "summary": summary.strip(),
            "similarities": [item.strip() for item in similarities],
            "differences": [item.strip() for item in differences],
            "unique_points": validated_unique_points,
        }

    def compare_documents(
        self,
        documents: Mapping[str, str],
    ) -> Dict[str, Any]:
        """Compare at least two named documents."""

        validated_documents = self._validate_documents(documents)

        messages = self._build_messages(validated_documents)
        response = self.llm_client.generate(messages)

        if not isinstance(response, str):
            raise TypeError("LLM response must be a string")

        if not response.strip():
            raise ValueError("LLM returned an empty response")

        try:
            data = json.loads(response)
        except json.JSONDecodeError as exc:
            raise ValueError("LLM returned invalid JSON") from exc

        return self._validate_comparison(
            data,
            list(validated_documents.keys()),
        )

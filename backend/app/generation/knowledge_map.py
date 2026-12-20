"""Knowledge map: extract concepts and relationships from indexed documents."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

from backend.app.generation.notebook_documents import load_notebook_documents
from backend.app.vectorstore.chroma_store import ChromaStore


def extract_concepts_and_relationships(
    llm_client: Any,
    document_texts: Dict[str, str],
    max_concepts: int = 40,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Extract concepts (nodes) and relationships (edges) from document text using
    the LLM.

    Returns (nodes, edges) where:
      - nodes: [{"id": str, "label": str, "group": str, "size": int}]
      - edges: [{"from": str, "to": str, "label": str}]
    """

    if not document_texts:
        return [], []

    # Combine document text into a single corpus, truncating to stay within
    # context limits.
    corpus_parts = []
    for name, text in document_texts.items():
        corpus_parts.append(f"=== DOCUMENT: {name} ===\n{text[:3000]}")
    corpus = "\n\n".join(corpus_parts)

    prompt = (
        "You are a knowledge-graph extractor. Read the documents below and "
        "identify the most important concepts (entities, people, organizations, "
        "technologies, methods, metrics) and the relationships between them.\n\n"
        "Return ONLY a JSON object with two keys: \"nodes\" and \"edges\".\n"
        "- \"nodes\": list of objects with \"id\" (unique short name), \"label\" "
        "(display name), and \"group\" (category like Person, Technology, "
        "Concept, Organization, Method, Metric).\n"
        "- \"edges\": list of objects with \"from\" (node id), \"to\" (node id), "
        "and \"label\" (short relationship phrase, e.g. \"uses\", \"improves\", "
        "\"part of\").\n\n"
        f"Limit to at most {max_concepts} nodes and 60 edges. "
        "Use concise, meaningful labels. Do not include markdown fences.\n\n"
        f"DOCUMENTS:\n{corpus}"
    )

    messages = [
        {"role": "system", "content": "You extract structured knowledge graphs from text."},
        {"role": "user", "content": prompt},
    ]

    try:
        response = llm_client.generate(messages)
    except Exception:  # noqa: BLE001
        return [], []

    # Parse the JSON response, tolerating minor formatting issues.
    text = response.strip()
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Try to find a JSON object inside the text.
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return [], []
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return [], []

    raw_nodes = data.get("nodes", []) if isinstance(data, dict) else []
    raw_edges = data.get("edges", []) if isinstance(data, dict) else []

    nodes: List[Dict[str, Any]] = []
    seen_ids = set()
    for node in raw_nodes:
        if not isinstance(node, dict):
            continue
        nid = str(node.get("id", "")).strip()
        label = str(node.get("label", nid or "Unknown")).strip()
        group = str(node.get("group", "Concept")).strip()
        if not nid or nid in seen_ids:
            continue
        seen_ids.add(nid)
        nodes.append({"id": nid, "label": label, "group": group})

    edges: List[Dict[str, Any]] = []
    valid_ids = {n["id"] for n in nodes}
    for edge in raw_edges:
        if not isinstance(edge, dict):
            continue
        src = str(edge.get("from", "")).strip()
        dst = str(edge.get("to", "")).strip()
        label = str(edge.get("label", "related to")).strip()
        if src in valid_ids and dst in valid_ids and src != dst:
            edges.append({"from": src, "to": dst, "label": label})

    return nodes, edges


def build_knowledge_map(
    llm_client: Any,
    vector_store: ChromaStore,
    notebook_id: str,
    document_names: List[str] | None = None,
    max_concepts: int = 40,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Build a knowledge map from a notebook's indexed documents.

    If document_names is None, all documents in the notebook are used.
    Returns (nodes, edges).
    """

    if document_names is None:
        document_names = vector_store.list_documents(notebook_id)
    if not document_names:
        return [], []

    texts = load_notebook_documents(
        vector_store=vector_store,
        notebook_id=notebook_id,
        document_names=document_names,
    )
    if not texts:
        return [], []

    return extract_concepts_and_relationships(
        llm_client=llm_client,
        document_texts=texts,
        max_concepts=max_concepts,
    )

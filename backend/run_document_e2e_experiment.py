"""Run a real end-to-end academic PDF ingestion and QA experiment.

The experiment uses the production ingestion, embedding, Chroma retrieval,
LangGraph workflow, answer generation, and answer evaluation components.

It uses a temporary Chroma directory so existing project data is untouched.
"""

import argparse
import csv
import json
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.embeddings.embedding_model import EmbeddingModel
from backend.app.graph.build_graph import ContextaGraph
from backend.app.ingestion.document_ingestor import ingest_uploaded_document
from backend.app.llm_client import LLMClient
from backend.app.vectorstore.chroma_store import ChromaStore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "backend" / "reports"

DEFAULT_PDF = (
    Path.home()
    / "OneDrive"
    / "Documents"
    / "Desktop"
    / "bigdataproj"
    / "Report-BigDataAnalystics.pdf"
)

TEST_CASES = [
    {
        "id": "PDF-Q1",
        "question": "What period does the report's weather dataset cover?",
        "expected_terms": ["January 2016", "December 2022"],
        "type": "answerable",
    },
    {
        "id": "PDF-Q2",
        "question": "How many weather events are analyzed in the report?",
        "expected_terms": ["974,972"],
        "type": "answerable",
    },
    {
        "id": "PDF-Q3",
        "question": (
            "How many airport weather stations and US states "
            "are included in the analysis?"
        ),
        "expected_terms": ["235", "44"],
        "type": "answerable",
    },
    {
        "id": "PDF-Q4",
        "question": (
            "Which season has the most weather events, "
            "and how many events were recorded?"
        ),
        "expected_terms": ["Winter", "294,279"],
        "type": "answerable",
    },
    {
        "id": "PDF-Q5",
        "question": (
            "Which month was the busiest in the report, "
            "and how many events were recorded?"
        ),
        "expected_terms": ["February 2019", "18,018"],
        "type": "answerable",
    },
    {
        "id": "PDF-Q6",
        "question": (
            "What was the total financial cost of all the "
            "weather events in the report?"
        ),
        "expected_terms": [],
        "type": "unsupported",
    },
]


def json_safe(value: Any) -> Any:
    """Convert nested values into JSON-compatible values."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def check_expected_terms(answer: str, expected_terms: list[str]) -> bool | None:
    """Perform a simple transparent expected-term check, not semantic scoring."""
    if not expected_terms:
        return None

    normalized_answer = re.sub(r"\s+", " ", answer).casefold()

    return all(
        term.casefold() in normalized_answer
        for term in expected_terms
    )


def extract_state(graph: ContextaGraph, thread_id: str, run_result: dict) -> tuple:
    """Read the latest checkpoint state after graph execution."""
    checkpoint = graph.get_state(thread_id)

    if checkpoint:
        values = checkpoint.get("values", {})
        next_nodes = list(checkpoint.get("next", ()))
    else:
        values = run_result
        next_nodes = []

    return values, next_nodes


def run_experiment(pdf_path: Path, approve_pending: bool = False) -> dict:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("The input document must be a PDF.")

    pdf_bytes = pdf_path.read_bytes()

    if not pdf_bytes:
        raise ValueError("The selected PDF is empty.")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    notebook_id = f"pdf-e2e-{uuid.uuid4().hex[:12]}"

    results = []

    print("=" * 72)
    print("CONTEXTA END-TO-END ACADEMIC PDF EXPERIMENT")
    print("=" * 72)
    print(f"PDF: {pdf_path}")
    print(f"PDF size: {len(pdf_bytes):,} bytes")
    print(f"Notebook: {notebook_id}")
    print("Creating temporary vector database...")

    # The temporary directory is automatically removed after the experiment.
    with tempfile.TemporaryDirectory(prefix="contexta_pdf_e2e_", ignore_cleanup_errors=True) as temp_dir:
        vector_store = ChromaStore(persist_directory=temp_dir)
        embedding_model = EmbeddingModel()
        llm_client = LLMClient()

        print("\n[1/3] Ingesting the real PDF...")

        ingestion = ingest_uploaded_document(
            file_name=pdf_path.name,
            file_content=pdf_bytes,
            notebook_id=notebook_id,
            vector_store=vector_store,
            embedding_model=embedding_model,
        )

        print(f"Document ID: {ingestion['document_id']}")
        print(f"Chunks created: {ingestion['chunk_count']}")

        if ingestion["chunk_count"] <= 0:
            raise RuntimeError("PDF ingestion produced no chunks.")

        print("\n[2/3] Building the actual Contexta graph...")

        graph = ContextaGraph(
            llm_client=llm_client,
            vector_store=vector_store,
            embedding_model=embedding_model,
            top_k=5,
            max_retries=2,
        )

        print("\n[3/3] Running question-answering test cases...")

        for index, case in enumerate(TEST_CASES, start=1):
            print("\n" + "-" * 72)
            print(f"{case['id']} ({index}/{len(TEST_CASES)})")
            print(f"Question: {case['question']}")

            thread_id = f"{notebook_id}-{case['id']}"

            try:
                run_result = graph.run(
                    query=case["question"],
                    notebook_id=notebook_id,
                    thread_id=thread_id,
                    document_summaries=[],
                    selected_document_names=[pdf_path.name],
                )

                values, next_nodes = extract_state(
                    graph,
                    thread_id,
                    run_result,
                )

                approval_status = values.get("approval_status")
                # A scheduled human_approval node means the graph paused.
                if "human_approval" in next_nodes:
                    approval_status = "pending"
                programmatic_approval = False

                # Approval is never automatic unless explicitly requested.
                if (
                    approve_pending
                    and approval_status == "pending"
                    and "human_approval" in next_nodes
                ):
                    print("Resuming pending approval (programmatic test)...")

                    run_result = graph.resume(
                        thread_id=thread_id,
                        decision=True,
                    )

                    values, next_nodes = extract_state(
                        graph,
                        thread_id,
                        run_result,
                    )

                    approval_status = values.get("approval_status")
                    programmatic_approval = True

                answer = (
                    values.get("final_answer")
                    or values.get("answer")
                    or ""
                )

                evaluation = values.get("answer_evaluation") or {}
                retrieved_chunks = values.get("retrieved_chunks") or []
                relevant_chunks = values.get("relevant_chunks") or []

                if not isinstance(retrieved_chunks, list):
                    retrieved_chunks = []

                if not isinstance(relevant_chunks, list):
                    relevant_chunks = []

                evidence_chunks = (
                    relevant_chunks if relevant_chunks else retrieved_chunks
                )

                if approval_status == "pending":
                    outcome = "pending_human_approval"
                elif approval_status == "approved":
                    outcome = (
                        "approved_programmatically"
                        if programmatic_approval
                        else "approved"
                    )
                elif approval_status == "rejected":
                    outcome = "rejected"
                elif evaluation.get("should_abstain") is True:
                    outcome = "abstain_route_no_final_answer"
                elif (
                    evaluation.get("passed") is False
                    and values.get("answer_retry_status") == "exhausted"
                ):
                    outcome = "retries_exhausted_no_final_answer"
                elif values.get("final_answer"):
                    outcome = "completed"
                elif answer:
                    outcome = "answer_without_final_approval"
                else:
                    outcome = "completed_without_answer"

                expected_check = check_expected_terms(
                    answer,
                    case["expected_terms"],
                )

                record = {
                    "case_id": case["id"],
                    "question": case["question"],
                    "case_type": case["type"],
                    "expected_terms": case["expected_terms"],
                    "answer": answer,
                    "final_answer": values.get("final_answer"),
                    "outcome": outcome,
                    "approval_status": approval_status,
                    "programmatic_approval": programmatic_approval,
                    "next_nodes": next_nodes,
                    "retrieval_path": values.get("retrieval_path", []),
                    "retrieved_chunk_count": len(retrieved_chunks),
                    "evidence_chunk_count": len(evidence_chunks),
                    "evidence_chunks": evidence_chunks,
                    "answer_retry_count": values.get("answer_retry_count", 0),
                    "answer_retry_status": values.get("answer_retry_status"),
                    "answer_evaluation": evaluation,
                    "expected_terms_match": expected_check,
                    "error": None,
                }

                print(f"Next graph nodes: {next_nodes}")
                print(f"Approval status: {approval_status}")
                print(f"Outcome: {outcome}")
                print(f"Retrieved evidence chunks: {len(evidence_chunks)}")
                print(f"Evaluation passed: {evaluation.get('passed')}")
                print(f"Expected terms match: {expected_check}")

                if answer:
                    print(f"Answer: {answer[:700]}")
                else:
                    print("Answer: <no answer returned>")

            except Exception as exc:
                record = {
                    "case_id": case["id"],
                    "question": case["question"],
                    "case_type": case["type"],
                    "expected_terms": case["expected_terms"],
                    "answer": "",
                    "final_answer": None,
                    "outcome": "error",
                    "approval_status": None,
                    "programmatic_approval": False,
                    "next_nodes": [],
                    "retrieval_path": [],
                    "retrieved_chunk_count": 0,
                    "evidence_chunk_count": 0,
                    "evidence_chunks": [],
                    "answer_retry_count": 0,
                    "answer_retry_status": None,
                    "answer_evaluation": {},
                    "expected_terms_match": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }

                print(f"ERROR: {record['error']}")

            results.append(record)

    answerable = [r for r in results if r["case_type"] == "answerable"]
    unsupported = [r for r in results if r["case_type"] == "unsupported"]

    completed = sum(
        r["outcome"] in {
            "completed",
            "approved",
            "approved_programmatically",
        }
        for r in results
    )

    passed_evaluations = sum(
        r["answer_evaluation"].get("passed") is True
        for r in results
    )

    expected_matches = [
        r["expected_terms_match"]
        for r in answerable
        if r["expected_terms_match"] is not None
    ]

    summary = {
        "experiment": "end_to_end_academic_pdf_ingestion_and_qa",
        "timestamp_utc": timestamp,
        "source_file": pdf_path.name,
        "source_file_size_bytes": len(pdf_bytes),
        "notebook_id": notebook_id,
        "ingestion": {
            "document_id": ingestion["document_id"],
            "chunk_count": ingestion["chunk_count"],
        },
        "configuration": {
            "top_k": 5,
            "max_retries": 2,
            "programmatic_approval_enabled": approve_pending,
            "embedding_model": "all-MiniLM-L6-v2",
        },
        "totals": {
            "test_cases": len(results),
            "answerable_cases": len(answerable),
            "unsupported_cases": len(unsupported),
            "completed_or_approved_cases": completed,
            "passed_answer_evaluations": passed_evaluations,
            "answerable_expected_term_matches": sum(expected_matches),
            "answerable_expected_term_checks": len(expected_matches),
            "errors": sum(r["outcome"] == "error" for r in results),
            "pending_human_approval": sum(
                r["outcome"] == "pending_human_approval"
                for r in results
            ),
        },
        "methodology_note": (
            "This is a small end-to-end experiment using one real academic "
            "PDF. Expected-term matching is a simple lexical check, not a "
            "semantic accuracy metric. LLM evaluation scores are reported "
            "as returned by the configured evaluator. Pending human "
            "approval is not counted as human-approved."
        ),
        "results": results,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    json_path = REPORTS_DIR / f"document_e2e_experiment_{timestamp}.json"
    csv_path = REPORTS_DIR / f"document_e2e_experiment_{timestamp}.csv"

    json_path.write_text(
        json.dumps(json_safe(summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    csv_columns = [
        "case_id",
        "question",
        "case_type",
        "answer",
        "outcome",
        "approval_status",
        "programmatic_approval",
        "retrieved_chunk_count",
        "evidence_chunk_count",
        "answer_retry_count",
        "answer_retry_status",
        "evaluation_passed",
        "faithfulness_score",
        "relevance_score",
        "should_abstain",
        "expected_terms_match",
        "retrieval_path",
        "error",
    ]

    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=csv_columns)
        writer.writeheader()

        for result in results:
            evaluation = result.get("answer_evaluation") or {}

            writer.writerow({
                "case_id": result["case_id"],
                "question": result["question"],
                "case_type": result["case_type"],
                "answer": result["answer"],
                "outcome": result["outcome"],
                "approval_status": result["approval_status"],
                "programmatic_approval": result["programmatic_approval"],
                "retrieved_chunk_count": result["retrieved_chunk_count"],
                "evidence_chunk_count": result["evidence_chunk_count"],
                "answer_retry_count": result["answer_retry_count"],
                "answer_retry_status": result["answer_retry_status"],
                "evaluation_passed": evaluation.get("passed"),
                "faithfulness_score": evaluation.get("faithfulness_score"),
                "relevance_score": evaluation.get("relevance_score"),
                "should_abstain": evaluation.get("should_abstain"),
                "expected_terms_match": result["expected_terms_match"],
                "retrieval_path": " -> ".join(
                    result["retrieval_path"]
                ),
                "error": result["error"],
            })

    print("\n" + "=" * 72)
    print("EXPERIMENT SUMMARY")
    print("=" * 72)
    print(json.dumps(summary["totals"], indent=2))
    print(f"\nJSON results: {json_path}")
    print(f"CSV results:  {csv_path}")
    print("\nThe temporary Chroma database has been removed.")
    print("Existing project vector-store data was not modified.")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Run the real Contexta academic PDF E2E experiment."
    )

    parser.add_argument(
        "--pdf",
        type=Path,
        default=DEFAULT_PDF,
        help="Path to the academic PDF.",
    )

    parser.add_argument(
        "--approve-pending",
        action="store_true",
        help=(
            "Programmatically approve answers paused at HITL. "
            "Use only to test the resume path; this is not human review."
        ),
    )

    args = parser.parse_args()

    try:
        run_experiment(
            pdf_path=args.pdf.expanduser().resolve(),
            approve_pending=args.approve_pending,
        )
    except Exception as exc:
        raise SystemExit(
            f"Experiment failed: {type(exc).__name__}: {exc}"
        ) from exc


if __name__ == "__main__":
    main()

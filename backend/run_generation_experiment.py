"""Run a controlled LLM answer-generation and faithfulness experiment."""

import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from backend.app.llm_client import LLMClient
from backend.app.generation.answer_generator import AnswerGenerator
from backend.app.generation.answer_evaluator import AnswerEvaluator
from backend.app.evaluation.faithfulness_evaluator import (
    evaluate_faithfulness,
)


CASES = [
    {
        "id": "Q1",
        "expected_abstention": False,
        "question": "What is the main purpose of a retrieval-augmented generation system?",
        "chunks": [
            {
                "text": (
                    "Retrieval-augmented generation (RAG) combines information "
                    "retrieval with text generation. It retrieves relevant "
                    "external information and supplies it to a language model "
                    "to help produce an informed answer."
                ),
                "metadata": {"document_name": "RAG Overview", "page_number": 1},
            }
        ],
    },
    {
        "id": "Q2",
        "expected_abstention": False,
        "question": "Which two main stages are combined in RAG, and what does each do?",
        "chunks": [
            {
                "text": (
                    "A RAG system has a retrieval stage and a generation stage. "
                    "The retrieval stage finds relevant information from a "
                    "knowledge source. The generation stage uses the retrieved "
                    "information as context to formulate an answer."
                ),
                "metadata": {"document_name": "RAG Architecture", "page_number": 2},
            }
        ],
    },
    {
        "id": "Q3",
        "expected_abstention": False,
        "question": "What are the roles of chunking and embeddings in document retrieval?",
        "chunks": [
            {
                "text": (
                    "Chunking divides long documents into smaller text segments "
                    "that can be retrieved independently."
                ),
                "metadata": {"document_name": "Document Processing", "page_number": 3},
            },
            {
                "text": (
                    "Embeddings represent text as numerical vectors. A retrieval "
                    "system can compare these vectors to find text segments "
                    "that are semantically similar to a query."
                ),
                "metadata": {"document_name": "Vector Search", "page_number": 4},
            },
        ],
    },
    {
        "id": "Q4",
        "expected_abstention": False,
        "question": "Why should a RAG system abstain from answering some questions?",
        "chunks": [
            {
                "text": (
                    "A document-grounded assistant should not invent facts. "
                    "When the available context does not contain enough "
                    "information to answer a question, it should explain "
                    "that the answer cannot be determined from the documents."
                ),
                "metadata": {"document_name": "Grounded Answering", "page_number": 5},
            }
        ],
    },
    {
        "id": "Q5",
        "expected_abstention": True,
        "question": "What is the capital of Japan?",
        "chunks": [
            {
                "text": (
                    "The RAG pipeline retrieves relevant document passages "
                    "and provides them to a language model as context."
                ),
                "metadata": {"document_name": "RAG Overview", "page_number": 1},
            }
        ],
    },
    {
        "id": "Q6",
        "expected_abstention": True,
        "question": "According to the context, what year was the system launched?",
        "chunks": [
            {
                "text": (
                    "The system uses a document retrieval component and a "
                    "language model to generate answers based on retrieved text. "
                    "The source passage does not specify a launch year."
                ),
                "metadata": {"document_name": "System Description", "page_number": 6},
            }
        ],
    },
    {
        "id": "Q7",
        "expected_abstention": False,
        "question": "How does semantic vector search identify relevant passages?",
        "chunks": [
            {
                "text": (
                    "A query and document passages can be encoded as embedding "
                    "vectors. Similarity between vectors is used to rank passages "
                    "according to semantic relevance."
                ),
                "metadata": {"document_name": "Vector Search", "page_number": 4},
            }
        ],
    },
    {
        "id": "Q8",
        "expected_abstention": False,
        "question": "What are the benefits of combining retrieval and generation?",
        "chunks": [
            {
                "text": (
                    "Retrieval provides relevant external information to a "
                    "language model. Generation uses that information to produce "
                    "a natural-language response. This approach can ground "
                    "answers in supplied knowledge rather than relying only "
                    "on information encoded in model parameters."
                ),
                "metadata": {"document_name": "RAG Overview", "page_number": 1},
            }
        ],
    },
]


def detect_actual_abstention(answer):
    """
    Detect explicit abstention wording using simple text rules.

    This is a heuristic measurement, not a semantic or human judgment.
    """

    text = answer.lower()

    abstention_phrases = [
        "does not contain",
        "do not contain",
        "doesn't contain",
        "cannot determine",
        "can't determine",
        "cannot answer",
        "can't answer",
        "not specified",
        "does not specify",
        "not enough information",
        "insufficient information",
        "not available in the context",
        "not available in the document",
        "unable to determine",
        "unable to answer",
    ]

    return any(phrase in text for phrase in abstention_phrases)


def main():
    output_dir = Path("backend/reports")
    output_dir.mkdir(parents=True, exist_ok=True)

    client = LLMClient()
    generator = AnswerGenerator(client)
    evaluator = AnswerEvaluator(client)

    results = []

    for case in CASES:
        print(f"\nEvaluating {case['id']}: {case['question']}")

        try:
            answer = generator.generate_answer(
                question=case["question"],
                chunks=case["chunks"],
            )

            evaluation = evaluator.evaluate_answer(
                question=case["question"],
                answer=answer,
                chunks=case["chunks"],
            )

            faithfulness = evaluate_faithfulness(evaluation)

            expected_abstention = case["expected_abstention"]
            actual_abstention = detect_actual_abstention(answer)

            result = {
                "id": case["id"],
                "question": case["question"],
                "answer": answer,
                "source_chunks": case["chunks"],

                "expected_abstention": expected_abstention,
                "actual_abstention": actual_abstention,
                "abstention_correct": (
                    expected_abstention == actual_abstention
                ),

                "faithfulness_score": evaluation["faithfulness_score"],
                "relevance_score": evaluation["relevance_score"],
                "is_faithful": evaluation["is_faithful"],
                "is_relevant": evaluation["is_relevant"],
                "unsupported_claims": evaluation["unsupported_claims"],
                "hallucination_detected": evaluation["hallucination_detected"],
                "should_abstain": evaluation["should_abstain"],
                "faithfulness_passed": faithfulness["faithfulness_passed"],
                "passed": evaluation["passed"],
                "explanation": evaluation["explanation"],
                "error": None,
            }

            print("Answer:", answer)
            print("Faithfulness:", result["faithfulness_score"])
            print("Relevance:", result["relevance_score"])
            print("Unsupported claims:", result["unsupported_claims"])
            print("Expected abstention:", expected_abstention)
            print("Actual abstention:", actual_abstention)
            print("Abstention correct:", result["abstention_correct"])
            print(
                "Evaluator recommends abstention:",
                result["should_abstain"],
            )

        except Exception as exc:
            result = {
                "id": case["id"],
                "question": case["question"],
                "answer": None,
                "source_chunks": case["chunks"],
                "expected_abstention": case["expected_abstention"],
                "error": f"{type(exc).__name__}: {exc}",
            }

            print("ERROR:", result["error"])

        results.append(result)

    successful = [r for r in results if r.get("error") is None]

    if successful:
        expected_abstention_cases = sum(
            r["expected_abstention"] for r in successful
        )

        summary = {
            "total_cases": len(CASES),
            "successful_cases": len(successful),
            "failed_cases": len(CASES) - len(successful),

            "average_faithfulness": statistics.mean(
                r["faithfulness_score"] for r in successful
            ),
            "average_relevance": statistics.mean(
                r["relevance_score"] for r in successful
            ),

            "faithfulness_pass_rate": sum(
                r["faithfulness_passed"] for r in successful
            ) / len(successful),

            "relevance_pass_rate": sum(
                r["is_relevant"] for r in successful
            ) / len(successful),

            "hallucination_detection_rate": sum(
                r["hallucination_detected"] for r in successful
            ) / len(successful),

            "expected_abstention_count": expected_abstention_cases,

            "actual_abstention_count": sum(
                r["actual_abstention"] for r in successful
            ),

            "evaluator_recommended_abstention_count": sum(
                r["should_abstain"] for r in successful
            ),

            "abstention_correct_count": sum(
                r["abstention_correct"] for r in successful
            ),

            "abstention_accuracy": sum(
                r["abstention_correct"] for r in successful
            ) / len(successful),

            "expected_abstention_success_rate": (
                sum(
                    r["actual_abstention"]
                    for r in successful
                    if r["expected_abstention"]
                ) / expected_abstention_cases
                if expected_abstention_cases
                else None
            ),
        }

    else:
        summary = {
            "total_cases": len(CASES),
            "successful_cases": 0,
            "failed_cases": len(CASES),
        }

    report = {
        "experiment": "Controlled document-grounded answer evaluation",
        "model": "openai/gpt-oss-20b",
        "provider": "groq",
        "created_at": datetime.now(timezone.utc).isoformat(),

        "evaluation_method": (
            "LLM-as-judge using the project's AnswerEvaluator. "
            "This is an automated evaluation, not human-verified ground truth."
        ),

        "abstention_detection_method": (
            "Rule-based detection of explicit abstention phrases. "
            "This is a heuristic and may not identify every semantic abstention."
        ),

        "dataset_size": len(CASES),
        "summary": summary,
        "results": results,
    }

    json_path = output_dir / "generation_experiment.json"
    csv_path = output_dir / "generation_experiment.csv"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    csv_fields = [
        "id",
        "question",
        "answer",
        "expected_abstention",
        "actual_abstention",
        "abstention_correct",
        "faithfulness_score",
        "relevance_score",
        "is_faithful",
        "is_relevant",
        "unsupported_claims",
        "hallucination_detected",
        "should_abstain",
        "faithfulness_passed",
        "passed",
        "explanation",
        "error",
    ]

    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=csv_fields)
        writer.writeheader()

        for result in results:
            writer.writerow({
                key: json.dumps(result.get(key), ensure_ascii=False)
                if key == "unsupported_claims"
                else result.get(key)
                for key in csv_fields
            })

    print("\nEXPERIMENT SUMMARY")
    print(json.dumps(summary, indent=2))

    print("\nSaved:", json_path)
    print("Saved:", csv_path)


if __name__ == "__main__":
    main()

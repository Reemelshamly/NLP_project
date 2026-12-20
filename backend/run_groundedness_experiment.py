"""Run claim-level groundedness evaluation on the saved generation experiment."""

import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from backend.app.evaluation.groundedness_evaluator import GroundednessEvaluator
from backend.app.llm_client import LLMClient


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "backend" / "reports" / "generation_experiment.json"
OUTPUT_JSON = PROJECT_ROOT / "backend" / "reports" / "groundedness_experiment.json"
OUTPUT_CSV = PROJECT_ROOT / "backend" / "reports" / "groundedness_experiment.csv"


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Generation experiment report not found: {INPUT_PATH}"
        )

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        generation_report = json.load(file)

    cases = generation_report.get("results", [])

    if not isinstance(cases, list) or not cases:
        raise ValueError("The generation report contains no evaluation cases.")

    llm_client = LLMClient()
    evaluator = GroundednessEvaluator(
        llm_client=llm_client,
        groundedness_threshold=0.8,
    )

    results = []

    print(f"Loaded {len(cases)} cases from {INPUT_PATH}")
    print("Starting groundedness evaluation...\n")

    for case in cases:
        case_id = case.get("id", "UNKNOWN")
        question = case.get("question", "")
        answer = case.get("answer", "")
        chunks = case.get("source_chunks", [])

        print(f"Evaluating {case_id}...")

        try:
            evaluation = evaluator.evaluate_answer(
                question=question,
                answer=answer,
                chunks=chunks,
            )

            result = {
                "id": case_id,
                "question": question,
                "answer": answer,
                "groundedness_applicable": evaluation["groundedness_applicable"],
                "groundedness_score": evaluation["groundedness_score"],
                "groundedness_passed": evaluation["groundedness_passed"],
                "total_claims": evaluation["total_claims"],
                "supported_claims": evaluation["supported_claims"],
                "partially_supported_claims": evaluation[
                    "partially_supported_claims"
                ],
                "unsupported_claims_count": evaluation[
                    "unsupported_claims_count"
                ],
                "claims": evaluation["claims"],
                "explanation": evaluation["explanation"],
                "error": None,
            }

            results.append(result)

            score = result["groundedness_score"]
            if score is None:
                print(f"  {case_id}: Not applicable (no factual claims)")
            else:
                print(
                    f"  {case_id}: groundedness={score:.2f}, "
                    f"claims={result['total_claims']}, "
                    f"passed={result['groundedness_passed']}"
                )

        except Exception as exc:
            print(f"  {case_id}: ERROR - {exc}")

            results.append(
                {
                    "id": case_id,
                    "question": question,
                    "answer": answer,
                    "groundedness_applicable": None,
                    "groundedness_score": None,
                    "groundedness_passed": None,
                    "total_claims": None,
                    "supported_claims": None,
                    "partially_supported_claims": None,
                    "unsupported_claims_count": None,
                    "claims": [],
                    "explanation": "",
                    "error": str(exc),
                }
            )

    successful = [
        result for result in results if result["error"] is None
    ]

    applicable = [
        result
        for result in successful
        if result["groundedness_applicable"] is True
    ]

    scores = [
        result["groundedness_score"]
        for result in applicable
    ]

    summary = {
        "total_cases": len(cases),
        "successful_cases": len(successful),
        "failed_cases": len(cases) - len(successful),
        "applicable_cases": len(applicable),
        "not_applicable_cases": sum(
            result["groundedness_applicable"] is False
            for result in successful
        ),
        "average_groundedness": (
            round(statistics.mean(scores), 4) if scores else None
        ),
        "groundedness_pass_rate": (
            round(
                sum(
                    result["groundedness_passed"] is True
                    for result in applicable
                ) / len(applicable),
                4,
            )
            if applicable
            else None
        ),
        "total_factual_claims": sum(
            result["total_claims"] or 0 for result in applicable
        ),
        "supported_claims": sum(
            result["supported_claims"] or 0 for result in applicable
        ),
        "partially_supported_claims": sum(
            result["partially_supported_claims"] or 0
            for result in applicable
        ),
        "unsupported_claims": sum(
            result["unsupported_claims_count"] or 0
            for result in applicable
        ),
    }

    report = {
        "experiment": "Claim-level answer groundedness evaluation",
        "model": generation_report.get("model"),
        "provider": generation_report.get("provider"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_method": (
            "LLM-as-judge claim extraction and support classification. "
            "Scores are calculated deterministically from the returned "
            "claim labels. Results are automated and not human-verified."
        ),
        "scoring": {
            "supported": 1.0,
            "partially_supported": 0.5,
            "unsupported": 0.0,
            "threshold": 0.8,
            "pass_condition": (
                "Score meets the threshold and there are no unsupported claims."
            ),
            "no_factual_claims": (
                "Not applicable; excluded from the average."
            ),
        },
        "dataset_size": len(cases),
        "summary": summary,
        "results": results,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_JSON.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    csv_fields = [
        "id",
        "groundedness_applicable",
        "groundedness_score",
        "groundedness_passed",
        "total_claims",
        "supported_claims",
        "partially_supported_claims",
        "unsupported_claims_count",
        "explanation",
        "error",
    ]

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=csv_fields)
        writer.writeheader()

        for result in results:
            writer.writerow(
                {field: result.get(field) for field in csv_fields}
            )

    print("\nGroundedness experiment completed.")
    print(f"Successful cases: {summary['successful_cases']}")
    print(f"Failed cases: {summary['failed_cases']}")
    print(f"Applicable cases: {summary['applicable_cases']}")
    print(f"Not applicable cases: {summary['not_applicable_cases']}")
    print(f"Average groundedness: {summary['average_groundedness']}")
    print(f"Groundedness pass rate: {summary['groundedness_pass_rate']}")
    print(f"JSON report: {OUTPUT_JSON}")
    print(f"CSV report: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
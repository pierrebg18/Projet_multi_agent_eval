"""Exécute le dataset plusieurs fois et enregistre sorties, scores et coûts."""

import argparse
import json
import statistics
import time
from pathlib import Path

from config import DEFAULT_CONFIG
from scoring import score
from workflow import get_runtime, run_workflow


def main():
    """Lance les répétitions demandées et écrit le rapport JSON de baseline."""
    parser = argparse.ArgumentParser(description="Exécute le workflow et mesure ses scores de référence.")
    parser.add_argument("--repeats", type=int, default=3, help="Répétitions de chaque question (défaut : 3).")
    parser.add_argument("--limit", type=int, help="Nombre de questions à exécuter, utile pour un test rapide.")
    parser.add_argument("--output", type=Path, default=Path("baseline_results.json"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats doit être supérieur ou égal à 1")

    dataset_path = Path(__file__).parent / "evaluation.json"
    questions = json.loads(dataset_path.read_text(encoding="utf-8"))
    if args.limit is not None:
        questions = questions[:max(0, args.limit)]

    runtime = get_runtime(DEFAULT_CONFIG)
    results = []
    for repeat in range(1, args.repeats + 1):
        for index, expected in enumerate(questions, start=1):
            start = time.time()
            output = run_workflow(expected["question"], DEFAULT_CONFIG)
            metrics = score(output, expected, DEFAULT_CONFIG)
            usage = runtime.usage_summary()
            result = {
                "question_index": index,
                "repeat": repeat,
                "question": expected["question"],
                "citation_precision": metrics["citation_precision"],
                "fact_coverage": metrics["fact_coverage"],
                "workflow_calls": sum(item["appels"] for role, item in usage.items() if role != "juge"),
                "usage_by_role": usage,
                "elapsed_seconds": round(time.time() - start, 2),
                "output": output,
                "citation_details": metrics["citation_details"],
            }
            results.append(result)
            print(
                f"question {index}/{len(questions)}, répétition {repeat}/{args.repeats} : "
                f"citations={result['citation_precision']:.2f}, faits={result['fact_coverage']:.2f}"
            )

    summary = {
        "runs": len(results),
        "mean_citation_precision": statistics.fmean(row["citation_precision"] for row in results) if results else 0.0,
        "mean_fact_coverage": statistics.fmean(row["fact_coverage"] for row in results) if results else 0.0,
    }
    payload = {"config": {key: str(value) for key, value in vars(DEFAULT_CONFIG).items()}, "summary": summary, "results": results}
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Moyennes ({summary['runs']} exécutions) : citations={summary['mean_citation_precision']:.2f}, "
        f"faits={summary['mean_fact_coverage']:.2f}"
    )
    print(f"Résultats enregistrés dans {args.output}")


if __name__ == "__main__":
    main()
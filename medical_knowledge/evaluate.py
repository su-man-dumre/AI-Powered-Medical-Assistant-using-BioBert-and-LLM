
"""
Measure retrieval quality: Precision@5, Recall@5 and MRR.

Usage:
    python evaluate.py
        Evaluate original Dataset A.

    python evaluate.py hybrid_retrieval eval_questions_v2.json
        Evaluate Dataset B.

    python evaluate.py hybrid_retrieval_old eval_questions.json
        Compare with the original retrieval system.
"""

import contextlib
import importlib
import io
import json
import sys
from pathlib import Path

K = 5


def main():

    name = sys.argv[1] if len(sys.argv) > 1 else "hybrid_retrieval"

    dataset_name = (
        sys.argv[2] if len(sys.argv) > 2 else "eval_questions.json"
    )

    dataset_path = Path(__file__).parent / dataset_name

    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        return

    retrieval = importlib.import_module(name)

    questions = json.loads(
        dataset_path.read_text(encoding="utf-8")
    )

    known = {
        m.get("title", "").lower()
        for m in retrieval.metadatas
    }

    precision = recall = reciprocal = 0.0
    used = 0
    missing = set()
    failures = []

    for item in questions:

        expected = {
            title.lower()
            for title in item["expected"]
        }

        missing |= expected - known
        expected &= known

        if not expected:
            continue

        with contextlib.redirect_stdout(io.StringIO()):
            final = retrieval.hybrid_search(
                item["question"]
            )[3]

        titles = [
            r["metadata"].get("title", "").lower()
            for r in final[:K]
        ]

        hits = [
            title in expected
            for title in titles
        ]

        used += 1
        precision += sum(hits) / K

        recall += (
            len(expected & set(titles)) / len(expected)
        )

        if True in hits:
            reciprocal += 1 / (hits.index(True) + 1)

        if not hits or not hits[0]:
            failures.append(
                (item["question"], titles[:3])
            )

    if missing:
        print(
            "Labels not found in your corpus (fix these):",
            sorted(missing)
        )

    if not used:
        print(
            "No question has a label that exists in the corpus."
        )
        return

    print(f"\nRetrieval system: {name}")
    print(f"Dataset: {dataset_name}")
    print(f"\n{name}: {used} of {len(questions)} questions scored")

    print(f"Precision@{K}: {precision / used:.3f}")
    print(f"Recall@{K}:    {recall / used:.3f}")
    print(f"MRR:          {reciprocal / used:.3f}")

    print(f"\nWrong top result ({len(failures)}):")

    for question, titles in failures:
        print(" ", question, "->", titles)


if __name__ == "__main__":
    main()

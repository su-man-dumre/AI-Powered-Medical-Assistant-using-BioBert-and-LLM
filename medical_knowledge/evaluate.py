
"""
Evaluate medical RAG retrieval quality.

Supports:
- Binary relevance: existing "expected" dataset format
- Graded relevance: new "relevance" dataset format

Metrics:
- Precision@5
- Recall@5
- MRR
- nDCG@5
"""

import contextlib
import importlib
import io
import json
import math
import sys
from pathlib import Path

K = 5


def dcg(relevances):
    return sum(
        (2 ** score - 1) / math.log2(rank + 1)
        for rank, score in enumerate(relevances, 1)
    )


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

    precision = recall = reciprocal = ndcg = 0.0
    used = 0
    missing = set()
    failures = []

    for item in questions:

        if "relevance" in item:
            relevance = {
                title.lower(): int(score)
                for title, score in item["relevance"].items()
            }
        else:
            relevance = {
                title.lower(): 2
                for title in item.get("expected", [])
            }

        missing |= set(relevance) - known

        relevance = {
            title: score
            for title, score in relevance.items()
            if title in known
        }

        if not any(score > 0 for score in relevance.values()):
            continue

        with contextlib.redirect_stdout(io.StringIO()):
            final = retrieval.hybrid_search(item["question"])[3]

        titles = [
            r["metadata"].get("title", "").lower()
            for r in final[:K]
        ]

        scores = [
            relevance.get(title, 0)
            for title in titles
        ]

        relevant_titles = {
            title for title, score in relevance.items()
            if score > 0
        }

        used += 1

        precision += sum(score > 0 for score in scores) / K

        retrieved_relevant = set(titles) & relevant_titles

        recall += (
            len(retrieved_relevant) / len(relevant_titles)
        )

        first_relevant = next(
            (i for i, score in enumerate(scores, 1) if score > 0),
            None
        )

        if first_relevant:
            reciprocal += 1 / first_relevant

        ideal = sorted(relevance.values(), reverse=True)[:K]

        actual_dcg = dcg(scores)
        ideal_dcg = dcg(ideal)

        if ideal_dcg > 0:
            ndcg += actual_dcg / ideal_dcg

        if not scores or scores[0] == 0:
            failures.append((item["question"], titles[:3]))

    if missing:
        print(
            "\nLabels not found in corpus:",
            sorted(missing)
        )

    if not used:
        print("No questions could be evaluated.")
        return

    print(f"\nRetrieval system: {name}")
    print(f"Dataset: {dataset_name}")
    print(f"Questions scored: {used}/{len(questions)}")

    print(f"\nPrecision@{K}: {precision / used:.3f}")
    print(f"Recall@{K}:    {recall / used:.3f}")
    print(f"MRR:           {reciprocal / used:.3f}")
    print(f"nDCG@{K}:       {ndcg / used:.3f}")

    print(f"\nWrong top result ({len(failures)}):")

    for question, titles in failures:
        print(" ", question, "->", titles)


if __name__ == "__main__":
    main()

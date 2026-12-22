import contextlib
import csv
import importlib
import io
import json
from pathlib import Path

base = Path("medical_knowledge")
questions = json.loads(
    (base / "eval_questions_v3.json").read_text(encoding="utf-8")
)

retrieval = importlib.import_module("hybrid_retrieval")

with open(base / "top5_audit_v3.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["Question", "Rank", "Retrieved Title", "Expected Relevant"])

    for item in questions:
        expected = {x.lower() for x in item["expected"]}

        with contextlib.redirect_stdout(io.StringIO()):
            results = retrieval.hybrid_search(item["question"])[3]

        for rank, result in enumerate(results[:5], 1):
            title = result["metadata"].get("title", "")
            writer.writerow([
                item["question"],
                rank,
                title,
                "Yes" if title.lower() in expected else "No"
            ])

print("Audit completed!")
print("File: medical_knowledge/top5_audit_v3.csv")

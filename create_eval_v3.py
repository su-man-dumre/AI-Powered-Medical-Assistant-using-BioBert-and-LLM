import json
from pathlib import Path

base = Path("medical_knowledge")
source = base / "eval_questions_v2.json"
target = base / "eval_questions_v3.json"

questions = json.loads(source.read_text(encoding="utf-8"))

updates = {
    "What tests can help diagnose heart disease?": [
        "Heart Health Tests",
        "Heart Diseases"
    ],
    "What lifestyle changes can help prevent heart disease?": [
        "How to Prevent Heart Disease",
        "Heart Diseases"
    ],
    "How is COVID-19 diagnosed?": [
        "COVID-19 Testing",
        "COVID-19 (Coronavirus Disease 2019)"
    ],
}

updated = 0

for item in questions:
    additions = updates.get(item["question"])
    if additions:
        for title in additions:
            if title not in item["expected"]:
                item["expected"].append(title)
        updated += 1

if updated != 3:
    raise ValueError(f"Expected to update 3 questions, updated {updated}")

target.write_text(
    json.dumps(questions, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print(f"Created {target}")
print(f"Total questions: {len(questions)}")
print(f"Questions updated: {updated}")

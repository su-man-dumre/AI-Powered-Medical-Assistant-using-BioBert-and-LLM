import json
from pathlib import Path

base = Path("medical_knowledge")

questions = json.loads(
    (base / "eval_questions_v3.json").read_text(encoding="utf-8")
)

judgments = {
    "What symptoms may indicate that someone has diabetes?": {
        "Diabetes": 2,
        "Diabetes Type 1": 2,
    },
    "Why does diabetes develop?": {
        "Diabetes": 2,
        "Diabetes Complications": 1,
    },
    "What are the common signs and symptoms of high blood pressure?": {
        "High Blood Pressure": 2,
        "High Blood Pressure in Pregnancy": 1,
    },
    "How do healthcare professionals check for high blood pressure?": {
        "High Blood Pressure": 2,
        "High Blood Pressure in Pregnancy": 2,
    },
    "What symptoms are associated with asthma?": {
        "Asthma": 2,
        "Asthma in Children": 2,
    },
    "What causes asthma, and what can trigger an asthma attack?": {
        "Asthma": 2,
        "Asthma in Children": 2,
    },
    "How is asthma diagnosed?": {
        "Asthma": 2,
        "Asthma in Children": 2,
    },
    "What treatments help people control asthma?": {
        "Asthma": 2,
        "Asthma in Children": 2,
    },
    "What are the warning signs of tuberculosis?": {
        "Tuberculosis": 2,
        "Mycobacterial Infections": 2,
    },
}

updated = 0

for item in questions:
    scores = judgments.get(item["question"])

    if scores:
        item["relevance"] = scores
        updated += 1

if updated != len(judgments):
    raise ValueError(f"Expected {len(judgments)} updates, got {updated}")

output = base / "eval_questions_v4.json"

output.write_text(
    json.dumps(questions, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print(f"Created: {output}")
print(f"Total questions: {len(questions)}")
print(f"Graded questions: {updated}")

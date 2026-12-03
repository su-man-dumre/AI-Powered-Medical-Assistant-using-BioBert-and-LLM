
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FILE = (
    ROOT
    / "evaluation_results"
    / "near_duplicate_audit"
    / "full_cross_label_near_duplicates_v3.csv"
)

df = pd.read_csv(FILE)

THRESHOLD = 0.99

subset = df[
    df["similarity"] >= THRESHOLD
].copy()

# Create one record entry for each side of every pair
left = subset[[
    "record_id_1",
    "disease_1",
    "symptom_1",
    "disease_2",
    "similarity"
]].rename(columns={
    "record_id_1": "record_id",
    "disease_1": "disease",
    "symptom_1": "symptoms",
    "disease_2": "other_disease"
})

right = subset[[
    "record_id_2",
    "disease_2",
    "symptom_2",
    "disease_1",
    "similarity"
]].rename(columns={
    "record_id_2": "record_id",
    "disease_2": "disease",
    "symptom_2": "symptoms",
    "disease_1": "other_disease"
})

records = pd.concat(
    [left, right],
    ignore_index=True
)

# Aggregate information per record
summary = (
    records.groupby(
        ["record_id", "disease", "symptoms"],
        as_index=False
    )
    .agg(
        candidate_pairs=("similarity", "size"),
        max_similarity=("similarity", "max"),
        other_diseases=(
            "other_disease",
            lambda x: " | ".join(sorted(set(x)))
        )
    )
    .sort_values(
        ["candidate_pairs", "max_similarity"],
        ascending=False
    )
)

print("=" * 90)
print("HIGH-SIMILARITY RECORD REVIEW")
print("=" * 90)

print("Threshold:", THRESHOLD)
print("Candidate pairs:", len(subset))
print("Unique records:", len(summary))

print("\nTOP 30 RECORDS")
print("=" * 90)

print(summary.head(30).to_string(index=False))

# Save separate review report
output_file = (
    ROOT
    / "evaluation_results"
    / "near_duplicate_audit"
    / "high_similarity_record_review.csv"
)

summary.to_csv(output_file, index=False)

print("\nSaved:", output_file)

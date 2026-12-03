
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FILE = (
    ROOT
    / "evaluation_results"
    / "near_duplicate_audit"
    / "full_cross_label_near_duplicates_v2.csv"
)

df = pd.read_csv(FILE)

df["similarity"] = pd.to_numeric(
    df["similarity"],
    errors="coerce"
)

# Each record can appear on either side of a pair.
records = pd.concat([
    pd.DataFrame({
        "record_id": df["index_1"],
        "disease": df["disease_1"],
        "similarity": df["similarity"]
    }),
    pd.DataFrame({
        "record_id": df["index_2"],
        "disease": df["disease_2"],
        "similarity": df["similarity"]
    })
], ignore_index=True)

print("=" * 90)
print("RECORD-LEVEL CROSS-LABEL OVERLAP AUDIT")
print("=" * 90)

print("Total candidate pairs:", len(df))

for threshold in [0.95, 0.98, 0.99]:

    subset = df[df["similarity"] >= threshold]

    unique_records = pd.concat([
        subset["index_1"],
        subset["index_2"]
    ]).nunique()

    print(
        f"\nThreshold >= {threshold}:"
        f"\nCandidate pairs: {len(subset)}"
        f"\nUnique participating records: {unique_records}"
    )

# Count how many candidate pairs each record participates in.
record_counts = (
    records.groupby(["record_id", "disease"])
    .agg(
        candidate_pairs=("similarity", "size"),
        max_similarity=("similarity", "max")
    )
    .sort_values(
        ["candidate_pairs", "max_similarity"],
        ascending=False
    )
)

print("\nTOP 30 MOST FREQUENTLY INVOLVED RECORDS")
print("=" * 90)

print(record_counts.head(30).to_string())

print("\nUNIQUE RECORDS INVOLVED:", len(record_counts))

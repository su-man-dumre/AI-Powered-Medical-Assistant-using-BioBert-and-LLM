
import os
from itertools import combinations

import pandas as pd

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "dataset" / "final" / "final_dataset.csv"
OUTPUT_DIR = ROOT / "evaluation_results" / "dataset_audit"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET QUALITY AUDIT ==========")
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

required_columns = {"disease", "symptoms", "label"}

if not required_columns.issubset(df.columns):
    raise ValueError(f"Missing required columns: {required_columns - set(df.columns)}")

# --------------------------------------------------
# 2. Normalize symptom descriptions
# --------------------------------------------------

df["normalized_symptoms"] = (
    df["symptoms"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

empty_count = (df["normalized_symptoms"] == "").sum()

# --------------------------------------------------
# 3. Group identical symptom descriptions
# --------------------------------------------------

groups = (
    df[df["normalized_symptoms"] != ""]
    .groupby("normalized_symptoms")
    .agg(
        record_count=("label", "size"),
        label_count=("label", "nunique"),
        labels=("disease", lambda x: sorted(set(x.dropna().astype(str))))
    )
    .reset_index()
)

ambiguous = groups[groups["label_count"] > 1].copy()
unambiguous = groups[groups["label_count"] == 1].copy()

ambiguous_records = ambiguous["record_count"].sum()
unambiguous_records = unambiguous["record_count"].sum()

# --------------------------------------------------
# 4. Dataset-level statistics
# --------------------------------------------------

exact_duplicate_rows = df.duplicated(
    subset=["disease", "symptoms", "label"]
).sum()

print("\n========== OVERALL STATISTICS ==========")
print("Total records:", len(df))
print("Empty symptom descriptions:", empty_count)
print("Unique non-empty descriptions:", len(groups))
print("Unambiguous descriptions:", len(unambiguous))
print("Ambiguous descriptions:", len(ambiguous))
print("Records in unambiguous groups:", unambiguous_records)
print("Records in ambiguous groups:", ambiguous_records)
print("Exact duplicate rows:", exact_duplicate_rows)

if len(groups) > 0:
    print(
        "Ambiguous description percentage:",
        round(len(ambiguous) / len(groups) * 100, 2), "%"
    )

    print(
        "Records in ambiguous groups percentage:",
        round(ambiguous_records / len(df) * 100, 2), "%"
    )

# --------------------------------------------------
# 5. Disease-pair overlap
# --------------------------------------------------

pair_counts = {}

for labels in ambiguous["labels"]:
    for pair in combinations(labels, 2):
        pair_counts[pair] = pair_counts.get(pair, 0) + 1

pair_df = pd.DataFrame(
    [
        {
            "disease_1": pair[0],
            "disease_2": pair[1],
            "shared_descriptions": count
        }
        for pair, count in pair_counts.items()
    ]
)

if not pair_df.empty:
    pair_df = pair_df.sort_values(
        "shared_descriptions", ascending=False
    )

print("\n========== TOP 20 DISEASE PAIRS ==========")
print(pair_df.head(20).to_string(index=False))

# --------------------------------------------------
# 6. Per-disease ambiguity statistics
# --------------------------------------------------

df["is_ambiguous"] = df["normalized_symptoms"].isin(
    set(ambiguous["normalized_symptoms"])
)

class_summary = (
    df.groupby("disease")
    .agg(
        total_records=("symptoms", "size"),
        ambiguous_records=("is_ambiguous", "sum"),
        unique_descriptions=("normalized_symptoms", "nunique")
    )
    .reset_index()
)

class_summary["ambiguity_percentage"] = (
    class_summary["ambiguous_records"]
    / class_summary["total_records"] * 100
).round(2)

class_summary = class_summary.sort_values(
    "ambiguity_percentage", ascending=False
)

print("\n========== TOP 20 DISEASES BY AMBIGUITY ==========")
print(class_summary.head(20).to_string(index=False))

# --------------------------------------------------
# 7. Save reports
# --------------------------------------------------

ambiguous.to_csv(
    os.path.join(OUTPUT_DIR, "ambiguous_symptom_groups.csv"),
    index=False
)

pair_df.to_csv(
    os.path.join(OUTPUT_DIR, "disease_pair_overlap.csv"),
    index=False
)

class_summary.to_csv(
    os.path.join(OUTPUT_DIR, "class_ambiguity_summary.csv"),
    index=False
)

print("\n========== REPORTS SAVED ==========")
print("1. evaluation_results/ambiguous_symptom_groups.csv")
print("2. evaluation_results/disease_pair_overlap.csv")
print("3. evaluation_results/class_ambiguity_summary.csv")

print("\nDataset quality audit completed successfully!")

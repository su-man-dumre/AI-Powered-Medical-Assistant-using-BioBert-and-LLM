
import pandas as pd
from itertools import combinations

# Load complete dataset
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

df = pd.read_csv(ROOT / "dataset" / "final" / "final_dataset.csv")

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# Normalize symptom descriptions
df["normalized_symptoms"] = (
    df["symptoms"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Find identical symptom descriptions assigned to multiple labels
groups = (
    df.groupby("normalized_symptoms")
    .agg(
        label_count=("label", "nunique"),
        labels=("disease", lambda x: sorted(set(x)))
    )
    .reset_index()
)

cross_label = groups[
    (groups["label_count"] > 1)
    & (groups["normalized_symptoms"] != "")
].copy()

print("\n========== DATASET OVERVIEW ==========")
print("Total records:", len(df))
print("Unique symptom descriptions:",
      df["normalized_symptoms"].nunique())
print("Cross-label duplicate descriptions:", len(cross_label))

print("\n========== MOST AMBIGUOUS DESCRIPTIONS ==========")

print(
    cross_label.sort_values(
        "label_count", ascending=False
    ).head(15).to_string(index=False)
)

# Save results without modifying original dataset
cross_label.to_csv(
    ROOT / "evaluation_results" / "dataset_audit" / "ambiguity" / "cross_label_duplicate_symptoms.csv",
    index=False
)

# Check important disease pairs
pairs = [
    (233, 231),
    (233, 232),
    (233, 224),
    (224, 232),
    (219, 210),
    (70, 170),
]

print("\n========== DISEASE PAIR OVERLAP ==========")

for label_a, label_b in pairs:

    symptoms_a = set(
        df.loc[df["label"] == label_a, "normalized_symptoms"]
    )

    symptoms_b = set(
        df.loc[df["label"] == label_b, "normalized_symptoms"]
    )

    shared = symptoms_a.intersection(symptoms_b)
    shared.discard("")

    print(
        f"\nClass {label_a} vs Class {label_b}: "
        f"{len(shared)} identical descriptions"
    )

    for symptom in list(shared)[:3]:
        print("-", symptom)

print("\nAnalysis saved successfully.")

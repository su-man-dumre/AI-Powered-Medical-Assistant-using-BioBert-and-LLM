
import os
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "dataset" / "final" / "final_dataset.csv"
OUTPUT_DIR = ROOT / "evaluation_results" / "dataset_audit" / "ambiguity"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

# Normalize symptom descriptions
df["normalized_symptoms"] = (
    df["symptoms"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Find descriptions assigned to multiple labels
label_counts = (
    df.groupby("normalized_symptoms")["label"]
    .nunique()
)

ambiguous_descriptions = set(
    label_counts[label_counts > 1].index
)

# Create candidate clean dataset (in memory only)
clean_df = df[
    ~df["normalized_symptoms"].isin(ambiguous_descriptions)
].copy()

print("\n========== CLEAN DATASET CANDIDATE ==========")
print("Original records:", len(df))
print("Candidate records:", len(clean_df))
print("Removed ambiguous records:", len(df) - len(clean_df))
print(
    "Records retained:",
    round(len(clean_df) / len(df) * 100, 2), "%"
)

# Per-class statistics
original_stats = (
    df.groupby(["label", "disease"])
    .size()
    .reset_index(name="original_records")
)

clean_stats = (
    clean_df.groupby(["label", "disease"])
    .size()
    .reset_index(name="clean_records")
)

summary = original_stats.merge(
    clean_stats,
    on=["label", "disease"],
    how="left"
)

summary["clean_records"] = (
    summary["clean_records"].fillna(0).astype(int)
)

summary["removed_records"] = (
    summary["original_records"] - summary["clean_records"]
)

summary["retained_percentage"] = (
    summary["clean_records"] / summary["original_records"] * 100
).round(2)

# Unique symptom descriptions remaining per class
unique_stats = (
    clean_df.groupby(["label", "disease"])["normalized_symptoms"]
    .nunique()
    .reset_index(name="unique_clean_descriptions")
)

summary = summary.merge(
    unique_stats,
    on=["label", "disease"],
    how="left"
)

summary["unique_clean_descriptions"] = (
    summary["unique_clean_descriptions"].fillna(0).astype(int)
)

# Identify classes with insufficient or zero examples
summary = summary.sort_values("clean_records")

print("\n========== CLASS COVERAGE ==========")
print("Total disease classes:", len(summary))
print("Classes with zero records:", (summary["clean_records"] == 0).sum())
print("Classes with fewer than 50 records:", (summary["clean_records"] < 50).sum())
print("Classes with fewer than 100 records:", (summary["clean_records"] < 100).sum())

print("\n========== 30 CLASSES WITH FEWEST CLEAN RECORDS ==========")
print(
    summary[
        [
            "label",
            "disease",
            "original_records",
            "clean_records",
            "removed_records",
            "unique_clean_descriptions",
            "retained_percentage"
        ]
    ].head(30).to_string(index=False)
)

# Save audit report, not the dataset
summary.to_csv(
    os.path.join(OUTPUT_DIR, "clean_dataset_class_coverage.csv"),
    index=False
)

print("\nReport saved:")
print(OUTPUT_DIR / "clean_dataset_class_coverage.csv")

print("\nClean dataset candidate audit completed.")

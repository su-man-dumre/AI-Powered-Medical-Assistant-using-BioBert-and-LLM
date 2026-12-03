
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SPLITS = {
    "train": ROOT / "dataset" / "splits" / "train.csv",
    "validation": ROOT / "dataset" / "splits" / "validation.csv",
    "test": ROOT / "dataset" / "splits" / "test.csv"
}

OUTPUT_DIR = (
    ROOT / "evaluation_results" / "dataset_audit" / "split_leakage"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_split(path):
    df = pd.read_csv(path)

    df["normalized_symptoms"] = (
        df["symptoms"]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    return df


data = {
    name: load_split(path)
    for name, path in SPLITS.items()
}

train = data["train"]
validation = data["validation"]
test = data["test"]

# Map each training description to its known labels
train_mapping = (
    train.groupby("normalized_symptoms")["label"]
    .agg(lambda x: set(x))
    .to_dict()
)

print("\n========== SPLIT OVERLAP ANALYSIS ==========")

overlap_summary = []
conflict_reports = []

for name, df in [
    ("VALIDATION", validation),
    ("TEST", test)
]:
    existing = df["normalized_symptoms"].isin(train_mapping)

    overlap_count = int(existing.sum())
    overlap_percentage = round(existing.mean() * 100, 2)

    print(f"\n{name}")
    print("Total rows:", len(df))
    print("Rows whose symptoms occur in training:", overlap_count)
    print("Percentage:", overlap_percentage, "%")

    # Check whether the same symptom description has
    # a different label in training
    conflicts = df[
        df.apply(
            lambda row: (
                row["normalized_symptoms"] in train_mapping
                and row["label"] not in
                train_mapping[row["normalized_symptoms"]]
            ),
            axis=1
        )
    ].copy()

    print("Rows with conflicting training labels:", len(conflicts))

    overlap_summary.append({
        "split": name.lower(),
        "total_rows": len(df),
        "overlapping_rows": overlap_count,
        "overlap_percentage": overlap_percentage,
        "conflicting_label_rows": len(conflicts)
    })

    if not conflicts.empty:
        conflicts["split"] = name.lower()
        conflict_reports.append(conflicts)

        print("\nExamples:")
        print(
            conflicts[
                ["disease", "symptoms", "label"]
            ].head(5).to_string(index=False)
        )

# Check validation-test overlap as well
train_unique = set(train["normalized_symptoms"])
validation_unique = set(validation["normalized_symptoms"])
test_unique = set(test["normalized_symptoms"])

print("\n========== UNIQUE DESCRIPTION OVERLAP ==========")

train_validation_overlap = len(train_unique & validation_unique)
train_test_overlap = len(train_unique & test_unique)
validation_test_overlap = len(validation_unique & test_unique)

print("Train ∩ Validation:", train_validation_overlap)
print("Train ∩ Test:", train_test_overlap)
print("Validation ∩ Test:", validation_test_overlap)

# Save overlap summary
summary_df = pd.DataFrame(overlap_summary)
summary_df.to_csv(
    OUTPUT_DIR / "split_overlap_summary.csv",
    index=False
)

# Save conflicting label examples
if conflict_reports:
    conflicts_df = pd.concat(conflict_reports, ignore_index=True)
else:
    conflicts_df = pd.DataFrame(
        columns=[
            "disease",
            "symptoms",
            "label",
            "normalized_symptoms",
            "split"
        ]
    )

conflicts_df.to_csv(
    OUTPUT_DIR / "split_conflicting_labels.csv",
    index=False
)

# Save unique description overlap counts
unique_overlap_df = pd.DataFrame([
    {
        "split_pair": "train_validation",
        "overlapping_unique_descriptions": train_validation_overlap
    },
    {
        "split_pair": "train_test",
        "overlapping_unique_descriptions": train_test_overlap
    },
    {
        "split_pair": "validation_test",
        "overlapping_unique_descriptions": validation_test_overlap
    }
])

unique_overlap_df.to_csv(
    OUTPUT_DIR / "unique_description_overlap.csv",
    index=False
)

print("\nReports saved to:", OUTPUT_DIR)
print("\nAnalysis completed.")

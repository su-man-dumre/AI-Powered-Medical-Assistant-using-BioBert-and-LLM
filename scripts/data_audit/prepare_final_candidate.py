
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FINAL_PATH = ROOT / "dataset/cleaned/final_symptoms_clean.csv"
S2D_PATH = ROOT / "dataset/cleaned/symptom2disease_clean.csv"

OUTPUT_DIR = ROOT / "dataset/candidate"
OUTPUT_PATH = OUTPUT_DIR / "final_candidate_dataset.csv"

print("=" * 75)
print("FINAL CANDIDATE DATASET PREPARATION")
print("=" * 75)

# 1. Load cleaned sources
final_df = pd.read_csv(FINAL_PATH)
s2d_df = pd.read_csv(S2D_PATH)

print("\nOriginal source records:")
print("Final Symptoms:", len(final_df))
print("Symptom2Disease:", len(s2d_df))

# 2. Identify ambiguous exact symptom descriptions
disease_counts = (
    final_df.groupby("symptoms")["disease"]
    .nunique()
)

ambiguous_symptoms = disease_counts[disease_counts > 1].index

print("\nAmbiguity audit:")
print("Ambiguous symptom descriptions:", len(ambiguous_symptoms))

# 3. Retain only unambiguous Final Symptoms records
final_clean = final_df[
    ~final_df["symptoms"].isin(ambiguous_symptoms)
].copy()

print("Final Symptoms records retained:", len(final_clean))
print("Final Symptoms records excluded:",
      len(final_df) - len(final_clean))

# 4. Retain all Symptom2Disease records
s2d_clean = s2d_df.copy()

# 5. Combine both sources
candidate_df = pd.concat(
    [final_clean, s2d_clean],
    ignore_index=True
)

# 6. Remove exact duplicate disease-symptom rows
before_deduplication = len(candidate_df)

candidate_df = candidate_df.drop_duplicates(
    subset=["disease", "symptoms"]
).reset_index(drop=True)

print("\nDuplicate removal:")
print("Before:", before_deduplication)
print("After:", len(candidate_df))
print("Removed:", before_deduplication - len(candidate_df))

# 7. Validate required columns and missing values
assert candidate_df[["disease", "symptoms"]].notna().all().all()
assert candidate_df["disease"].str.strip().ne("").all()
assert candidate_df["symptoms"].str.strip().ne("").all()

# 8. Check exact symptom conflicts across the combined dataset
final_conflicts = (
    candidate_df.groupby("symptoms")["disease"]
    .nunique()
)

conflicting_groups = final_conflicts[final_conflicts > 1]

print("\nFinal exact-conflict audit:")
print("Conflicting symptom descriptions:", len(conflicting_groups))

if len(conflicting_groups) > 0:
    print("\nExamples:")
    print(
        candidate_df[
            candidate_df["symptoms"].isin(conflicting_groups.index)
        ].head(10).to_string(index=False)
    )
    raise ValueError(
        "Exact symptom conflicts remain. Candidate was not saved."
    )

# 9. Class distribution
distribution = (
    candidate_df["disease"]
    .value_counts()
    .sort_values()
)

print("\nDataset summary:")
print("Total records:", len(candidate_df))
print("Unique diseases:", candidate_df["disease"].nunique())
print("Unique symptoms:", candidate_df["symptoms"].nunique())
print("Minimum class count:", distribution.min())
print("Maximum class count:", distribution.max())
print("Classes below 50:", (distribution < 50).sum())
print("Classes below 100:", (distribution < 100).sum())

# 10. Save separately
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

candidate_df.to_csv(OUTPUT_PATH, index=False)

distribution.rename_axis("disease").reset_index(
    name="record_count"
).to_csv(
    OUTPUT_DIR / "candidate_disease_distribution.csv",
    index=False
)

print("\n" + "=" * 75)
print("CANDIDATE DATASET SAVED SUCCESSFULLY")
print("=" * 75)
print("Dataset:", OUTPUT_PATH)
print("Distribution:", OUTPUT_DIR / "candidate_disease_distribution.csv")

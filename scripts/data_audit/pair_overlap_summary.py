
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

# Normalize disease-pair ordering
df["pair"] = df.apply(
    lambda r: " <--> ".join(
        sorted([r["disease_1"], r["disease_2"]])
    ),
    axis=1
)

summary = (
    df.groupby("pair")
    .agg(
        candidate_pairs=("similarity", "size"),
        max_similarity=("similarity", "max"),
        mean_similarity=("similarity", "mean"),
        min_similarity=("similarity", "min")
    )
    .sort_values(
        ["candidate_pairs", "max_similarity"],
        ascending=False
    )
)

print("\nTOP 30 CROSS-LABEL DISEASE PAIRS")
print("=" * 100)

print(summary.head(30).to_string())

print("\nOVERALL SUMMARY")
print("=" * 100)

print("Total candidate pairs:", len(df))
print("Unique disease pairs:", df["pair"].nunique())
print("Mean similarity:", round(df["similarity"].mean(), 6))
print("Pairs >= 0.98:", (df["similarity"] >= 0.98).sum())
print("Pairs >= 0.99:", (df["similarity"] >= 0.99).sum())

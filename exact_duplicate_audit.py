
import pandas as pd
import re

PATH = r"D:\majorproject\dataset\final_v2\upgraded_dataset_clean.csv"

print("Loading dataset...", flush=True)

df = pd.read_csv(PATH)

# Normalize descriptions for exact comparison.
def normalize(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

print("Normalizing symptom descriptions...", flush=True)

df["normalized_symptoms"] = df["symptoms"].fillna("").apply(normalize)

# Ignore empty descriptions.
df = df[df["normalized_symptoms"] != ""].copy()

print("Grouping duplicate descriptions...", flush=True)

grouped = df.groupby("normalized_symptoms").agg(
    total_rows=("disease", "size"),
    disease_count=("disease", "nunique"),
    split_count=("split", "nunique"),
    diseases=("disease", lambda x: " | ".join(sorted(set(x)))),
    splits=("split", lambda x: " | ".join(sorted(set(x))))
).reset_index()

# Exact descriptions appearing in multiple splits.
cross_split = grouped[grouped["split_count"] > 1].copy()

# Exact descriptions assigned to multiple diseases.
conflicts = grouped[grouped["disease_count"] > 1].copy()

print("\n========== EXACT DUPLICATE AUDIT ==========")

print("Total dataset rows:", len(df))
print("Unique normalized descriptions:", len(grouped))

print("\nDescriptions appearing in multiple splits:")
print(len(cross_split))

print("\nDescriptions assigned to multiple diseases:")
print(len(conflicts))

print("\nDescriptions with both cross-split and label conflicts:")
print(
    len(
        cross_split[cross_split["disease_count"] > 1]
    )
)

print("\n========== TOP CROSS-SPLIT DUPLICATES ==========")

if not cross_split.empty:
    print(
        cross_split.sort_values(
            "total_rows",
            ascending=False
        ).head(30).to_string(index=False)
    )
else:
    print("No exact cross-split duplicates found.")

print("\n========== DIFFERENT-LABEL CONFLICTS ==========")

if not conflicts.empty:
    print(
        conflicts.sort_values(
            "total_rows",
            ascending=False
        ).head(30).to_string(index=False)
    )
else:
    print("No exact different-label conflicts found.")

print("\nAudit completed!")

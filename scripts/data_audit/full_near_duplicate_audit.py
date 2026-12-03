
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]

# Load cleaned source datasets
final = pd.read_csv(
    ROOT / "dataset" / "cleaned" / "final_symptoms_clean.csv"
)

s2d = pd.read_csv(
    ROOT / "dataset" / "cleaned" / "symptom2disease_clean.csv"
)

# Remove exact conflicting symptom descriptions from Final Symptoms
ambiguous = final.groupby("symptoms")["disease"].nunique()
bad = set(ambiguous[ambiguous > 1].index)

final = final[~final["symptoms"].isin(bad)]

# Build the same candidate dataset used in previous audits
df = pd.concat([final, s2d], ignore_index=True)
df = df.drop_duplicates().reset_index(drop=True)

print("Records loaded:", len(df))

# TF-IDF vectorization
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2,
    max_features=100000,
    sublinear_tf=True
)

X = vectorizer.fit_transform(df["symptoms"].fillna(""))

print("TF-IDF matrix:", X.shape)
print("TF-IDF matrix memory:",
      round((X.data.nbytes + X.indices.nbytes + X.indptr.nbytes)
            / (1024 ** 2), 2), "MB")

# Fit nearest-neighbor index
model = NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_jobs=1
)

model.fit(X)

# Audit in manageable chunks
CHUNK_SIZE = 500
THRESHOLD = 0.95

results = []

for start in range(0, len(df), CHUNK_SIZE):
    end = min(start + CHUNK_SIZE, len(df))

    distances, indices = model.kneighbors(
        X[start:end],
        n_neighbors=6
    )

    for local_i in range(end - start):
        i = start + local_i

        for k in range(1, indices.shape[1]):
            j = indices[local_i, k]
            similarity = 1.0 - distances[local_i, k]

            if similarity < THRESHOLD:
                continue

            if i >= j:
                continue

            a = df.iloc[i]
            b = df.iloc[j]

            if a["disease"] == b["disease"]:
                continue

            results.append({
                "similarity": float(similarity),
                "disease_1": a["disease"],
                "disease_2": b["disease"],
                "symptom_1": a["symptoms"],
                "symptom_2": b["symptoms"],
                "exact_text_match": (
                    a["symptoms"] == b["symptoms"]
                )
            })

    if start % 5000 == 0:
        print(f"Processed {end}/{len(df)} records")

# Save audit results
output_dir = ROOT / "evaluation_results" / "near_duplicate_audit"
output_dir.mkdir(parents=True, exist_ok=True)

results_df = pd.DataFrame(results)

if not results_df.empty:
    results_df = results_df.drop_duplicates(
        subset=["disease_1", "disease_2", "symptom_1", "symptom_2"]
    )

    results_df = results_df.sort_values(
        "similarity",
        ascending=False
    )

results_df.to_csv(
    output_dir / "full_cross_label_near_duplicates.csv",
    index=False
)

print("\nFULL NEAR-DUPLICATE AUDIT")
print("=" * 55)
print("Total records:", len(df))
print("Threshold:", THRESHOLD)
print("Different-label pairs:", len(results_df))

if not results_df.empty:
    print(
        "Exact text matches:",
        results_df["exact_text_match"].sum()
    )

    print("\nTop 30 pairs:")
    print(results_df.head(30).to_string(index=False))

print("\nSaved:", output_dir)

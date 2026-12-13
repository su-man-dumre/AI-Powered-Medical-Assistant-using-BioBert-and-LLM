
import pandas as pd
import numpy as np
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

PATH = r"D:\majorproject\dataset\final_v2\upgraded_dataset_clean.csv"
OUTPUT = r"D:\majorproject\dataset\audit"

THRESHOLD = 0.95
BATCH_SIZE = 2000
N_NEIGHBORS = 6

os.makedirs(OUTPUT, exist_ok=True)

print("Loading dataset...", flush=True)

df = pd.read_csv(PATH).reset_index(drop=True)
df["symptoms"] = df["symptoms"].fillna("").astype(str)

print("Total rows:", len(df), flush=True)

print("\nBuilding TF-IDF...", flush=True)

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    dtype=np.float32
)

X = vectorizer.fit_transform(df["symptoms"])

print("TF-IDF shape:", X.shape, flush=True)

print("\nBuilding nearest-neighbor index...", flush=True)

nn = NearestNeighbors(
    n_neighbors=N_NEIGHBORS,
    metric="cosine",
    algorithm="brute",
    n_jobs=2
)

nn.fit(X)

pairs = {}

print("\nAnalyzing cross-split similarities...", flush=True)

for start in range(0, len(df), BATCH_SIZE):

    end = min(start + BATCH_SIZE, len(df))

    distances, indices = nn.kneighbors(X[start:end])

    for local_i, (row_distances, row_indices) in enumerate(
        zip(distances, indices)
    ):

        i = start + local_i

        for distance, j in zip(row_distances, row_indices):

            if i == j:
                continue

            similarity = 1.0 - float(distance)

            if similarity < THRESHOLD:
                continue

            if df.iloc[i]["split"] == df.iloc[j]["split"]:
                continue

            key = tuple(sorted((i, int(j))))

            if key not in pairs or similarity > pairs[key]:
                pairs[key] = similarity

    print(
        f"Processed {end}/{len(df)} | "
        f"Pairs: {len(pairs)}",
        flush=True
    )

print("\nPreparing detailed report...", flush=True)

results = []

for (i, j), similarity in pairs.items():

    a = df.iloc[i]
    b = df.iloc[j]

    results.append({
        "row_1": i,
        "row_2": j,
        "similarity": round(similarity, 4),
        "disease_1": a["disease"],
        "disease_2": b["disease"],
        "split_1": a["split"],
        "split_2": b["split"],
        "same_disease": a["disease"] == b["disease"],
        "symptoms_1": a["symptoms"],
        "symptoms_2": b["symptoms"]
    })

result_df = pd.DataFrame(results)

if result_df.empty:
    print("No cross-split candidate pairs found.")
else:

    # Count unique records involved in candidate pairs.
    affected_ids = set(result_df["row_1"]) | set(result_df["row_2"])

    print("\n========== AUDIT SUMMARY ==========")

    print("Candidate pairs:", len(result_df))
    print("Unique affected records:", len(affected_ids))
    print("Same-disease pairs:",
          int(result_df["same_disease"].sum()))
    print("Different-disease pairs:",
          int((~result_df["same_disease"]).sum()))

    print("\nAffected records by split:")

    affected_rows = df.loc[sorted(affected_ids)]

    print(affected_rows["split"].value_counts().to_string())

    print("\nAffected records by disease:")
    print(
        affected_rows["disease"]
        .value_counts()
        .head(20)
        .to_string()
    )

    # Save detailed pair report.
    pair_path = os.path.join(
        OUTPUT,
        "cross_split_similarity_pairs.csv"
    )

    result_df.sort_values(
        "similarity",
        ascending=False
    ).to_csv(pair_path, index=False)

    # Save unique affected records.
    affected_path = os.path.join(
        OUTPUT,
        "cross_split_affected_records.csv"
    )

    affected_rows.to_csv(affected_path, index=False)

    print("\nReports saved:")
    print(pair_path)
    print(affected_path)

print("\nAudit completed!")


import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]

# --------------------------------------------------
# 1. LOAD CLEANED DATASETS
# --------------------------------------------------

final = pd.read_csv(
    ROOT / "dataset/cleaned/final_symptoms_clean.csv"
)

s2d = pd.read_csv(
    ROOT / "dataset/cleaned/symptom2disease_clean.csv"
)

# Remove exact conflicting symptom groups from Final Symptoms
ambiguous = final.groupby("symptoms")["disease"].nunique()

bad = set(ambiguous[ambiguous > 1].index)

final = final[~final["symptoms"].isin(bad)].copy()

# Reconstruct candidate dataset
df = pd.concat([final, s2d], ignore_index=True)

df = df.drop_duplicates().reset_index(drop=True)

print("Records:", len(df))


# --------------------------------------------------
# 2. TF-IDF VECTORIZATION
# --------------------------------------------------

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    min_df=1,
    max_features=100000,
    sublinear_tf=True
)

X = vectorizer.fit_transform(
    df["symptoms"].fillna("")
)

print("TF-IDF matrix:", X.shape)

print(
    "Sparse matrix memory:",
    round(
        (
            X.data.nbytes
            + X.indices.nbytes
            + X.indptr.nbytes
        ) / (1024 ** 2),
        2
    ),
    "MB"
)


# --------------------------------------------------
# 3. NEAREST NEIGHBOR MODEL
# --------------------------------------------------

model = NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_jobs=1
)

model.fit(X)

CHUNK_SIZE = 500
N_NEIGHBORS = 6
THRESHOLD = 0.95

# Store canonical record-index pairs
candidate_pairs = set()


# --------------------------------------------------
# 4. FIND HIGH-SIMILARITY CANDIDATES
# --------------------------------------------------

for start in range(0, len(df), CHUNK_SIZE):

    end = min(start + CHUNK_SIZE, len(df))

    distances, indices = model.kneighbors(
        X[start:end],
        n_neighbors=N_NEIGHBORS
    )

    for local_i in range(end - start):

        i = start + local_i

        for k in range(indices.shape[1]):

            j = int(indices[local_i, k])

            if i == j:
                continue

            similarity = 1.0 - distances[local_i, k]

            if similarity < THRESHOLD:
                continue

            if df.iloc[i]["disease"] == df.iloc[j]["disease"]:
                continue

            candidate_pairs.add(
                (min(i, j), max(i, j))
            )

    if end % 5000 < CHUNK_SIZE:
        print(f"Processed {end}/{len(df)}")


# --------------------------------------------------
# 5. BUILD REPORT
# --------------------------------------------------

results = []

for i, j in candidate_pairs:

    a = df.iloc[i]
    b = df.iloc[j]

    # TF-IDF vectors are L2-normalized.
    # Their dot product is cosine similarity.
    similarity = float(
        X[i].multiply(X[j]).sum()
    )

    results.append({
        "similarity": similarity,
        "disease_1": a["disease"],
        "disease_2": b["disease"],
        "symptom_1": a["symptoms"],
        "symptom_2": b["symptoms"],
        "exact_text_match": (
            a["symptoms"] == b["symptoms"]
        )
    })


results_df = pd.DataFrame(results)


# --------------------------------------------------
# 6. VALIDATE AND SORT RESULTS
# --------------------------------------------------

if not results_df.empty:

    # Keep only pairs meeting the threshold
    results_df = results_df[
        results_df["similarity"] >= THRESHOLD
    ].copy()

    results_df = results_df.sort_values(
        "similarity",
        ascending=False
    ).reset_index(drop=True)


# --------------------------------------------------
# 7. SAVE AUDIT REPORT
# --------------------------------------------------

output_dir = (
    ROOT
    / "evaluation_results"
    / "near_duplicate_audit"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

output_file = (
    output_dir
    / "full_cross_label_near_duplicates_v2.csv"
)

results_df.to_csv(
    output_file,
    index=False
)


# --------------------------------------------------
# 8. DISPLAY SUMMARY
# --------------------------------------------------

print("\nV2 NEAR-DUPLICATE AUDIT")
print("=" * 55)

print("Records:", len(df))
print("Threshold:", THRESHOLD)

print(
    "Different-label candidate pairs:",
    len(results_df)
)

if not results_df.empty:

    print(
        "Exact text matches:",
        results_df["exact_text_match"].sum()
    )

    print(
        "Minimum similarity:",
        results_df["similarity"].min()
    )

    print(
        "Maximum similarity:",
        results_df["similarity"].max()
    )

    print("\nTop 30 pairs:")

    print(
        results_df.head(30).to_string(index=False)
    )

else:
    print("No candidate pairs found.")

print("\nSaved:", output_file)

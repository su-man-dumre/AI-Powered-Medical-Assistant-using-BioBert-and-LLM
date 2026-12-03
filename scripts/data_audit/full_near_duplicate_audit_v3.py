
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]

# --------------------------------------------------
# 1. LOAD AND RECONSTRUCT CANDIDATE DATASET
# --------------------------------------------------

final = pd.read_csv(
    ROOT / "dataset/cleaned/final_symptoms_clean.csv"
)

s2d = pd.read_csv(
    ROOT / "dataset/cleaned/symptom2disease_clean.csv"
)

# Remove exact conflicting symptom groups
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

candidate_pairs = set()


# --------------------------------------------------
# 4. FIND CANDIDATE PAIRS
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
# 5. BUILD REPORT WITH RECORD INDICES
# --------------------------------------------------

results = []

for i, j in candidate_pairs:

    a = df.iloc[i]
    b = df.iloc[j]

    similarity = float(
        X[i].multiply(X[j]).sum()
    )

    results.append({
        "record_id_1": i,
        "record_id_2": j,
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
# 6. FILTER AND SORT
# --------------------------------------------------

if not results_df.empty:

    results_df = results_df[
        results_df["similarity"] >= THRESHOLD
    ].copy()

    results_df = results_df.sort_values(
        "similarity",
        ascending=False
    ).reset_index(drop=True)


# --------------------------------------------------
# 7. SAVE V3 REPORT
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
    / "full_cross_label_near_duplicates_v3.csv"
)

results_df.to_csv(
    output_file,
    index=False
)


# --------------------------------------------------
# 8. VERIFY V2 AND V3 PAIR COUNTS
# --------------------------------------------------

v2_file = (
    output_dir
    / "full_cross_label_near_duplicates_v2.csv"
)

if v2_file.exists():

    v2 = pd.read_csv(v2_file)

    print("\nV2 vs V3 COMPARISON")
    print("=" * 55)

    print("V2 pairs:", len(v2))
    print("V3 pairs:", len(results_df))

    print(
        "Pair counts match:",
        len(v2) == len(results_df)
    )


# --------------------------------------------------
# 9. RECORD-LEVEL AUDIT
# --------------------------------------------------

print("\nRECORD-LEVEL OVERLAP AUDIT")
print("=" * 55)

for threshold in [0.95, 0.98, 0.99]:

    subset = results_df[
        results_df["similarity"] >= threshold
    ]

    unique_records = pd.concat([
        subset["record_id_1"],
        subset["record_id_2"]
    ]).nunique()

    print(f"\nThreshold >= {threshold}")

    print("Candidate pairs:", len(subset))

    print(
        "Unique participating records:",
        unique_records
    )


# --------------------------------------------------
# 10. MOST FREQUENTLY INVOLVED RECORDS
# --------------------------------------------------

records = pd.concat([
    results_df[[
        "record_id_1",
        "disease_1",
        "similarity"
    ]].rename(columns={
        "record_id_1": "record_id",
        "disease_1": "disease"
    }),

    results_df[[
        "record_id_2",
        "disease_2",
        "similarity"
    ]].rename(columns={
        "record_id_2": "record_id",
        "disease_2": "disease"
    })
], ignore_index=True)

record_counts = (
    records.groupby(["record_id", "disease"])
    .agg(
        candidate_pairs=("similarity", "size"),
        max_similarity=("similarity", "max")
    )
    .sort_values(
        ["candidate_pairs", "max_similarity"],
        ascending=False
    )
)

print("\nTOP 30 MOST FREQUENTLY INVOLVED RECORDS")
print("=" * 80)

print(record_counts.head(30).to_string())

print(
    "\nTotal unique participating records:",
    len(record_counts)
)

print("\nSaved:", output_file)

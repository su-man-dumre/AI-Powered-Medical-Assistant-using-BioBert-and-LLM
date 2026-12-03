
# ============================================================
# Phase 6 V2: Leakage-Aware Data Preparation for BioBERT
# ============================================================

import pandas as pd
import numpy as np

from pathlib import Path
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import StratifiedGroupKFold


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    BASE_DIR
    / "dataset"
    / "candidate"
    / "final_candidate_dataset.csv"
)

FINAL_DIR = BASE_DIR / "dataset" / "final_v2"
SPLIT_DIR = BASE_DIR / "dataset" / "splits_v2"

RANDOM_STATE = 42

# Practical near-duplicate screening settings
SIMILARITY_THRESHOLD = 0.95
N_NEIGHBORS = 6
CHUNK_SIZE = 500

# 10-fold grouping-aware split:
# 3 folds (~30%) become temporary data.
# Remaining 7 folds (~70%) become training data.
OUTER_FOLDS = 10
TEMP_FOLDS = 3

print("=" * 75)
print("PHASE 6 V2: LEAKAGE-AWARE DATA PREPARATION")
print("=" * 75)


# ============================================================
# 2. CHECK INPUT AND OUTPUT PATHS
# ============================================================

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Candidate dataset not found: {INPUT_PATH}"
    )

# Never overwrite existing output files.
expected_outputs = [
    FINAL_DIR / "final_dataset.csv",
    FINAL_DIR / "label_mapping.csv",
    FINAL_DIR / "disease_distribution.csv",
    SPLIT_DIR / "train.csv",
    SPLIT_DIR / "validation.csv",
    SPLIT_DIR / "test.csv",
    SPLIT_DIR / "split_report.txt",
]

existing_outputs = [
    path for path in expected_outputs if path.exists()
]

if existing_outputs:
    print("\nExisting output files detected:")
    for path in existing_outputs:
        print(path)

    raise FileExistsError(
        "Output files already exist. Preserve them and choose "
        "new output directories before running again."
    )


# ============================================================
# 3. LOAD AND VALIDATE CANDIDATE DATASET
# ============================================================

df = pd.read_csv(INPUT_PATH)

required_columns = {"disease", "symptoms"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Required columns missing: {required_columns}"
    )

df = df[["disease", "symptoms"]].copy()

df["disease"] = df["disease"].astype("string").str.strip()
df["symptoms"] = df["symptoms"].astype("string").str.strip()

if df.isnull().any().any():
    raise ValueError("Missing values found in candidate dataset.")

if (df["disease"] == "").any() or (df["symptoms"] == "").any():
    raise ValueError("Empty disease or symptom values found.")

if df.duplicated(subset=["disease", "symptoms"]).any():
    raise ValueError("Duplicate disease-symptom rows found.")

if df["symptoms"].duplicated().any():
    raise ValueError(
        "Duplicate symptom descriptions found. "
        "Recheck the candidate dataset before splitting."
    )

print("\n========== DATASET VALIDATION ==========")
print("Input:", INPUT_PATH)
print("Records:", len(df))
print("Diseases:", df["disease"].nunique())
print("Unique symptoms:", df["symptoms"].nunique())


# ============================================================
# 4. CREATE REPRODUCIBLE LABEL MAPPING
# ============================================================

diseases = sorted(df["disease"].unique())

label_to_id = {
    disease: index
    for index, disease in enumerate(diseases)
}

df["label"] = df["disease"].map(label_to_id).astype(int)

label_mapping = pd.DataFrame({
    "label": range(len(diseases)),
    "disease": diseases
})

disease_distribution = (
    df["disease"]
    .value_counts()
    .rename_axis("disease")
    .reset_index(name="sample_count")
)

print("\n========== LABEL ENCODING ==========")
print("Total disease classes:", len(diseases))


# ============================================================
# 5. GENERATE TF-IDF FEATURES
# ============================================================

print("\n========== NEAR-DUPLICATE GROUPING ==========")
print("Generating TF-IDF features...")

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    min_df=1,
    max_features=100000,
    sublinear_tf=True
)

X = vectorizer.fit_transform(df["symptoms"])

print("TF-IDF matrix shape:", X.shape)
print(
    "Sparse matrix memory:",
    round(
        (X.data.nbytes + X.indices.nbytes + X.indptr.nbytes)
        / (1024 ** 2),
        2
    ),
    "MB"
)


# ============================================================
# 6. FIND PRACTICAL NEAR-DUPLICATE CANDIDATE LINKS
# ============================================================

if len(df) <= N_NEIGHBORS:
    raise ValueError("Not enough records for nearest-neighbor search.")

neighbor_model = NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_jobs=1
)

neighbor_model.fit(X)

candidate_edges = set()

total_chunks = (len(df) + CHUNK_SIZE - 1) // CHUNK_SIZE

for chunk_number, start in enumerate(
    range(0, len(df), CHUNK_SIZE),
    start=1
):
    end = min(start + CHUNK_SIZE, len(df))

    distances, indices = neighbor_model.kneighbors(
        X[start:end],
        n_neighbors=N_NEIGHBORS
    )

    for local_index in range(end - start):

        original_index = start + local_index

        for distance, neighbor_index in zip(
            distances[local_index],
            indices[local_index]
        ):
            neighbor_index = int(neighbor_index)

            # Do not compare a record with itself.
            if original_index == neighbor_index:
                continue

            similarity = 1.0 - float(distance)

            if similarity >= SIMILARITY_THRESHOLD:
                pair = (
                    min(original_index, neighbor_index),
                    max(original_index, neighbor_index)
                )

                candidate_edges.add(pair)

    if chunk_number % 20 == 0 or chunk_number == total_chunks:
        print(
            f"Processed chunks: {chunk_number}/{total_chunks} | "
            f"Candidate links: {len(candidate_edges)}"
        )

print("\nDetected candidate links:", len(candidate_edges))


# ============================================================
# 7. GROUP CONNECTED NEAR-DUPLICATE RECORDS
# ============================================================

# Union-Find / Disjoint Set implementation.
# Connected records are assigned to the same group.

parent = np.arange(len(df), dtype=np.int64)
rank = np.zeros(len(df), dtype=np.int8)


def find_root(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]

    return x


def union(a, b):
    root_a = find_root(a)
    root_b = find_root(b)

    if root_a == root_b:
        return

    if rank[root_a] < rank[root_b]:
        parent[root_a] = root_b

    elif rank[root_a] > rank[root_b]:
        parent[root_b] = root_a

    else:
        parent[root_b] = root_a
        rank[root_a] += 1


for a, b in candidate_edges:
    union(a, b)

roots = np.array(
    [find_root(i) for i in range(len(df))],
    dtype=np.int64
)

df["group_id"] = pd.factorize(roots)[0]

group_sizes = df.groupby("group_id").size()

print("\n========== GROUPING SUMMARY ==========")
print("Total records:", len(df))
print("Detected candidate links:", len(candidate_edges))
print("Unique similarity groups:", len(group_sizes))
print("Groups containing multiple records:", (group_sizes > 1).sum())
print("Largest group size:", group_sizes.max())
print("Average group size:", round(group_sizes.mean(), 3))


# ============================================================
# 8. CREATE GROUP-AWARE 70/15/15 SPLITS
# ============================================================

print("\n========== GROUP-AWARE SPLITTING ==========")

# Stage 1:
# Use 10 stratified group folds.
# Three folds become temporary data (~30%).
# Seven folds become training data (~70%).

outer_splitter = StratifiedGroupKFold(
    n_splits=OUTER_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

temporary_indices = []
training_indices = []

for fold_number, (train_idx, validation_idx) in enumerate(
    outer_splitter.split(
        np.zeros(len(df)),
        df["label"],
        groups=df["group_id"]
    )
):
    if fold_number < TEMP_FOLDS:
        temporary_indices.extend(validation_idx.tolist())
    else:
        training_indices.extend(validation_idx.tolist())

training_indices = np.array(training_indices, dtype=int)
temporary_indices = np.array(temporary_indices, dtype=int)

# Stage 2:
# Divide temporary data into validation and test (~15% each).

temporary_df = df.iloc[temporary_indices].copy()

inner_splitter = StratifiedGroupKFold(
    n_splits=2,
    shuffle=True,
    random_state=RANDOM_STATE
)

validation_relative, test_relative = next(
    inner_splitter.split(
        np.zeros(len(temporary_df)),
        temporary_df["label"],
        groups=temporary_df["group_id"]
    )
)

validation_indices = temporary_indices[validation_relative]
test_indices = temporary_indices[test_relative]

train_df = df.iloc[training_indices].copy()
validation_df = df.iloc[validation_indices].copy()
test_df = df.iloc[test_indices].copy()

print("\nSplit sizes:")
print("Training:", len(train_df))
print("Validation:", len(validation_df))
print("Testing:", len(test_df))


# ============================================================
# 9. VERIFY NO GROUP LEAKAGE
# ============================================================

train_groups = set(train_df["group_id"])
validation_groups = set(validation_df["group_id"])
test_groups = set(test_df["group_id"])

train_validation_overlap = train_groups & validation_groups
train_test_overlap = train_groups & test_groups
validation_test_overlap = validation_groups & test_groups

if train_validation_overlap:
    raise RuntimeError("Group leakage between train and validation.")

if train_test_overlap:
    raise RuntimeError("Group leakage between train and test.")

if validation_test_overlap:
    raise RuntimeError("Group leakage between validation and test.")

# Also verify exact symptom text does not cross splits.

train_symptoms = set(train_df["symptoms"])
validation_symptoms = set(validation_df["symptoms"])
test_symptoms = set(test_df["symptoms"])

exact_train_validation = train_symptoms & validation_symptoms
exact_train_test = train_symptoms & test_symptoms
exact_validation_test = validation_symptoms & test_symptoms

if (
    exact_train_validation
    or exact_train_test
    or exact_validation_test
):
    raise RuntimeError("Exact symptom leakage detected.")

print("\n========== LEAKAGE VERIFICATION ==========")
print("Train-validation group overlap:", len(train_validation_overlap))
print("Train-test group overlap:", len(train_test_overlap))
print("Validation-test group overlap:", len(validation_test_overlap))

print("Train-validation exact symptom overlap:", len(exact_train_validation))
print("Train-test exact symptom overlap:", len(exact_train_test))
print("Validation-test exact symptom overlap:", len(exact_validation_test))


# ============================================================
# 10. CHECK DISEASE REPRESENTATION IN EACH SPLIT
# ============================================================

all_diseases = set(df["disease"])

split_details = {
    "Training": train_df,
    "Validation": validation_df,
    "Testing": test_df
}

class_coverage = {}

print("\n========== CLASS COVERAGE ==========")

for name, subset in split_details.items():

    present = set(subset["disease"])
    missing = sorted(all_diseases - present)

    class_coverage[name] = missing

    print(f"\n{name}:")
    print("Records:", len(subset))
    print("Percentage:", round(len(subset) / len(df) * 100, 2))
    print("Disease classes present:", len(present))
    print("Disease classes missing:", len(missing))

    if missing:
        print("Missing disease examples:", missing[:20])


# ============================================================
# 11. PREPARE OUTPUT DATA
# ============================================================

# group_id is an audit-only field.
# Do not include it in the BioBERT training CSVs.

output_columns = ["disease", "symptoms", "label"]

final_output = df[output_columns].copy()

train_output = train_df[output_columns].copy()
validation_output = validation_df[output_columns].copy()
test_output = test_df[output_columns].copy()


# ============================================================
# 12. GENERATE SPLIT REPORT
# ============================================================

report_lines = []

report_lines.append("=" * 75)
report_lines.append("PHASE 6 V2 - DATASET SPLIT REPORT")
report_lines.append("=" * 75)

report_lines.append(f"Input dataset: {INPUT_PATH}")
report_lines.append(f"Total records: {len(df)}")
report_lines.append(f"Total diseases: {len(diseases)}")
report_lines.append(f"Similarity threshold: {SIMILARITY_THRESHOLD}")
report_lines.append(f"Nearest neighbors: {N_NEIGHBORS}")
report_lines.append(f"Candidate links: {len(candidate_edges)}")
report_lines.append(f"Similarity groups: {len(group_sizes)}")
report_lines.append(f"Largest group: {group_sizes.max()}")

for name, subset in split_details.items():

    percentage = len(subset) / len(df) * 100

    report_lines.append("")
    report_lines.append(f"{name}:")
    report_lines.append(f"Records: {len(subset)}")
    report_lines.append(f"Percentage: {percentage:.2f}%")
    report_lines.append(
        f"Disease classes present: {subset['disease'].nunique()}"
    )
    report_lines.append(
        f"Missing disease classes: {len(class_coverage[name])}"
    )

    if class_coverage[name]:
        report_lines.append(
            "Missing examples: " + ", ".join(class_coverage[name][:20])
        )

report_lines.append("")
report_lines.append("GROUP LEAKAGE:")
report_lines.append(f"Train-validation: {len(train_validation_overlap)}")
report_lines.append(f"Train-test: {len(train_test_overlap)}")
report_lines.append(f"Validation-test: {len(validation_test_overlap)}")

report_lines.append("")
report_lines.append("EXACT SYMPTOM LEAKAGE:")
report_lines.append(f"Train-validation: {len(exact_train_validation)}")
report_lines.append(f"Train-test: {len(exact_train_test)}")
report_lines.append(f"Validation-test: {len(exact_validation_test)}")

report_lines.append("")
report_lines.append(
    "LIMITATION: Similarity grouping uses only the top "
    f"{N_NEIGHBORS - 1} non-self nearest-neighbor candidates per record. "
    "It is not an exhaustive all-pairs similarity search. "
    "Unidentified near-duplicate or semantic overlap may remain."
)

report_text = "\n".join(report_lines)


# ============================================================
# 13. SAVE OUTPUTS WITHOUT OVERWRITING EXISTING FILES
# ============================================================

FINAL_DIR.mkdir(parents=True, exist_ok=True)
SPLIT_DIR.mkdir(parents=True, exist_ok=True)

final_output.to_csv(
    FINAL_DIR / "final_dataset.csv",
    index=False
)

label_mapping.to_csv(
    FINAL_DIR / "label_mapping.csv",
    index=False
)

disease_distribution.to_csv(
    FINAL_DIR / "disease_distribution.csv",
    index=False
)

train_output.to_csv(
    SPLIT_DIR / "train.csv",
    index=False
)

validation_output.to_csv(
    SPLIT_DIR / "validation.csv",
    index=False
)

test_output.to_csv(
    SPLIT_DIR / "test.csv",
    index=False
)

with open(
    SPLIT_DIR / "split_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report_text)


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("PHASE 6 V2 COMPLETED SUCCESSFULLY")
print("=" * 75)

print("\nFinal dataset:", FINAL_DIR / "final_dataset.csv")
print("Label mapping:", FINAL_DIR / "label_mapping.csv")
print("Disease distribution:", FINAL_DIR / "disease_distribution.csv")

print("\nTraining:", SPLIT_DIR / "train.csv")
print("Validation:", SPLIT_DIR / "validation.csv")
print("Testing:", SPLIT_DIR / "test.csv")
print("Report:", SPLIT_DIR / "split_report.txt")

print("\nOriginal dataset and splits were not modified.")
print("Review split_report.txt before starting BioBERT training.")

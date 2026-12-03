import pandas as pd
import re
from pathlib import Path

# =========================================================
# PROJECT PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

SOURCE_FILE = ROOT / "dataset" / "raw" / "medcorpus_disease.csv"
FINAL_FILE = ROOT / "dataset" / "final" / "final_dataset.csv"

OUTPUT_DIR = (
    ROOT
    / "evaluation_results"
    / "dataset_audit"
    / "medcorpus"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(SOURCE_FILE).fillna("")
final_df = pd.read_csv(FINAL_FILE).fillna("")


# =========================================================
# 1. NORMALIZATION
# =========================================================

def normalize(text):
    text = str(text).lower().replace("_", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def canonical_symptoms(text):
    """
    Canonicalize clearly comma-separated symptom lists.

    Example:
    fever, cough, headache
    headache, fever, cough

    Both produce the same canonical key.

    Natural-language descriptions are not split into
    individual symptoms.
    """

    text = str(text).strip()

    if "," not in text:
        return ""

    parts = [
        normalize(part)
        for part in text.split(",")
    ]

    parts = sorted(set(part for part in parts if part))

    if len(parts) < 2:
        return ""

    return " | ".join(parts)


def symptom_key(text):
    """
    Prefer canonical matching for comma-separated lists.
    Otherwise use the normalized full description.
    """

    canonical = canonical_symptoms(text)

    if canonical:
        return "LIST:" + canonical

    normalized = normalize(text)

    if normalized:
        return "TEXT:" + normalized

    return ""


# =========================================================
# 2. EXTRACT MEDCORPUS RECORDS
# =========================================================

def extract_patient_text(text):

    match = re.search(
        r"Patient:\s*(.*)",
        str(text),
        re.I | re.S
    )

    if not match:
        return ""

    symptoms = match.group(1).strip()

    symptoms = re.sub(
        r"^I may have\s*",
        "",
        symptoms,
        flags=re.I
    )

    return symptoms.strip()


def extract_patient_disease(text):

    match = re.match(
        r"\s*You may have\s+(.+?)\s*$",
        str(text),
        re.I | re.S
    )

    return match.group(1).strip() if match else ""


def extract_generic_disease(text):
    """
    Extract a disease label from generic target formats.

    Supports:
    - Plain disease names
    - You may have [disease]
    - The patient is dealing with [disease]

    Other long responses are excluded for manual inspection.
    """

    text = str(text).strip()

    if not text:
        return ""

    # Format: You may have [disease]
    match = re.match(
        r"You may have\s+(.+?)\s*$",
        text,
        re.I | re.S
    )

    if match:
        return match.group(1).strip()

    # Format: The patient is dealing with [disease]
    match = re.search(
        r"patient is dealing with\s+(.+?)[.!]?\s*$",
        text,
        re.I | re.S
    )

    if match:
        return match.group(1).strip()

    # Accept short, plain disease-name targets.
    if len(text) <= 100 and not re.search(r"[.!?\n]", text):
        return text

    return ""


# Identify Patient-format records
is_patient = df["input_text"].str.contains(
    r"Patient:",
    case=False,
    na=False,
    regex=True
)

# Identify generic symptom-prompt records,
# excluding Patient-format records to avoid double counting.
is_generic = (
    df["input_text"].str.match(
        r"^\s*Diagnose disease from symptoms:\s*\S",
        case=False,
        na=False
    )
    & ~is_patient
)


# -------------------------
# Extract generic records
# -------------------------

generic = df[is_generic].copy()

generic["symptoms"] = generic["input_text"].str.replace(
    r"^\s*Diagnose disease from symptoms:\s*",
    "",
    regex=True,
    flags=re.I
).str.strip()

generic["disease"] = generic["target_text"].apply(
    extract_generic_disease
)

generic["source_type"] = "generic"


# -------------------------
# Extract patient records
# -------------------------

patient = df[is_patient].copy()

patient["symptoms"] = patient["input_text"].apply(
    extract_patient_text
)

patient["disease"] = patient["target_text"].apply(
    extract_patient_disease
)

patient["source_type"] = "patient"


# =========================================================
# 3. COMBINE AND VALIDATE CANDIDATES
# =========================================================

candidates = pd.concat(
    [
        generic[["symptoms", "disease", "source_type"]],
        patient[["symptoms", "disease", "source_type"]]
    ],
    ignore_index=True
)

candidates["normalized_symptoms"] = (
    candidates["symptoms"].apply(normalize)
)

candidates["normalized_disease"] = (
    candidates["disease"].apply(normalize)
)

candidates["symptom_key"] = (
    candidates["symptoms"].apply(symptom_key)
)

valid = candidates[
    (candidates["normalized_symptoms"] != "") &
    (candidates["normalized_disease"] != "") &
    (candidates["symptom_key"] != "")
].copy()

invalid = candidates.drop(valid.index).copy()


print("\n========== EXTRACTION SUMMARY ==========")

print("Generic records:", len(generic))
print("Patient records:", len(patient))
print("Total candidates:", len(candidates))
print("Valid candidates:", len(valid))
print("Invalid or unextractable candidates:", len(invalid))

print("\nSample extracted records:")

print(
    valid[["symptoms", "disease", "source_type"]]
    .head(15)
    .to_string(index=False)
)


# =========================================================
# 4. MEDCORPUS INTERNAL DUPLICATE / CONFLICT ANALYSIS
# =========================================================

groups = valid.groupby("symptom_key")

duplicate_groups = groups.filter(
    lambda x: len(x) > 1
)

conflict_groups = groups.filter(
    lambda x: x["normalized_disease"].nunique() > 1
)


print("\n========== INTERNAL SYMPTOM ANALYSIS ==========")

print("Unique symptom keys:", groups.ngroups)

print(
    "Repeated symptom groups:",
    duplicate_groups["symptom_key"].nunique()
)

print("Records in repeated groups:", len(duplicate_groups))

print(
    "Conflicting symptom groups:",
    conflict_groups["symptom_key"].nunique()
)

print("Records in conflicting groups:", len(conflict_groups))


# -------------------------
# Save internal conflicts
# -------------------------

conflicts = (
    conflict_groups.groupby("symptom_key")
    .agg(
        record_count=("disease", "size"),
        diseases=(
            "disease",
            lambda x: " | ".join(sorted(set(x)))
        ),
        sources=(
            "source_type",
            lambda x: " | ".join(sorted(set(x)))
        )
    )
    .reset_index()
)

conflicts.to_csv(
    OUTPUT_DIR / "medcorpus_candidate_conflicts.csv",
    index=False
)


# =========================================================
# 5. PREPARE FINAL DATASET LOOKUP
# =========================================================

final_df["normalized_symptoms"] = (
    final_df["symptoms"].apply(normalize)
)

final_df["normalized_disease"] = (
    final_df["disease"].apply(normalize)
)

final_df["symptom_key"] = (
    final_df["symptoms"].apply(symptom_key)
)


# Primary lookup: canonical symptom keys
final_lookup = {}

for key, group in final_df.groupby("symptom_key"):

    if key:
        final_lookup[key] = set(
            group["normalized_disease"]
        )


# Secondary lookup: exact normalized descriptions
exact_lookup = {}

for symptom, group in final_df.groupby("normalized_symptoms"):

    if symptom:
        exact_lookup[symptom] = set(
            group["normalized_disease"]
        )


# =========================================================
# 6. COMPARE MEDCORPUS WITH FINAL DATASET
# =========================================================

results = []

for _, row in valid.iterrows():

    candidate_key = row["symptom_key"]
    candidate_symptoms = row["normalized_symptoms"]
    candidate_disease = row["normalized_disease"]

    matched_diseases = set()
    match_method = "no_match"

    # First: canonical symptom comparison
    if candidate_key in final_lookup:

        matched_diseases = final_lookup[candidate_key]
        match_method = "canonical"

    # Fallback: exact normalized text comparison
    elif candidate_symptoms in exact_lookup:

        matched_diseases = exact_lookup[candidate_symptoms]
        match_method = "exact"

    # Determine comparison status
    if not matched_diseases:

        status = "no_symptom_match"

    elif candidate_disease in matched_diseases:

        if len(matched_diseases) > 1:
            status = "same_and_conflicting_labels"
        else:
            status = "same_symptom_same_disease"

    else:

        status = "same_symptom_conflicting_disease"

    results.append({
        "symptoms": row["symptoms"],
        "disease": row["disease"],
        "source_type": row["source_type"],
        "normalized_symptoms": candidate_symptoms,
        "normalized_disease": candidate_disease,
        "symptom_key": candidate_key,
        "match_method": match_method,
        "status": status,
        "existing_diseases": " | ".join(
            sorted(matched_diseases)
        )
    })


overlap_df = pd.DataFrame(results)

overlap_df.to_csv(
    OUTPUT_DIR / "medcorpus_candidate_final_overlap.csv",
    index=False
)


# =========================================================
# 7. OVERLAP SUMMARY
# =========================================================

status_counts = overlap_df["status"].value_counts()

same = status_counts.get(
    "same_symptom_same_disease", 0
)

conflicting = status_counts.get(
    "same_symptom_conflicting_disease", 0
)

both = status_counts.get(
    "same_and_conflicting_labels", 0
)

not_found = status_counts.get(
    "no_symptom_match", 0
)


print("\n========== OVERLAP WITH FINAL DATASET ==========")

print("Same symptom + same disease:", same)

print("Same symptom + conflicting disease:", conflicting)

print("Same symptom + both matching and conflicting labels:", both)

print("No matching symptom:", not_found)

print("Total compared records:", len(overlap_df))


print("\n========== MATCH METHOD ==========")

print(
    overlap_df["match_method"]
    .value_counts()
    .to_string()
)


# =========================================================
# 8. DISEASE LABEL COVERAGE
# =========================================================

existing_labels = set(
    final_df["normalized_disease"]
)

candidate_labels = set(
    valid["normalized_disease"]
)

matched_labels = candidate_labels & existing_labels
unmatched_labels = candidate_labels - existing_labels


print("\n========== DISEASE LABEL COVERAGE ==========")

print("Unique candidate diseases:", len(candidate_labels))

print("Exact existing label matches:", len(matched_labels))

print("Unmatched candidate labels:", len(unmatched_labels))


print("\nUnmatched labels:")

for label in sorted(unmatched_labels):
    print("-", label)


label_report = pd.DataFrame({
    "candidate_disease": sorted(candidate_labels)
})

label_report["matches_existing_class"] = (
    label_report["candidate_disease"].isin(existing_labels)
)

label_report.to_csv(
    OUTPUT_DIR / "medcorpus_candidate_label_coverage.csv",
    index=False
)


# =========================================================
# 9. SAVE UNEXTRACTABLE RECORDS
# =========================================================

invalid.to_csv(
    OUTPUT_DIR / "medcorpus_unextractable_candidates.csv",
    index=False
)


# =========================================================
# 10. FINAL REPORT
# =========================================================

print("\n========== OUTPUT FILES ==========")

print(
    "1.",
    OUTPUT_DIR / "medcorpus_candidate_conflicts.csv"
)

print(
    "2.",
    OUTPUT_DIR / "medcorpus_candidate_final_overlap.csv"
)

print(
    "3.",
    OUTPUT_DIR / "medcorpus_candidate_label_coverage.csv"
)

print(
    "4.",
    OUTPUT_DIR / "medcorpus_unextractable_candidates.csv"
)

print("\nAudit completed.")

print("Original datasets and trained models were NOT modified.")
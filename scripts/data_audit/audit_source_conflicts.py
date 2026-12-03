
import os
import re
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "evaluation_results" / "dataset_audit" / "source_conflicts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_text(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).lower()).strip()


def audit_source(name, df, text_col, label_col):
    print("\n" + "=" * 70)
    print(f"SOURCE AUDIT: {name}")
    print("=" * 70)

    data = df[[text_col, label_col]].copy()

    data["normalized_text"] = data[text_col].apply(normalize_text)
    data["normalized_label"] = data[label_col].apply(normalize_text)

    groups = (
        data[data["normalized_text"] != ""]
        .groupby("normalized_text")
        .agg(
            records=("normalized_label", "size"),
            label_count=("normalized_label", "nunique"),
            labels=("normalized_label",
                    lambda x: sorted(set(x)))
        )
        .reset_index()
    )

    conflicts = groups[groups["label_count"] > 1].copy()

    print("Total records:", len(data))
    print("Unique normalized descriptions:", len(groups))
    print("Descriptions with conflicting labels:", len(conflicts))
    print("Records in conflicting groups:",
          conflicts["records"].sum())

    if len(groups):
        print("Conflicting description percentage:",
              round(len(conflicts) / len(groups) * 100, 2), "%")

    print("\nTop 10 conflicting descriptions:")

    if not conflicts.empty:
        print(
            conflicts.sort_values(
                "records", ascending=False
            ).head(10).to_string(index=False)
        )
    else:
        print("No exact normalized-text conflicts found.")

    output_path = os.path.join(
        OUTPUT_DIR, f"{name}_source_conflicts.csv"
    )

    conflicts.to_csv(output_path, index=False)
    print("\nSaved:", output_path)


# --------------------------------------------------
# SOURCE 1: Final symptoms to disease
# --------------------------------------------------

df1 = pd.read_csv(
    ROOT / "dataset" / "raw" / "final_symptoms_to_disease.csv"
)

audit_source(
    "final_symptoms_to_disease",
    df1,
    "symptom_text",
    "diseases"
)

# Additional check: symptom order-independent matching
print("\n========== SOURCE 1: CANONICAL SYMPTOM CHECK ==========")

def canonical_symptoms(value):
    if pd.isna(value):
        return ""

    symptoms = [
        normalize_text(item)
        for item in str(value).split(",")
    ]

    symptoms = sorted(set(
        item for item in symptoms if item
    ))

    return " | ".join(symptoms)


df1["canonical_symptoms"] = (
    df1["symptom_text"].apply(canonical_symptoms)
)

canonical_groups = (
    df1.groupby("canonical_symptoms")
    .agg(
        records=("diseases", "size"),
        label_count=("diseases", "nunique"),
        labels=("diseases",
                lambda x: sorted(set(
                    normalize_text(v) for v in x
                )))
    )
    .reset_index()
)

canonical_conflicts = canonical_groups[
    (canonical_groups["label_count"] > 1) &
    (canonical_groups["canonical_symptoms"] != "")
]

print("Unique canonical symptom combinations:",
      len(canonical_groups))
print("Canonical combinations with conflicting labels:",
      len(canonical_conflicts))
print("Records in canonical conflicting groups:",
      canonical_conflicts["records"].sum())

canonical_conflicts.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "final_symptoms_canonical_conflicts.csv"
    ),
    index=False
)


# --------------------------------------------------
# SOURCE 2: MedCorpus
# --------------------------------------------------

df2 = pd.read_csv(
    ROOT / "dataset" / "raw" / "medcorpus_disease.csv"
)

audit_source(
    "medcorpus",
    df2,
    "input_text",
    "target_text"
)

print("\n========== MEDCORPUS TARGET INSPECTION ==========")
print("Unique target answers:",
      df2["target_text"].nunique())

print("\nMost frequent target answers:")
print(
    df2["target_text"].value_counts().head(15).to_string()
)


# --------------------------------------------------
# SOURCE 3: Symptom2Disease
# --------------------------------------------------

df3 = pd.read_csv(
    ROOT / "dataset" / "raw" / "Symptom2Disease.csv"
)

audit_source(
    "symptom2disease",
    df3,
    "text",
    "label"
)

print("\n========== ALL SOURCE AUDITS COMPLETED ==========")

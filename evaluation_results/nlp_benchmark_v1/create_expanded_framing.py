
import pandas as pd
from pathlib import Path

folder = Path("evaluation_results/nlp_benchmark_v1")

source = pd.read_csv(
    folder / "benchmark_source_audit.csv"
)

compact = source[
    source["source_category"] == "compact_keywords"
].copy()

rows = []

for _, row in compact.iterrows():

    original = str(row["symptoms"]).strip().lower().rstrip(".")

    variants = {
        "B_period": original + ".",
        "C_patient_reports": (
            f"the patient reports: {original}."
        )
    }

    for variant, text in variants.items():
        rows.append({
            "source_id": row["source_id"],
            "disease": row["disease"],
            "label": row["label"],
            "variant": variant,
            "input_text": text
        })

result = pd.DataFrame(rows)

output = folder / "expanded_framing_variants.csv"

result.to_csv(output, index=False)

print("=" * 80)
print("EXPANDED FRAMING BENCHMARK")
print("=" * 80)

print("Original records:", compact["source_id"].nunique())
print("Total inputs:", len(result))
print("Unique diseases:", compact["disease"].nunique())

print("\nVariant counts:")
print(result["variant"].value_counts())

print("\nDisease coverage:")
print(
    compact.groupby("disease")["source_id"]
    .count()
    .describe()
)

assert len(result) == len(compact) * 2
assert result.groupby("source_id")["variant"].nunique().eq(2).all()

print("\nAll verification checks passed.")
print("Output:", output)

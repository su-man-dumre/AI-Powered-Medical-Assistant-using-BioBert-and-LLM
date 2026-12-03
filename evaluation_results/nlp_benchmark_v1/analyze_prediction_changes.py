
import pandas as pd
from pathlib import Path

folder = Path("evaluation_results/nlp_benchmark_v1")

df = pd.read_csv(folder / "pilot_predictions.csv")

top1 = df[df["rank"] == 1].copy()

top1["correct"] = (
    top1["disease"] == top1["predicted_disease"]
)

predictions = top1.pivot(
    index="source_id",
    columns="variant",
    values="predicted_disease"
)

correctness = top1.pivot(
    index="source_id",
    columns="variant",
    values="correct"
)

scores = top1.pivot(
    index="source_id",
    columns="variant",
    values="score"
)

metadata = (
    top1[["source_id", "disease", "input_text"]]
    .drop_duplicates("source_id")
    .set_index("source_id")
)

report = metadata.join(
    predictions.add_prefix("prediction_")
).join(
    correctness.add_prefix("correct_")
).join(
    scores.add_prefix("score_")
)

# Check whether each variant changed the correctness
# compared with the original input.

print("\n" + "=" * 85)
print("PAIRED PREDICTION CHANGE ANALYSIS")
print("=" * 85)

for variant in [
    "B_period",
    "C_patient_reports",
    "D_sentence_case"
]:
    original = correctness["A_original"]
    changed = correctness[variant]

    improved = ((~original) & changed).sum()
    worsened = (original & (~changed)).sum()
    unchanged = (original == changed).sum()

    print(f"\nA_original vs {variant}")
    print("Previously incorrect, now correct:", improved)
    print("Previously correct, now incorrect:", worsened)
    print("Correctness unchanged:", unchanged)

# Count top-1 prediction changes.
print("\n" + "=" * 85)
print("TOP-1 PREDICTION CHANGES")
print("=" * 85)

for variant in [
    "B_period",
    "C_patient_reports",
    "D_sentence_case"
]:
    changed = (
        predictions["A_original"] != predictions[variant]
    ).sum()

    print(f"{variant}: {changed} changed predictions")

# Save all records where at least one prediction changed.
changed_records = report[
    report[
        [f"prediction_{v}" for v in [
            "A_original",
            "B_period",
            "C_patient_reports",
            "D_sentence_case"
        ]]
    ].nunique(axis=1) > 1
].copy()

output = folder / "pilot_changed_predictions.csv"

changed_records.to_csv(output)

print("\nRecords with at least one changed prediction:",
      len(changed_records))

print("Saved:", output)

print("\nFirst 15 changed records:")

print(
    changed_records[
        [
            "disease",
            "prediction_A_original",
            "correct_A_original",
            "prediction_B_period",
            "correct_B_period",
            "prediction_C_patient_reports",
            "correct_C_patient_reports",
            "prediction_D_sentence_case",
            "correct_D_sentence_case"
        ]
    ].head(15).to_string()
)

print("\nDiagnostic analysis completed.")

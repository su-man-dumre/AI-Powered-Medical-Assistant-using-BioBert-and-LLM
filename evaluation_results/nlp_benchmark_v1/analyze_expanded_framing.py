
import pandas as pd
from pathlib import Path
from scipy.stats import binomtest

FOLDER = Path(__file__).resolve().parent

INPUT_FILE = FOLDER / "expanded_framing_predictions.csv"

df = pd.read_csv(INPUT_FILE)

print("=" * 85)
print("EXPANDED FRAMING BENCHMARK — PAIRED ANALYSIS")
print("=" * 85)

# --------------------------------------------------
# 1. Extract top-1 predictions
# --------------------------------------------------

top1 = df[df["rank"] == 1].copy()

top1["top1_correct"] = (
    top1["disease"] == top1["predicted_disease"]
)

b = (
    top1[top1["variant"] == "B_period"]
    .set_index("source_id")
)

c = (
    top1[top1["variant"] == "C_patient_reports"]
    .set_index("source_id")
)

# Verify paired records
assert len(b) == len(c)
assert b.index.is_unique and c.index.is_unique
assert set(b.index) == set(c.index)

# Verify ground-truth labels match
assert (b["disease"] == c["disease"]).all()

# --------------------------------------------------
# 2. Extract top-5 correctness
# --------------------------------------------------

top5 = (
    df.assign(
        correct=df["disease"] == df["predicted_disease"]
    )
    .groupby(["source_id", "variant"])
    .agg(top5_correct=("correct", "max"))
    .reset_index()
)

b5 = (
    top5[top5["variant"] == "B_period"]
    .set_index("source_id")
)

c5 = (
    top5[top5["variant"] == "C_patient_reports"]
    .set_index("source_id")
)

# --------------------------------------------------
# 3. Calculate paired correctness transitions
# --------------------------------------------------

def transitions(b_correct, c_correct):
    improved = ((~b_correct) & c_correct).sum()
    worsened = (b_correct & (~c_correct)).sum()
    unchanged = (b_correct == c_correct).sum()

    return int(improved), int(worsened), int(unchanged)

top1_improved, top1_worsened, top1_unchanged = transitions(
    b["top1_correct"], c["top1_correct"]
)

top5_improved, top5_worsened, top5_unchanged = transitions(
    b5["top5_correct"], c5["top5_correct"]
)

# --------------------------------------------------
# 4. Calculate accuracy and prediction agreement
# --------------------------------------------------

n = len(b)

b_top1_accuracy = b["top1_correct"].mean() * 100
c_top1_accuracy = c["top1_correct"].mean() * 100

b_top5_accuracy = b5["top5_correct"].mean() * 100
c_top5_accuracy = c5["top5_correct"].mean() * 100

prediction_changes = (
    b["predicted_disease"] != c["predicted_disease"]
).sum()

prediction_agreement = (
    1 - prediction_changes / n
) * 100

# --------------------------------------------------
# 5. Exact McNemar test for paired top-1 correctness
# --------------------------------------------------

discordant = top1_improved + top1_worsened

if discordant > 0:
    mcnemar_p = binomtest(
        top1_improved,
        n=discordant,
        p=0.5,
        alternative="two-sided"
    ).pvalue
else:
    mcnemar_p = 1.0

# --------------------------------------------------
# 6. Print overall results
# --------------------------------------------------

print("\nSAMPLE INFORMATION")
print("-" * 85)
print(f"Paired source records: {n}")
print(f"Unique diseases: {b['disease'].nunique()}")

print("\nTOP-1 ACCURACY")
print("-" * 85)
print(f"B_period:          {b_top1_accuracy:.2f}%")
print(f"C_patient_reports: {c_top1_accuracy:.2f}%")
print(f"Difference (C - B): {c_top1_accuracy - b_top1_accuracy:+.2f} percentage points")

print("\nTOP-1 CORRECTNESS TRANSITIONS")
print("-" * 85)
print(f"Incorrect -> Correct: {top1_improved}")
print(f"Correct -> Incorrect: {top1_worsened}")
print(f"Correctness unchanged: {top1_unchanged}")
print(f"Top-1 prediction changes: {prediction_changes}")
print(f"Top-1 prediction agreement: {prediction_agreement:.2f}%")

print("\nTOP-5 ACCURACY")
print("-" * 85)
print(f"B_period:          {b_top5_accuracy:.2f}%")
print(f"C_patient_reports: {c_top5_accuracy:.2f}%")
print(f"Difference (C - B): {c_top5_accuracy - b_top5_accuracy:+.2f} percentage points")

print("\nTOP-5 CORRECTNESS TRANSITIONS")
print("-" * 85)
print(f"Incorrect -> Correct: {top5_improved}")
print(f"Correct -> Incorrect: {top5_worsened}")
print(f"Correctness unchanged: {top5_unchanged}")

print("\nPAIRED STATISTICAL TEST — TOP-1 CORRECTNESS")
print("-" * 85)
print(f"Discordant pairs: {discordant}")
print(f"Exact McNemar p-value: {mcnemar_p:.6f}")

# --------------------------------------------------
# 7. Export records with changed top-1 predictions
# --------------------------------------------------

comparison = pd.DataFrame({
    "source_id": b.index,
    "actual_disease": b["disease"].values,
    "period_prediction": b["predicted_disease"].values,
    "period_correct": b["top1_correct"].values,
    "patient_report_prediction": c["predicted_disease"].values,
    "patient_report_correct": c["top1_correct"].values,
    "period_score": b["score"].values,
    "patient_report_score": c["score"].values,
    "top5_period_correct": b5["top5_correct"].values,
    "top5_patient_report_correct": c5["top5_correct"].values,
})

changed = comparison[
    comparison["period_prediction"]
    != comparison["patient_report_prediction"]
].copy()

changed.to_csv(
    FOLDER / "expanded_framing_changed_predictions.csv",
    index=False
)

print("\nCHANGED TOP-1 PREDICTIONS")
print("-" * 85)
print(f"Changed records: {len(changed)}")
print(f"Unchanged records: {n - len(changed)}")
print("\nFirst 15 changed records:")
print(changed.head(15).to_string(index=False))

# --------------------------------------------------
# 8. Per-disease analysis
# --------------------------------------------------

per_disease = comparison.groupby("actual_disease").agg(
    records=("source_id", "count"),
    period_top1_accuracy=("period_correct", "mean"),
    patient_report_top1_accuracy=("patient_report_correct", "mean"),
    period_top5_accuracy=("top5_period_correct", "mean"),
    patient_report_top5_accuracy=("top5_patient_report_correct", "mean"),
).reset_index()

for col in [
    "period_top1_accuracy",
    "patient_report_top1_accuracy",
    "period_top5_accuracy",
    "patient_report_top5_accuracy",
]:
    per_disease[col] *= 100

per_disease["top1_difference"] = (
    per_disease["patient_report_top1_accuracy"]
    - per_disease["period_top1_accuracy"]
)

per_disease["top5_difference"] = (
    per_disease["patient_report_top5_accuracy"]
    - per_disease["period_top5_accuracy"]
)

per_disease = per_disease.sort_values(
    "top1_difference"
)

per_disease.to_csv(
    FOLDER / "expanded_framing_per_disease.csv",
    index=False
)

print("\nPER-DISEASE RESULTS")
print("-" * 85)
print("10 diseases most negatively affected (top-1):")
print(
    per_disease.head(10).to_string(index=False)
)

print("\n10 diseases most positively affected (top-1):")
print(
    per_disease.tail(10)
    .sort_values("top1_difference", ascending=False)
    .to_string(index=False)
)

# --------------------------------------------------
# 9. Save overall summary
# --------------------------------------------------

summary = pd.DataFrame([{
    "records": n,
    "diseases": b["disease"].nunique(),
    "period_top1_accuracy": b_top1_accuracy,
    "patient_report_top1_accuracy": c_top1_accuracy,
    "period_top5_accuracy": b_top5_accuracy,
    "patient_report_top5_accuracy": c_top5_accuracy,
    "top1_improved": top1_improved,
    "top1_worsened": top1_worsened,
    "top1_unchanged": top1_unchanged,
    "top5_improved": top5_improved,
    "top5_worsened": top5_worsened,
    "top5_unchanged": top5_unchanged,
    "prediction_changes": int(prediction_changes),
    "prediction_agreement_percent": prediction_agreement,
    "mcnemar_exact_p_value": mcnemar_p,
}])

summary.to_csv(
    FOLDER / "expanded_framing_summary.csv",
    index=False
)

print("\n" + "=" * 85)
print("ANALYSIS COMPLETED")
print("=" * 85)
print("Saved files:")
print("- expanded_framing_summary.csv")
print("- expanded_framing_changed_predictions.csv")
print("- expanded_framing_per_disease.csv")

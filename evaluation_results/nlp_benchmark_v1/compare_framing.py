
import pandas as pd
from pathlib import Path

folder = Path("evaluation_results/nlp_benchmark_v1")

df = pd.read_csv(folder / "pilot_predictions.csv")

# Top-1 predictions
top1 = df[df["rank"] == 1].copy()

top1["correct"] = (
    top1["disease"] == top1["predicted_disease"]
)

# Top-5 correctness
top5 = (
    df.assign(
        correct=df["disease"] == df["predicted_disease"]
    )
    .groupby(["source_id", "variant"])
    .agg(top5_correct=("correct", "max"))
    .reset_index()
)

# Extract B and C
b = top1[top1["variant"] == "B_period"].set_index("source_id")
c = top1[top1["variant"] == "C_patient_reports"].set_index("source_id")

b5 = top5[top5["variant"] == "B_period"].set_index("source_id")
c5 = top5[top5["variant"] == "C_patient_reports"].set_index("source_id")

print("=" * 80)
print("PERIOD VS PATIENT-REPORT FRAMING")
print("=" * 80)

# Top-1 correctness transitions
b_correct = b["correct"]
c_correct = c["correct"]

improved = ((~b_correct) & c_correct).sum()
worsened = (b_correct & (~c_correct)).sum()
unchanged = (b_correct == c_correct).sum()

print("\nTOP-1 CORRECTNESS CHANGES")
print("Incorrect -> Correct:", improved)
print("Correct -> Incorrect:", worsened)
print("Correctness unchanged:", unchanged)

print("\nTOP-1 PREDICTION CHANGES")
changed = b["predicted_disease"] != c["predicted_disease"]
print("Changed predictions:", changed.sum())
print("Unchanged predictions:", (~changed).sum())

# Top-5 correctness transitions
b5_correct = b5["top5_correct"]
c5_correct = c5["top5_correct"]

print("\nTOP-5 CORRECTNESS CHANGES")
print("Incorrect -> Correct:", ((~b5_correct) & c5_correct).sum())
print("Correct -> Incorrect:", (b5_correct & (~c5_correct)).sum())
print("Correctness unchanged:", (b5_correct == c5_correct).sum())

# Export detailed cases where B and C top-1 differ
changed_ids = b.index[changed]

details = []

for source_id in changed_ids:
    details.append({
        "source_id": source_id,
        "actual_disease": b.loc[source_id, "disease"],
        "period_prediction": b.loc[source_id, "predicted_disease"],
        "period_correct": b.loc[source_id, "correct"],
        "patient_report_prediction": c.loc[source_id, "predicted_disease"],
        "patient_report_correct": c.loc[source_id, "correct"],
        "period_score": b.loc[source_id, "score"],
        "patient_report_score": c.loc[source_id, "score"],
    })

details_df = pd.DataFrame(details)

details_df.to_csv(
    folder / "period_vs_framing_changes.csv",
    index=False
)

print("\nCHANGED RECORDS")
if len(details_df):
    print(details_df.to_string(index=False))

print("\nSaved: period_vs_framing_changes.csv")
print("\nComparison completed.")


import pandas as pd
from pathlib import Path
from itertools import combinations

folder = Path("evaluation_results/nlp_benchmark_v1")

input_file = folder / "pilot_predictions.csv"

df = pd.read_csv(input_file)

variants = [
    "A_original",
    "B_period",
    "C_patient_reports",
    "D_sentence_case"
]

# Separate top-1 predictions.
top1 = df[df["rank"] == 1].copy()

# Calculate top-5 correctness for every input.
top5 = (
    df.assign(
        correct=df["disease"] == df["predicted_disease"]
    )
    .groupby(["source_id", "variant"])
    .agg(top5_correct=("correct", "max"))
    .reset_index()
)

top1["top1_correct"] = (
    top1["disease"] == top1["predicted_disease"]
)

# Combine top-1 and top-5 results.
metrics = top1.merge(
    top5,
    on=["source_id", "variant"]
)

# --------------------------------------------------
# 1. PERFORMANCE BY INPUT VARIANT
# --------------------------------------------------

summary = (
    metrics.groupby("variant")
    .agg(
        samples=("source_id", "count"),
        top1_accuracy=("top1_correct", "mean"),
        top5_accuracy=("top5_correct", "mean"),
        mean_top1_score=("score", "mean")
    )
    .reindex(variants)
    .reset_index()
)

for column in [
    "top1_accuracy",
    "top5_accuracy",
    "mean_top1_score"
]:
    summary[column] = summary[column] * 100

summary.to_csv(
    folder / "pilot_variant_summary.csv",
    index=False
)

# --------------------------------------------------
# 2. TOP-1 PREDICTION CONSISTENCY
# --------------------------------------------------

prediction_pivot = top1.pivot(
    index="source_id",
    columns="variant",
    values="predicted_disease"
).reindex(columns=variants)

all_four_same = (
    prediction_pivot.nunique(axis=1) == 1
)

all_four_consistency = all_four_same.mean() * 100

# --------------------------------------------------
# 3. AGREEMENT WITH ORIGINAL INPUT
# --------------------------------------------------

baseline_agreement = {}

for variant in variants[1:]:
    agreement = (
        prediction_pivot["A_original"]
        == prediction_pivot[variant]
    ).mean() * 100

    baseline_agreement[variant] = agreement

# --------------------------------------------------
# 4. PAIRWISE AGREEMENT
# --------------------------------------------------

pairwise = []

for first, second in combinations(variants, 2):
    agreement = (
        prediction_pivot[first]
        == prediction_pivot[second]
    ).mean() * 100

    pairwise.append({
        "variant_1": first,
        "variant_2": second,
        "agreement_percent": agreement
    })

pairwise_df = pd.DataFrame(pairwise)

pairwise_df.to_csv(
    folder / "pilot_pairwise_agreement.csv",
    index=False
)

# --------------------------------------------------
# 5. TOP-1 SCORE VARIATION
# --------------------------------------------------

score_pivot = top1.pivot(
    index="source_id",
    columns="variant",
    values="score"
).reindex(columns=variants)

average_score_range = (
    score_pivot.max(axis=1)
    - score_pivot.min(axis=1)
).mean() * 100

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 85)
print("BIOBERT V2 - CONTROLLED NLP PILOT EVALUATION")
print("=" * 85)

print("\n1. PERFORMANCE BY INPUT VARIANT")

print(
    summary.to_string(
        index=False,
        formatters={
            "top1_accuracy": "{:.2f}%".format,
            "top5_accuracy": "{:.2f}%".format,
            "mean_top1_score": "{:.2f}%".format
        }
    )
)

print("\n2. TOP-1 PREDICTION CONSISTENCY")

print(
    f"All four variants produced the same top-1 "
    f"prediction: {all_four_consistency:.2f}%"
)

print("\n3. AGREEMENT WITH ORIGINAL INPUT")

for variant, value in baseline_agreement.items():
    print(f"{variant}: {value:.2f}%")

print("\n4. PAIRWISE AGREEMENT")

print(
    pairwise_df.to_string(
        index=False,
        formatters={
            "agreement_percent": "{:.2f}%".format
        }
    )
)

print("\n5. TOP-1 SCORE VARIATION")

print(
    "Average per-record top-1 score range: "
    f"{average_score_range:.2f} percentage points"
)

print("\n" + "=" * 85)
print("OUTPUT FILES")
print("=" * 85)

print("pilot_variant_summary.csv")
print("pilot_pairwise_agreement.csv")

print("\nAnalysis completed successfully.")

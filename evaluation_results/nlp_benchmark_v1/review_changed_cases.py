
import pandas as pd
from pathlib import Path

folder = Path("evaluation_results/nlp_benchmark_v1")

predictions = pd.read_csv(
    folder / "pilot_predictions.csv"
)

changed = pd.read_csv(
    folder / "pilot_changed_predictions.csv",
    index_col="source_id"
)

source_ids = changed.index.astype(str).tolist()

# Keep all five predictions for all four variants
# of the nine changed records.
review = predictions[
    predictions["source_id"].astype(str).isin(source_ids)
].copy()

review["is_correct"] = (
    review["disease"] == review["predicted_disease"]
)

variant_order = {
    "A_original": 1,
    "B_period": 2,
    "C_patient_reports": 3,
    "D_sentence_case": 4
}

review["variant_order"] = review["variant"].map(
    variant_order
)

review = review.sort_values(
    ["source_id", "variant_order", "rank"]
)

review = review.drop(columns=["variant_order"])

output = folder / "pilot_case_review.csv"

review.to_csv(output, index=False)

print("=" * 85)
print("DETAILED REVIEW OF CHANGED PREDICTIONS")
print("=" * 85)

print("Changed source records:", len(source_ids))
print("Total prediction rows:", len(review))
print("Expected prediction rows:", len(source_ids) * 4 * 5)

for source_id in source_ids:

    case = review[review["source_id"] == source_id]

    actual = case["disease"].iloc[0]
    original_text = case[
        case["variant"] == "A_original"
    ]["input_text"].iloc[0]

    print("\n" + "=" * 85)
    print("SOURCE:", source_id)
    print("ACTUAL DISEASE:", actual)
    print("ORIGINAL SYMPTOMS:", original_text)

    for variant in variant_order:

        subset = case[case["variant"] == variant]

        print(f"\n{variant}:")

        for _, row in subset.iterrows():
            status = "CORRECT" if row["is_correct"] else ""
            print(
                f"  {row['rank']}. "
                f"{row['predicted_disease']} "
                f"({row['score']:.4f}) {status}"
            )

print("\n" + "=" * 85)
print("Saved:", output)
print("Detailed case review completed.")

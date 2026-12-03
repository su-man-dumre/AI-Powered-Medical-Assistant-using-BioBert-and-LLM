
import sys
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path("backend").resolve()))

from disease_api.services.biobert_service import BioBERTService

input_file = Path(
    "evaluation_results/nlp_benchmark_v1/pilot_variants.csv"
)

output_file = Path(
    "evaluation_results/nlp_benchmark_v1/pilot_predictions.csv"
)

df = pd.read_csv(input_file)

print("=" * 80)
print("LOADING BIOBERT V2")
print("=" * 80)

service = BioBERTService()

print(f"\nRunning predictions on {len(df)} inputs...")

results = []

for index, row in df.iterrows():
    predictions = service.predict(
        str(row["input_text"]),
        top_k=5
    )

    for rank, prediction in enumerate(predictions, start=1):
        results.append({
            "source_id": row["source_id"],
            "disease": row["disease"],
            "label": row["label"],
            "variant": row["variant"],
            "input_text": row["input_text"],
            "rank": rank,
            "predicted_disease": prediction["disease"],
            "score": prediction["score"],
        })

    if (index + 1) % 25 == 0:
        print(f"Processed {index + 1}/{len(df)} inputs")

result_df = pd.DataFrame(results)
result_df.to_csv(output_file, index=False)

print("\n" + "=" * 80)
print("PREDICTIONS COMPLETED")
print("=" * 80)

print("Inputs processed:", len(df))
print("Prediction rows:", len(result_df))
print("Unique source records:", result_df["source_id"].nunique())
print("Variants:", result_df["variant"].nunique())
print("Output:", output_file)

assert len(result_df) == 2000
assert result_df["source_id"].nunique() == 100

print("\nAll verification checks passed.")

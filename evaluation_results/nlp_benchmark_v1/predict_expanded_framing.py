
import pandas as pd
from pathlib import Path
import sys
import torch

# Project paths
ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "evaluation_results" / "nlp_benchmark_v1"

INPUT_FILE = FOLDER / "expanded_framing_variants.csv"
OUTPUT_FILE = FOLDER / "expanded_framing_predictions.csv"

# Import the existing BioBERT service
sys.path.insert(0, str(ROOT / "backend"))

from disease_api.services.biobert_service import BioBERTService

print("=" * 80)
print("EXPANDED FRAMING BENCHMARK — BIOBERT INFERENCE")
print("=" * 80)

# Load benchmark inputs
df = pd.read_csv(INPUT_FILE)

print(f"Total inputs: {len(df)}")
print(f"Unique source records: {df['source_id'].nunique()}")
print(f"Variants: {df['variant'].value_counts().to_dict()}")

# Load existing model
print("\nLoading BioBERT V2...")
service = BioBERTService()
print("BioBERT V2 loaded successfully.")

# Run predictions
prediction_rows = []

for index, row in df.iterrows():
    results = service.predict(row["input_text"], top_k=5)

    for rank, result in enumerate(results, start=1):
        prediction_rows.append({
            "source_id": row["source_id"],
            "disease": row["disease"],
            "label": row["label"],
            "variant": row["variant"],
            "rank": rank,
            "predicted_disease": result["disease"],
            "score": result["score"],
        })

    if (index + 1) % 100 == 0:
        print(f"Processed {index + 1}/{len(df)} inputs")

# Save predictions
predictions = pd.DataFrame(prediction_rows)
predictions.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 80)
print("INFERENCE COMPLETED")
print("=" * 80)
print(f"Prediction rows: {len(predictions)}")
print(f"Output: {OUTPUT_FILE}")
print(f"CUDA available: {torch.cuda.is_available()}")
print("\nPrediction counts:")
print(predictions["variant"].value_counts())

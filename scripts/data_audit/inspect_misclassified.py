
import pandas as pd

# Load original test data and predictions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

test = pd.read_csv(ROOT / "dataset" / "splits" / "test.csv")

pred = pd.read_csv(
    ROOT / "evaluation_results" / "baseline" / "test_predictions.csv"
)

mapping = pd.read_csv(
    ROOT / "dataset" / "final" / "label_mapping.csv"
)

# Verify row alignment
assert len(test) == len(pred), "Row count mismatch!"
assert (
    test["label"].astype(int).to_numpy()
    == pred["actual_label"].astype(int).to_numpy()
).all(), "Prediction order does not match test data!"

# Join predictions with original symptoms
data = test.copy()

data["predicted_label"] = pred["predicted_label"].astype(int)
data["confidence"] = pred["top_class_softmax_score"]

label_to_disease = dict(
    zip(mapping["label"], mapping["disease"])
)

data["predicted_disease"] = data["predicted_label"].map(
    label_to_disease
)

# Confusion pairs to investigate
pairs = [
    (233, 231),  # Skin Polyp -> Skin Disorder
    (233, 232),  # Skin Polyp -> Skin Pigmentation Disorder
    (224, 232),  # Seborrheic Keratosis -> Skin Pigmentation Disorder
    (219, 210),  # Schizophrenia -> Psychotic Disorder
    (70, 170),   # Dengue -> Malaria
]

print("\n========== MISCLASSIFIED EXAMPLES ==========")

for actual, predicted in pairs:

    actual_name = label_to_disease[actual]
    predicted_name = label_to_disease[predicted]

    examples = data[
        (data["label"] == actual)
        & (data["predicted_label"] == predicted)
    ].head(5)

    print(f"\n{actual_name} -> {predicted_name}")
    print("-" * 70)

    if examples.empty:
        print("No examples found.")
        continue

    for _, row in examples.iterrows():
        print("\nActual:", actual_name)
        print("Predicted:", predicted_name)
        print("Confidence:", round(float(row["confidence"]), 4))
        print("Symptoms:", row["symptoms"])

# Save the extracted examples
selected = pd.concat([
    data[
        (data["label"] == actual)
        & (data["predicted_label"] == predicted)
    ]
    for actual, predicted in pairs
])

# Save the extracted examples
OUTPUT_FILE = (
    ROOT / "evaluation_results"
    / "error_analysis"
    / "selected_misclassified_examples.csv"
)

selected.to_csv(OUTPUT_FILE, index=False)

print("\nSaved examples to:")
print(OUTPUT_FILE)

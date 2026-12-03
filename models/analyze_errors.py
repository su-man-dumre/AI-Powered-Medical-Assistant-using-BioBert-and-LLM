
import pandas as pd

# Load test predictions and disease mapping
predictions = pd.read_csv(
    "evaluation_results/test_predictions.csv"
)

mapping = pd.read_csv(
    "dataset/final/label_mapping.csv"
)

# Create numeric label -> disease name mapping
label_to_disease = dict(
    zip(mapping["label"], mapping["disease"])
)

# Identify incorrect predictions
errors = predictions[
    predictions["actual_label"] != predictions["predicted_label"]
].copy()

errors["actual_disease"] = errors["actual_label"].map(
    label_to_disease
)

errors["predicted_disease"] = errors["predicted_label"].map(
    label_to_disease
)

# Weak-performing classes
weak_labels = [70, 233, 231, 205, 79, 224, 232, 219]

weak_errors = errors[
    errors["actual_label"].isin(weak_labels)
]

print("\n========== OVERALL ERROR ANALYSIS ==========")

print("Total test samples:", len(predictions))
print("Incorrect predictions:", len(errors))
print(
    "Error rate:",
    round(len(errors) / len(predictions) * 100, 2),
    "%"
)

print("\n========== WEAK CLASS ERROR ANALYSIS ==========")

for label in weak_labels:
    disease = label_to_disease[label]

    class_errors = weak_errors[
        weak_errors["actual_label"] == label
    ]

    print(f"\n{disease} (Class {label})")
    print("Incorrect predictions:", len(class_errors))

    print(
        class_errors["predicted_disease"]
        .value_counts()
        .head(5)
        .to_string()
    )

# Save detailed errors
errors.to_csv(
    "evaluation_results/incorrect_predictions.csv",
    index=False
)

print("\nSaved incorrect predictions to:")
print("evaluation_results/incorrect_predictions.csv")

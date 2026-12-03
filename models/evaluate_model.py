
import os
import json
import numpy as np
import pandas as pd
import torch

from datasets import load_from_disk
from transformers import (
    BertForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

MODEL_DIR = "saved_models/biobert_disease_classifier"
TEST_DATA_PATH = "dataset/tokenized/test"
LABEL_MAPPING_PATH = "dataset/final/label_mapping.csv"
RESULTS_DIR = "evaluation_results"


BATCH_SIZE = 4

os.makedirs(RESULTS_DIR, exist_ok=True)


# ==========================================
# 2. CHECK HARDWARE
# ==========================================

print("\nChecking hardware...")

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Evaluation device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

print("\nLoading fine-tuned BioBERT model...")

if not os.path.exists(MODEL_DIR):
    raise FileNotFoundError(f"Model directory not found: {MODEL_DIR}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

model = BertForSequenceClassification.from_pretrained(MODEL_DIR)

num_labels = model.config.num_labels

print("Model loaded successfully!")
print("Disease classes:", num_labels)


# ==========================================
# 4. LOAD TEST DATASET
# ==========================================

print("\nLoading test dataset...")

test_dataset = load_from_disk(TEST_DATA_PATH)

if "label" in test_dataset.column_names:
    test_dataset = test_dataset.rename_column("label", "labels")

if "labels" not in test_dataset.column_names:
    raise ValueError("Test dataset must contain a label column.")

print("Test samples:", len(test_dataset))

unique_labels = set(test_dataset["labels"])

if min(unique_labels) < 0 or max(unique_labels) >= num_labels:
    raise ValueError("Test labels do not match model output classes.")

print("Unique test labels:", len(unique_labels))


# ==========================================
# 5. EVALUATION METRICS
# ==========================================

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    accuracy = accuracy_score(labels, predictions)

    precision_macro, recall_macro, f1_macro, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    _, _, f1_weighted, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="weighted",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "macro_precision": precision_macro,
        "macro_recall": recall_macro,
        "macro_f1": f1_macro,
        "weighted_f1": f1_weighted
    }


# ==========================================
# 6. PREPARE EVALUATION
# ==========================================

print("\nPreparing evaluation...")

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer,
    pad_to_multiple_of=8
)

evaluation_args = TrainingArguments(
    output_dir=os.path.join(RESULTS_DIR, "temporary"),
    per_device_eval_batch_size=BATCH_SIZE,
    fp16=torch.cuda.is_available(),
    report_to="none",
    dataloader_num_workers=0
)

trainer = Trainer(
    model=model,
    args=evaluation_args,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)


# ==========================================
# 7. RUN TEST EVALUATION
# ==========================================

print("\n" + "=" * 55)
print("STARTING BIOBERT TEST EVALUATION")
print("=" * 55)

results = trainer.predict(test_dataset)

print("\nTEST RESULTS")

for key, value in results.metrics.items():
    print(f"{key}: {value}")


# ==========================================
# 8. SAVE METRICS
# ==========================================

metrics_path = os.path.join(
    RESULTS_DIR,
    "test_metrics.json"
)

with open(metrics_path, "w") as file:
    json.dump(results.metrics, file, indent=4)

print("\nTest metrics saved:", metrics_path)


# ==========================================
# 9. CONFUSION MATRIX
# ==========================================

print("\nGenerating confusion matrix...")

true_labels = results.label_ids

predicted_labels = np.argmax(
    results.predictions,
    axis=-1
)

matrix = confusion_matrix(
    true_labels,
    predicted_labels,
    labels=list(range(num_labels))
)

matrix_path = os.path.join(
    RESULTS_DIR,
    "confusion_matrix.csv"
)

pd.DataFrame(matrix).to_csv(
    matrix_path,
    index=False
)

print("Confusion matrix saved:", matrix_path)


# ==========================================
# 10. CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    true_labels,
    predicted_labels,
    labels=list(range(num_labels)),
    output_dict=True,
    zero_division=0
)

report_path = os.path.join(
    RESULTS_DIR,
    "classification_report.json"
)

with open(report_path, "w") as file:
    json.dump(report, file, indent=4)

print("Classification report saved:", report_path)


# ==========================================
# 11. SAVE SAMPLE PREDICTIONS
# ==========================================

probabilities = torch.softmax(
    torch.tensor(results.predictions),
    dim=-1
).numpy()

confidence = np.max(probabilities, axis=-1)

prediction_df = pd.DataFrame({
    "actual_label": true_labels,
    "predicted_label": predicted_labels,
    "top_class_softmax_score": confidence
})

prediction_path = os.path.join(
    RESULTS_DIR,
    "test_predictions.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)

print("Predictions saved:", prediction_path)


# ==========================================
# 12. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 55)
print("BIOBERT TEST EVALUATION COMPLETED!")
print("=" * 55)

print(f"Test Accuracy: {results.metrics['test_accuracy'] * 100:.2f}%")
print(f"Macro Precision: {results.metrics['test_macro_precision'] * 100:.2f}%")
print(f"Macro Recall: {results.metrics['test_macro_recall'] * 100:.2f}%")
print(f"Macro F1: {results.metrics['test_macro_f1'] * 100:.2f}%")
print(f"Weighted F1: {results.metrics['test_weighted_f1'] * 100:.2f}%")

print("\nAll evaluation files saved in:", RESULTS_DIR)

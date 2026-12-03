
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from datasets import load_from_disk

from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = (
    BASE_DIR / "saved_models" / "biobert_disease_classifier_v2"
)

TOKENIZED_TEST_DIR = (
    BASE_DIR / "dataset" / "tokenized_v2" / "test"
)

LABEL_MAPPING_PATH = (
    BASE_DIR / "dataset" / "final_v2" / "label_mapping.csv"
)

RESULTS_DIR = (
    BASE_DIR / "evaluation_results" / "model_evaluation_v2"
)

EVAL_BATCH_SIZE = 4

# Protect previous evaluation results
if RESULTS_DIR.exists() and any(RESULTS_DIR.iterdir()):
    raise FileExistsError(
        f"Results directory already contains files: {RESULTS_DIR}\n"
        "Inspect the existing results or choose a new directory."
    )

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. CHECK GPU
# =====================================================

print("\nChecking hardware...")

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA GPU not detected. Check your PyTorch installation."
    )

DEVICE = torch.device("cuda")

print("GPU detected:", torch.cuda.get_device_name(0))


# =====================================================
# 3. VERIFY REQUIRED FILES
# =====================================================

print("\nChecking required files...")

for path in [
    MODEL_DIR,
    TOKENIZED_TEST_DIR,
    LABEL_MAPPING_PATH
]:

    if not path.exists():
        raise FileNotFoundError(
            f"Required file or directory not found: {path}"
        )

print("All required paths verified!")


# =====================================================
# 4. LOAD DISEASE LABEL MAPPING
# =====================================================

print("\nLoading disease label mapping...")

label_df = pd.read_csv(LABEL_MAPPING_PATH)

required_columns = {"label", "disease"}

if not required_columns.issubset(label_df.columns):
    raise ValueError(
        "Label mapping must contain 'label' and 'disease'."
    )

label_df["label"] = label_df["label"].astype(int)

if label_df["disease"].duplicated().any():
    raise ValueError("Duplicate disease names in label mapping.")

NUM_LABELS = len(label_df)

if sorted(label_df["label"].tolist()) != list(range(NUM_LABELS)):
    raise ValueError(
        "Disease labels must be consecutive integers starting from 0."
    )

id2label = {
    int(row.label): str(row.disease)
    for row in label_df.itertuples(index=False)
}

disease_names = [
    id2label[i] for i in range(NUM_LABELS)
]

print("Total disease classes:", NUM_LABELS)


# =====================================================
# 5. LOAD SAVED BIOBERT V2 MODEL
# =====================================================

print("\nLoading trained BioBERT V2 model...")

tokenizer = BertTokenizer.from_pretrained(
    str(MODEL_DIR)
)

model = BertForSequenceClassification.from_pretrained(
    str(MODEL_DIR)
)

model.to(DEVICE)

model.eval()

if model.config.num_labels != NUM_LABELS:
    raise ValueError(
        f"Model has {model.config.num_labels} output classes, "
        f"but mapping contains {NUM_LABELS}."
    )

print("Model loaded successfully!")
print("Model device:", next(model.parameters()).device)
print("Output classes:", model.config.num_labels)


# =====================================================
# 6. LOAD TEST DATASET
# =====================================================

print("\nLoading untouched V2 test dataset...")

test_dataset = load_from_disk(
    str(TOKENIZED_TEST_DIR)
)

if len(test_dataset) == 0:
    raise ValueError("Test dataset is empty.")

if "label" not in test_dataset.column_names:
    raise ValueError("Test dataset does not contain a label column.")

test_labels = np.asarray(test_dataset["label"])

if test_labels.min() < 0 or test_labels.max() >= NUM_LABELS:
    raise ValueError("Invalid labels found in test dataset.")

test_classes = np.unique(test_labels)

if len(test_classes) != NUM_LABELS:
    raise ValueError(
        f"Expected {NUM_LABELS} test classes, "
        f"but found {len(test_classes)}."
    )

print("Test samples:", len(test_dataset))
print("Test disease classes:", len(test_classes))


# =====================================================
# 7. PREPARE TEST DATASET
# =====================================================

test_dataset = test_dataset.rename_column(
    "label",
    "labels"
)

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer,
    pad_to_multiple_of=8
)


# =====================================================
# 8. INITIALIZE EVALUATION TRAINER
# =====================================================

print("\nPreparing evaluation configuration...")

training_args = TrainingArguments(
    output_dir=str(RESULTS_DIR / "trainer_output"),

    per_device_eval_batch_size=EVAL_BATCH_SIZE,

    fp16=True,

    dataloader_num_workers=0,

    report_to="none"
)


trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator
)


# =====================================================
# 9. RUN INDEPENDENT TEST EVALUATION
# =====================================================

print("\n" + "=" * 60)
print("STARTING BIOBERT V2 TEST EVALUATION")
print("=" * 60)

print("Test samples:", len(test_dataset))
print("Disease classes:", NUM_LABELS)
print("Evaluation batch size:", EVAL_BATCH_SIZE)

prediction_output = trainer.predict(
    test_dataset,
    metric_key_prefix="test"
)

logits = prediction_output.predictions

true_labels = prediction_output.label_ids

predicted_labels = np.argmax(
    logits,
    axis=-1
)

# Calculate prediction confidence
probabilities = torch.softmax(
    torch.tensor(logits, dtype=torch.float32),
    dim=-1
).numpy()

confidence_scores = probabilities.max(axis=1)


# =====================================================
# 10. CALCULATE OVERALL METRICS
# =====================================================

print("\nCalculating overall test metrics...")

accuracy = accuracy_score(
    true_labels,
    predicted_labels
)

precision, recall, macro_f1, _ = (
    precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        average="macro",
        zero_division=0
    )
)

_, _, weighted_f1, _ = (
    precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        average="weighted",
        zero_division=0
    )
)

overall_metrics = {
    "test_samples": int(len(true_labels)),
    "disease_classes": int(NUM_LABELS),
    "test_loss": float(prediction_output.metrics["test_loss"]),
    "accuracy": float(accuracy),
    "macro_precision": float(precision),
    "macro_recall": float(recall),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1)
}

print("\n" + "=" * 60)
print("BIOBERT V2 TEST RESULTS")
print("=" * 60)

for metric, value in overall_metrics.items():

    if isinstance(value, float):
        print(f"{metric}: {value:.6f}")
    else:
        print(f"{metric}: {value}")


# =====================================================
# 11. GENERATE PER-DISEASE CLASSIFICATION REPORT
# =====================================================

print("\nGenerating per-disease classification report...")

report = classification_report(
    true_labels,
    predicted_labels,
    labels=list(range(NUM_LABELS)),
    target_names=disease_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_path = (
    RESULTS_DIR / "per_disease_classification_report.csv"
)

report_df.to_csv(report_path, index=True)

print("Classification report saved:", report_path)


# =====================================================
# 12. GENERATE CONFUSION MATRIX
# =====================================================

print("\nGenerating confusion matrix...")

cm = confusion_matrix(
    true_labels,
    predicted_labels,
    labels=list(range(NUM_LABELS))
)

confusion_df = pd.DataFrame(
    cm,
    index=disease_names,
    columns=disease_names
)

confusion_path = RESULTS_DIR / "confusion_matrix.csv"

confusion_df.to_csv(confusion_path)

print("Confusion matrix shape:", cm.shape)
print("Confusion matrix saved:", confusion_path)


# =====================================================
# 13. SAVE INDIVIDUAL TEST PREDICTIONS
# =====================================================

print("\nSaving individual test predictions...")

prediction_df = pd.DataFrame({

    "true_label": true_labels,

    "predicted_label": predicted_labels,

    "true_disease": [
        id2label[int(label)]
        for label in true_labels
    ],

    "predicted_disease": [
        id2label[int(label)]
        for label in predicted_labels
    ],

    "confidence": confidence_scores,

    "correct": (
        true_labels == predicted_labels
    )

})

prediction_path = RESULTS_DIR / "test_predictions.csv"

prediction_df.to_csv(
    prediction_path,
    index=False
)

print("Predictions saved:", prediction_path)


# =====================================================
# 14. SAVE OVERALL TEST METRICS
# =====================================================

metrics_path = RESULTS_DIR / "test_metrics.json"

with open(metrics_path, "w") as file:

    json.dump(
        overall_metrics,
        file,
        indent=4
    )

print("Metrics saved:", metrics_path)


# =====================================================
# 15. PREDICTION SUMMARY
# =====================================================

correct_predictions = int(
    (true_labels == predicted_labels).sum()
)

incorrect_predictions = int(
    (true_labels != predicted_labels).sum()
)

print("\nPrediction summary:")
print("Correct predictions:", correct_predictions)
print("Incorrect predictions:", incorrect_predictions)

print(
    "Mean prediction confidence:",
    round(float(confidence_scores.mean()), 4)
)


# =====================================================
# 16. COMPLETION
# =====================================================

print("\n" + "=" * 60)
print("BIOBERT V2 TEST EVALUATION COMPLETED!")
print("=" * 60)

print("\nResults directory:", RESULTS_DIR)

print("\nGenerated files:")
print("1. test_metrics.json")
print("2. per_disease_classification_report.csv")
print("3. confusion_matrix.csv")
print("4. test_predictions.csv")

print("\nThis evaluation used the untouched V2 test dataset.")

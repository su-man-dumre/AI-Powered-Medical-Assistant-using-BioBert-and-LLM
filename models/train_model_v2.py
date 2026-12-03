
from pathlib import Path
import inspect
import json

import numpy as np
import pandas as pd
import torch

from datasets import load_from_disk
from transformers import (
    BertTokenizer,
    BertConfig,
    BertForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TOKENIZED_DIR = BASE_DIR / "dataset" / "tokenized_v2"

LABEL_MAPPING_PATH = (
    BASE_DIR / "dataset" / "final_v2" / "label_mapping.csv"
)

MODEL_OUTPUT_DIR = (
    BASE_DIR / "saved_models" / "biobert_disease_classifier_v2"
)

MODEL_NAME = "dmis-lab/biobert-base-cased-v1.1"

NUM_EPOCHS = 3
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 4
GRADIENT_ACCUMULATION = 4

LEARNING_RATE = 2e-5

# Protect existing model outputs
if MODEL_OUTPUT_DIR.exists() and any(MODEL_OUTPUT_DIR.iterdir()):
    raise FileExistsError(
        f"Output directory already contains files: {MODEL_OUTPUT_DIR}\n"
        "Choose another output directory or inspect existing files first."
    )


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

print(
    "GPU memory:",
    round(
        torch.cuda.get_device_properties(0).total_memory
        / (1024 ** 3),
        2
    ),
    "GB"
)


# =====================================================
# 3. LOAD V2 LABEL MAPPING
# =====================================================

print("\nLoading V2 disease label mapping...")

if not LABEL_MAPPING_PATH.exists():
    raise FileNotFoundError(LABEL_MAPPING_PATH)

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

# Map numeric IDs to actual disease names
id2label = {
    int(row.label): str(row.disease)
    for row in label_df.itertuples(index=False)
}

label2id = {
    disease: label
    for label, disease in id2label.items()
}

print("Total disease classes:", NUM_LABELS)


# =====================================================
# 4. LOAD BIOBERT TOKENIZER
# =====================================================

print("\nLoading BioBERT tokenizer...")

tokenizer = BertTokenizer.from_pretrained(
    MODEL_NAME,
    do_lower_case=False
)

print("Tokenizer loaded successfully!")


# =====================================================
# 5. LOAD V2 TOKENIZED DATASETS
# =====================================================

print("\nLoading V2 tokenized datasets...")

train_dataset = load_from_disk(
    str(TOKENIZED_DIR / "train")
)

val_dataset = load_from_disk(
    str(TOKENIZED_DIR / "validation")
)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))


# =====================================================
# 6. VALIDATE DATASETS AND LABELS
# =====================================================

def validate_labels(dataset, name):

    if len(dataset) == 0:
        raise ValueError(f"{name} dataset is empty.")

    if "label" not in dataset.column_names:
        raise ValueError(
            f"'label' column missing from {name} dataset."
        )

    labels = np.asarray(dataset["label"])

    if labels.min() < 0 or labels.max() >= NUM_LABELS:
        raise ValueError(
            f"Invalid labels found in {name} dataset."
        )

    unique_labels = np.unique(labels)

    if len(unique_labels) != NUM_LABELS:
        raise ValueError(
            f"{name} does not contain all {NUM_LABELS} classes."
        )

    print(
        f"{name}: {len(labels)} samples, "
        f"{len(unique_labels)} classes."
    )


validate_labels(train_dataset, "Training")
validate_labels(val_dataset, "Validation")

# Rename label to labels for Hugging Face Trainer
train_dataset = train_dataset.rename_column(
    "label", "labels"
)

val_dataset = val_dataset.rename_column(
    "label", "labels"
)


# =====================================================
# 7. LOAD BIOBERT CLASSIFICATION MODEL
# =====================================================

print("\nLoading BioBERT classification model...")

config = BertConfig.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=id2label,
    label2id=label2id
)

model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    config=config
)

model.gradient_checkpointing_enable()

model.to(DEVICE)

print("BioBERT classification model loaded!")
print("Number of disease classes:", model.config.num_labels)
print("Model device:", next(model.parameters()).device)


# =====================================================
# 8. DYNAMIC PADDING
# =====================================================

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer,
    pad_to_multiple_of=8
)


# =====================================================
# 9. EVALUATION METRICS
# =====================================================

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    precision, recall, macro_f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    _, _, weighted_f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="weighted",
            zero_division=0
        )
    )

    accuracy = accuracy_score(labels, predictions)

    return {
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    }


# =====================================================
# 10. TRAINING CONFIGURATION
# =====================================================

print("\nPreparing training configuration...")

training_params = {

    "output_dir": str(MODEL_OUTPUT_DIR / "checkpoints"),

    "num_train_epochs": NUM_EPOCHS,

    "per_device_train_batch_size": TRAIN_BATCH_SIZE,

    "per_device_eval_batch_size": EVAL_BATCH_SIZE,

    "gradient_accumulation_steps": GRADIENT_ACCUMULATION,

    "learning_rate": LEARNING_RATE,

    "weight_decay": 0.01,

    "warmup_ratio": 0.1,

    "logging_steps": 100,

    "save_strategy": "epoch",

    "load_best_model_at_end": True,

    "metric_for_best_model": "eval_macro_f1",

    "greater_is_better": True,

    "save_total_limit": 2,

    "fp16": True,

    "gradient_checkpointing": True,

    "dataloader_num_workers": 0,

    "report_to": "none",

    "seed": 42
}

# Support older and newer Transformers versions
supported_params = inspect.signature(
    TrainingArguments.__init__
).parameters

if "eval_strategy" in supported_params:
    training_params["eval_strategy"] = "epoch"
else:
    training_params["evaluation_strategy"] = "epoch"


training_args = TrainingArguments(
    **training_params
)


# =====================================================
# 11. INITIALIZE TRAINER
# =====================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)


# =====================================================
# 12. START TRAINING
# =====================================================

print("\n" + "=" * 60)
print("STARTING BIOBERT V2 FINE-TUNING")
print("=" * 60)

print("Device:", DEVICE)
print("Disease classes:", NUM_LABELS)
print("Epochs:", NUM_EPOCHS)
print("Training batch size:", TRAIN_BATCH_SIZE)
print(
    "Effective batch size:",
    TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION
)

torch.cuda.reset_peak_memory_stats()

train_result = trainer.train()


# =====================================================
# 13. SAVE BEST MODEL
# =====================================================

print("\nSaving best BioBERT V2 model...")

trainer.save_model(str(MODEL_OUTPUT_DIR))

tokenizer.save_pretrained(str(MODEL_OUTPUT_DIR))

label_df.to_csv(
    MODEL_OUTPUT_DIR / "label_mapping.csv",
    index=False
)

with open(
    MODEL_OUTPUT_DIR / "training_metrics.json",
    "w"
) as file:

    json.dump(
        train_result.metrics,
        file,
        indent=4
    )


# =====================================================
# 14. FINAL VALIDATION EVALUATION
# =====================================================

print("\nEvaluating best model on validation dataset...")

validation_results = trainer.evaluate()

print("\nValidation results:")

for key, value in validation_results.items():
    print(f"{key}: {value}")


with open(
    MODEL_OUTPUT_DIR / "validation_metrics.json",
    "w"
) as file:

    json.dump(
        validation_results,
        file,
        indent=4
    )


# =====================================================
# 15. GPU MEMORY REPORT
# =====================================================

peak_memory = (
    torch.cuda.max_memory_allocated() / (1024 ** 3)
)

print(
    "\nPeak GPU memory used:",
    round(peak_memory, 2),
    "GB"
)


# =====================================================
# 16. COMPLETION
# =====================================================

print("\n" + "=" * 60)
print("BIOBERT V2 FINE-TUNING COMPLETED!")
print("=" * 60)

print("Model saved at:", MODEL_OUTPUT_DIR)
print("Test dataset has NOT been evaluated.")

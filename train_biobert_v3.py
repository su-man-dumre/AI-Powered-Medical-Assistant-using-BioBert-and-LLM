
"""
MedExplainAI - BioBERT V3 fine-tuning

Run from the project root:
    python train_biobert_v3.py

Dataset:
    dataset/final_v2/upgraded_dataset_clean.csv

The script:
- Initializes from the local BioBERT V2 checkpoint.
- Replaces the old classification head with a 273-class head.
- Uses the supplied train/val/test splits.
- Uses sample_weight in the training loss.
- Validates dataset labels and split integrity.
- Detects duplicate symptom descriptions across splits.
- Selects the best checkpoint using validation macro F1.
- Evaluates the test split once after model selection.
- Saves V3 separately; it never overwrites V2.
"""

from pathlib import Path
import json
import math
import random

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
)


# ==================================================
# 1. PATHS AND CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "final_v2"
    / "upgraded_dataset_clean.csv"
)

V2_MODEL_DIR = (
    PROJECT_ROOT
    / "saved_models"
    / "biobert_disease_classifier_v2"
)

V3_MODEL_DIR = (
    PROJECT_ROOT
    / "saved_models"
    / "biobert_disease_classifier_v3"
)

MAX_LENGTH = 256

TRAIN_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 16

GRAD_ACCUMULATION_STEPS = 2

EPOCHS = 5

LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10

EARLY_STOPPING_PATIENCE = 2

RANDOM_SEED = 42

NUM_WORKERS = 0


# ==================================================
# 2. REPRODUCIBILITY AND DEVICE
# ==================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(RANDOM_SEED)

    # More reproducible CUDA operations.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = DEVICE.type == "cuda"


# ==================================================
# 3. DATA VALIDATION
# ==================================================

def load_and_validate_data():

    if not DATASET_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}\n"
            "Expected upgraded_dataset_clean.csv inside "
            "dataset/final_v2/."
        )

    required = {
        "disease",
        "symptoms",
        "label",
        "source",
        "sample_weight",
        "split",
    }

    df = pd.read_csv(DATASET_PATH)

    if df.empty:
        raise ValueError("Dataset is empty.")

    # Check required columns.
    missing_columns = required - set(df.columns)

    if missing_columns:

        raise ValueError(
            f"Dataset is missing columns: "
            f"{sorted(missing_columns)}"
        )

    # Check missing values.
    if df[list(required)].isna().any().any():

        raise ValueError(
            "Dataset contains missing values in required columns."
        )

    # Normalize and convert columns.
    df["symptoms"] = (
        df["symptoms"].astype(str).str.strip()
    )

    df["disease"] = (
        df["disease"].astype(str).str.strip()
    )

    df["label"] = pd.to_numeric(
        df["label"],
        errors="raise",
    ).astype(int)

    df["sample_weight"] = pd.to_numeric(
        df["sample_weight"],
        errors="raise",
    ).astype(float)

    df["split"] = (
        df["split"].astype(str).str.strip().str.lower()
    )

    # Validate symptoms.
    if (df["symptoms"].str.len() == 0).any():

        raise ValueError(
            "Dataset contains empty symptom descriptions."
        )

    if (df["disease"].str.len() == 0).any():

        raise ValueError(
            "Dataset contains empty disease names."
        )

    # Validate sample weights.
    if (
        not np.isfinite(df["sample_weight"]).all()
        or (df["sample_weight"] <= 0).any()
    ):

        raise ValueError(
            "sample_weight values must be finite "
            "and greater than zero."
        )

    # Validate split names.
    expected_splits = {"train", "val", "test"}

    actual_splits = set(df["split"].unique())

    if actual_splits != expected_splits:

        raise ValueError(
            f"Expected exactly train/val/test splits; "
            f"found {sorted(actual_splits)}"
        )

    # --------------------------------------------------
    # Validate label-to-disease relationship.
    # --------------------------------------------------

    if df.groupby("label")["disease"].nunique().max() != 1:

        raise ValueError(
            "A numeric label maps to multiple disease names."
        )

    if df.groupby("disease")["label"].nunique().max() != 1:

        raise ValueError(
            "A disease name maps to multiple numeric labels."
        )

    # Validate continuous label IDs.
    labels = sorted(df["label"].unique().tolist())

    expected_labels = list(range(len(labels)))

    if labels != expected_labels:

        raise ValueError(
            "Label IDs must be continuous from 0 to "
            "num_labels - 1. "
            f"Found {labels[0]}..{labels[-1]} "
            f"with {len(labels)} labels."
        )

    # --------------------------------------------------
    # Normalize symptom descriptions.
    # --------------------------------------------------

    symptom_key = (
        df["symptoms"]
        .str.lower()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    # --------------------------------------------------
    # Check conflicting symptom labels.
    # --------------------------------------------------

    conflict_counts = (
        df.assign(_symptom_key=symptom_key)
        .groupby("_symptom_key")["label"]
        .nunique()
    )

    conflicts = conflict_counts[conflict_counts > 1]

    if not conflicts.empty:

        raise ValueError(
            f"Found {len(conflicts)} symptom descriptions "
            "with conflicting labels. "
            "Clean these before training."
        )

    # --------------------------------------------------
    # Check identical symptoms across dataset splits.
    # --------------------------------------------------

    split_counts = (
        df.assign(_symptom_key=symptom_key)
        .groupby("_symptom_key")["split"]
        .nunique()
    )

    leaked_symptoms = split_counts[split_counts > 1]

    if not leaked_symptoms.empty:

        raise ValueError(
            f"Found {len(leaked_symptoms)} identical symptom "
            "descriptions across multiple dataset splits. "
            "Review the dataset split assignment before training."
        )

    # --------------------------------------------------
    # Check every class exists in every split.
    # --------------------------------------------------

    for split in ("train", "val", "test"):

        present = set(
            df.loc[df["split"] == split, "label"].unique()
        )

        absent = sorted(set(labels) - present)

        if absent:

            raise ValueError(
                f"{split} split is missing "
                f"{len(absent)} disease classes. "
                f"Missing labels: {absent[:20]}"
            )

    # --------------------------------------------------
    # Create label-to-disease mapping.
    # --------------------------------------------------

    label_to_disease = (
        df[["label", "disease"]]
        .drop_duplicates()
        .sort_values("label")
        .set_index("label")["disease"]
        .to_dict()
    )

    print("\nDataset validation passed.")

    print(f"Total rows: {len(df):,}")

    print(f"Number of classes: {len(labels)}")

    print("\nSplit sizes:")

    print(
        df["split"]
        .value_counts()
        .reindex(["train", "val", "test"])
        .to_string()
    )

    print(
        f"\nSample weight range: "
        f"{df['sample_weight'].min():.3f} "
        f"to {df['sample_weight'].max():.3f}"
    )

    return df, label_to_disease


# ==================================================
# 4. PYTORCH DATASET
# ==================================================

class SymptomDataset(Dataset):

    def __init__(self, frame):

        self.texts = frame["symptoms"].tolist()

        self.labels = (
            frame["label"].astype(int).tolist()
        )

        self.weights = (
            frame["sample_weight"].astype(float).tolist()
        )

    def __len__(self):

        return len(self.texts)

    def __getitem__(self, index):

        return (
            self.texts[index],
            self.labels[index],
            self.weights[index],
        )


def make_collate_fn(tokenizer):

    def collate(batch):

        texts, labels, weights = zip(*batch)

        encoded = tokenizer(
            list(texts),
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt",
        )

        encoded["labels"] = torch.tensor(
            labels,
            dtype=torch.long,
        )

        encoded["sample_weights"] = torch.tensor(
            weights,
            dtype=torch.float32,
        )

        return encoded

    return collate


# ==================================================
# 5. EVALUATION
# ==================================================

def evaluate(model, loader, num_classes, description):

    model.eval()

    all_labels = []
    all_predictions = []

    total_loss = 0.0
    total_examples = 0

    loss_fn = torch.nn.CrossEntropyLoss(
        reduction="none"
    )

    with torch.inference_mode():

        for batch in loader:

            labels = batch.pop("labels").to(DEVICE)

            # Evaluation uses ordinary unweighted loss.
            batch.pop("sample_weights")

            inputs = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=USE_AMP,
            ):

                outputs = model(**inputs)

                per_example_loss = loss_fn(
                    outputs.logits,
                    labels,
                )

                loss = per_example_loss.mean()

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size

            total_examples += batch_size

            predictions = torch.argmax(
                outputs.logits,
                dim=-1,
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    precision, recall, macro_f1, _ = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            labels=list(range(num_classes)),
            average="macro",
            zero_division=0,
        )
    )

    metrics = {

        "loss": total_loss / max(total_examples, 1),

        "accuracy": accuracy,

        "macro_precision": precision,

        "macro_recall": recall,

        "macro_f1": macro_f1,
    }

    print(
        f"{description} | "
        f"loss={metrics['loss']:.4f} | "
        f"accuracy={accuracy:.4f} | "
        f"macro_precision={precision:.4f} | "
        f"macro_recall={recall:.4f} | "
        f"macro_f1={macro_f1:.4f}"
    )

    return metrics, all_labels, all_predictions


# ==================================================
# 6. TRAINING
# ==================================================

def main():

    # --------------------------------------------------
    # Check model directories.
    # --------------------------------------------------

    if not V2_MODEL_DIR.exists():

        raise FileNotFoundError(
            f"V2 model directory not found: {V2_MODEL_DIR}"
        )

    # Never overwrite an existing V3 checkpoint.
    if V3_MODEL_DIR.exists():

        raise FileExistsError(
            f"Output directory already exists: {V3_MODEL_DIR}\n"
            "Rename or back up that directory before "
            "running another training job."
        )

    # --------------------------------------------------
    # Load and validate dataset.
    # --------------------------------------------------

    df, label_to_disease = load_and_validate_data()

    num_labels = len(label_to_disease)

    id2label = {
        int(k): str(v)
        for k, v in label_to_disease.items()
    }

    label2id = {
        name: label_id
        for label_id, name in id2label.items()
    }

    train_df = (
        df[df["split"] == "train"]
        .reset_index(drop=True)
    )

    val_df = (
        df[df["split"] == "val"]
        .reset_index(drop=True)
    )

    test_df = (
        df[df["split"] == "test"]
        .reset_index(drop=True)
    )

    # --------------------------------------------------
    # Device information.
    # --------------------------------------------------

    print(f"\nDevice: {DEVICE}")

    if DEVICE.type == "cuda":

        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

        print(
            "GPU memory: "
            f"{torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB"
        )

    print(f"Mixed precision: {USE_AMP}")

    # --------------------------------------------------
    # Load tokenizer from V2.
    # --------------------------------------------------

    print("\nLoading tokenizer from V2...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(V2_MODEL_DIR),
        local_files_only=True,
    )

    # --------------------------------------------------
    # Initialize V3 model from V2.
    # --------------------------------------------------

    print(
        "\nLoading V2 encoder and initializing "
        "a new classification head..."
    )

    config = AutoConfig.from_pretrained(
        str(V2_MODEL_DIR),
        local_files_only=True,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        problem_type="single_label_classification",
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(V2_MODEL_DIR),
        config=config,
        local_files_only=True,
        ignore_mismatched_sizes=True,
    )

    model.to(DEVICE)

    print(
        f"\nModel ready: {num_labels} output classes. "
        "The old V2 classification head is replaced; "
        "the encoder weights are reused."
    )

    # --------------------------------------------------
    # Create DataLoaders.
    # --------------------------------------------------

    collate_fn = make_collate_fn(tokenizer)

    train_loader = DataLoader(
        SymptomDataset(train_df),
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        SymptomDataset(val_df),
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        collate_fn=collate_fn,
    )

    test_loader = DataLoader(
        SymptomDataset(test_df),
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        collate_fn=collate_fn,
    )

    # --------------------------------------------------
    # Optimizer.
    # --------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # --------------------------------------------------
    # Learning rate scheduler.
    # --------------------------------------------------

    steps_per_epoch = math.ceil(
        len(train_loader) / GRAD_ACCUMULATION_STEPS
    )

    total_training_steps = steps_per_epoch * EPOCHS

    warmup_steps = int(
        total_training_steps * WARMUP_RATIO
    )

    def lr_lambda(current_step):

        if current_step < warmup_steps:

            return (
                float(current_step)
                / max(1, warmup_steps)
            )

        remaining = total_training_steps - current_step

        return max(
            0.0,
            float(remaining)
            / max(1, total_training_steps - warmup_steps),
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda,
    )

    # --------------------------------------------------
    # Mixed precision and loss.
    # --------------------------------------------------

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP,
    )

    loss_fn = torch.nn.CrossEntropyLoss(
        reduction="none"
    )

    # --------------------------------------------------
    # Training state.
    # --------------------------------------------------

    best_val_f1 = -1.0

    epochs_without_improvement = 0

    history = []

    print("\nStarting fine-tuning...\n")

    # ==================================================
    # EPOCH LOOP
    # ==================================================

    for epoch in range(1, EPOCHS + 1):

        model.train()

        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0

        seen_examples = 0

        # --------------------------------------------------
        # Batch loop.
        # --------------------------------------------------

        for step, batch in enumerate(
            train_loader,
            start=1,
        ):

            labels = batch.pop("labels").to(DEVICE)

            sample_weights = (
                batch.pop("sample_weights").to(DEVICE)
            )

            inputs = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            # ----------------------------------------------
            # Forward pass.
            # ----------------------------------------------

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=USE_AMP,
            ):

                outputs = model(**inputs)

                per_example_loss = loss_fn(
                    outputs.logits,
                    labels,
                )

                # Sample-weighted training loss.
                loss = (
                    (per_example_loss * sample_weights).sum()
                    / sample_weights.sum()
                )

                # ------------------------------------------
                # Correct gradient accumulation.
                # Handles incomplete final accumulation group.
                # ------------------------------------------

                current_accumulation_steps = min(
                    GRAD_ACCUMULATION_STEPS,
                    len(train_loader)
                    - (
                        (step - 1)
                        // GRAD_ACCUMULATION_STEPS
                    ) * GRAD_ACCUMULATION_STEPS,
                )

                scaled_loss = (
                    loss / current_accumulation_steps
                )

            # ----------------------------------------------
            # Backward pass.
            # ----------------------------------------------

            scaler.scale(scaled_loss).backward()

            # ----------------------------------------------
            # Optimizer update.
            # ----------------------------------------------

            if (
                step % GRAD_ACCUMULATION_STEPS == 0
                or step == len(train_loader)
            ):

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                scaler.step(optimizer)

                scaler.update()

                scheduler.step()

                optimizer.zero_grad(set_to_none=True)

            # ----------------------------------------------
            # Track training loss.
            # ----------------------------------------------

            batch_size = labels.size(0)

            running_loss += loss.item() * batch_size

            seen_examples += batch_size

            if step % 500 == 0:

                print(
                    f"Epoch {epoch}/{EPOCHS} | "
                    f"Batch {step}/{len(train_loader)} | "
                    f"weighted_loss="
                    f"{running_loss / max(seen_examples, 1):.4f}"
                )

        # ==================================================
        # END OF EPOCH
        # ==================================================

        train_loss = (
            running_loss / max(seen_examples, 1)
        )

        print(
            f"\nEpoch {epoch} training weighted loss: "
            f"{train_loss:.4f}"
        )

        # --------------------------------------------------
        # Validation.
        # --------------------------------------------------

        val_metrics, _, _ = evaluate(
            model,
            val_loader,
            num_labels,
            f"Validation epoch {epoch}",
        )

        history.append({

            "epoch": epoch,

            "train_weighted_loss": train_loss,

            **{
                f"val_{k}": v
                for k, v in val_metrics.items()
            },

        })

        # --------------------------------------------------
        # Save best checkpoint.
        # --------------------------------------------------

        if val_metrics["macro_f1"] > best_val_f1:

            best_val_f1 = val_metrics["macro_f1"]

            epochs_without_improvement = 0

            V3_MODEL_DIR.mkdir(
                parents=True,
                exist_ok=True,
            )

            model.save_pretrained(
                V3_MODEL_DIR,
                safe_serialization=True,
            )

            tokenizer.save_pretrained(
                V3_MODEL_DIR
            )

            mapping_df = pd.DataFrame({

                "label": list(range(num_labels)),

                "disease": [
                    id2label[i]
                    for i in range(num_labels)
                ],

            })

            mapping_df.to_csv(
                V3_MODEL_DIR / "label_mapping.csv",
                index=False,
            )

            with open(
                V3_MODEL_DIR / "training_history.json",
                "w",
                encoding="utf-8",
            ) as f:

                json.dump(
                    history,
                    f,
                    indent=2,
                )

            print(
                "Saved new best V3 checkpoint. "
                f"Validation macro F1: {best_val_f1:.4f}"
            )

        else:

            epochs_without_improvement += 1

            print(
                "No validation macro-F1 improvement "
                f"({epochs_without_improvement}/"
                f"{EARLY_STOPPING_PATIENCE})."
            )

        # --------------------------------------------------
        # Early stopping.
        # --------------------------------------------------

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):

            print("Early stopping triggered.")

            break

        print()

    # ==================================================
    # FINAL TEST EVALUATION
    # ==================================================

    if not V3_MODEL_DIR.exists():

        raise RuntimeError(
            "Training finished without saving "
            "a best V3 checkpoint."
        )

    print(
        "\nLoading best V3 checkpoint "
        "for final test evaluation..."
    )

    best_model = (
        AutoModelForSequenceClassification.from_pretrained(
            str(V3_MODEL_DIR),
            local_files_only=True,
        ).to(DEVICE)
    )

    # Test set is evaluated only after model selection.
    test_metrics, y_true, y_pred = evaluate(
        best_model,
        test_loader,
        num_labels,
        "FINAL TEST",
    )

    # --------------------------------------------------
    # Classification report.
    # --------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(num_labels)),
        target_names=[
            id2label[i]
            for i in range(num_labels)
        ],
        zero_division=0,
        output_dict=True,
    )

    with open(
        V3_MODEL_DIR / "test_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            test_metrics,
            f,
            indent=2,
        )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        V3_MODEL_DIR / "classification_report.csv"
    )

    # --------------------------------------------------
    # Final results.
    # --------------------------------------------------

    print("\nTraining complete.")

    print(f"Best V3 model: {V3_MODEL_DIR}")

    print("\nFinal test metrics:")

    for key, value in test_metrics.items():

        print(f"  {key}: {value:.4f}")


# ==================================================
# ENTRY POINT
# ==================================================

if __name__ == "__main__":

    main()

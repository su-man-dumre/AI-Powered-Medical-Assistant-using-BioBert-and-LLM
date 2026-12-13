
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

# Project root: D:\majorproject
PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_VERSION = "V3"

MODEL_DIR = (
    PROJECT_ROOT
    / "saved_models"
    / "biobert_disease_classifier_v3"
)

LABEL_MAPPING_PATH = MODEL_DIR / "label_mapping.csv"

MAX_LENGTH = 256
TOP_K = 5


# --------------------------------------------------
# DEVICE CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# BIOBERT SERVICE
# --------------------------------------------------

class BioBERTService:

    def __init__(self):

        print(f"Loading BioBERT {MODEL_VERSION} model...")

        if not MODEL_DIR.exists():
            raise FileNotFoundError(
                f"Model directory not found: {MODEL_DIR}"
            )

        if not LABEL_MAPPING_PATH.exists():
            raise FileNotFoundError(
                f"Label mapping not found: {LABEL_MAPPING_PATH}"
            )

        # Load tokenizer locally
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_DIR),
            local_files_only=True
        )

        # Load trained classification model locally
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(MODEL_DIR),
            local_files_only=True
        )

        # Load authoritative label mapping
        mapping_df = pd.read_csv(LABEL_MAPPING_PATH)

        required_columns = {"label", "disease"}

        if not required_columns.issubset(mapping_df.columns):
            raise ValueError(
                "label_mapping.csv must contain label and disease columns."
            )

        if mapping_df["label"].duplicated().any():
            raise ValueError(
                "Duplicate label IDs found in label mapping."
            )

        if mapping_df["disease"].isna().any():
            raise ValueError(
                "Missing disease names found in label mapping."
            )

        self.label_mapping = {
            int(row["label"]): str(row["disease"])
            for _, row in mapping_df.iterrows()
        }

        # Validate model output dimensions
        num_model_labels = self.model.config.num_labels

        if len(self.label_mapping) != num_model_labels:
            raise ValueError(
                f"Label mapping contains {len(self.label_mapping)} labels, "
                f"but model expects {num_model_labels}."
            )

        # Validate continuous label IDs
        expected_ids = set(range(num_model_labels))

        if set(self.label_mapping.keys()) != expected_ids:
            raise ValueError(
                "Label IDs must be continuous from 0 to num_labels - 1."
            )

        # Move model to GPU or CPU
        self.model.to(DEVICE)
        self.model.eval()

        print(
            f"BioBERT {MODEL_VERSION} loaded successfully on {DEVICE}."
        )

        print(
            f"Number of disease classes: {num_model_labels}"
        )

    # --------------------------------------------------
    # PREDICTION
    # --------------------------------------------------

    def predict(self, symptoms: str, top_k: int = TOP_K):

        if not isinstance(symptoms, str) or not symptoms.strip():
            raise ValueError(
                "Please provide a valid symptom description."
            )

        if not isinstance(top_k, int) or not (
            1 <= top_k <= len(self.label_mapping)
        ):
            raise ValueError("Invalid top_k value.")

        # Tokenize symptom description
        inputs = self.tokenizer(
            symptoms.strip(),
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        # Move inputs to model device
        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        # Run inference
        with torch.inference_mode():

            outputs = self.model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=-1
            )

            scores, indices = torch.topk(
                probabilities,
                k=top_k,
                dim=-1
            )

        # Prepare API-friendly predictions
        predictions = []

        for label_id, score in zip(
            indices[0].cpu().tolist(),
            scores[0].cpu().tolist()
        ):

            predictions.append({
                "label_id": label_id,
                "disease": self.label_mapping[label_id],
                "score": round(float(score), 6)
            })

        return predictions

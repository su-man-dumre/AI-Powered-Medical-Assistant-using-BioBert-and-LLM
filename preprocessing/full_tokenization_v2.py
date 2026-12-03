
from pathlib import Path
import pandas as pd
from datasets import Dataset
from transformers import BertTokenizer

# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

SPLIT_DIR = BASE_DIR / "dataset" / "splits_v2"
MAPPING_PATH = BASE_DIR / "dataset" / "final_v2" / "label_mapping.csv"
OUTPUT_DIR = BASE_DIR / "dataset" / "tokenized_v2"

MODEL_NAME = "dmis-lab/biobert-base-cased-v1.1"

MAX_LENGTH = 256
BATCH_SIZE = 1000

# Protect existing V2 tokenized data
if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise FileExistsError(
        f"Output directory is not empty: {OUTPUT_DIR}\n"
        "Choose a new output directory or inspect existing files first."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. LOAD AND VALIDATE LABEL MAPPING
# =====================================================

print("\nLoading V2 label mapping...")

if not MAPPING_PATH.exists():
    raise FileNotFoundError(MAPPING_PATH)

label_df = pd.read_csv(MAPPING_PATH)

required_mapping_columns = {"label", "disease"}

if not required_mapping_columns.issubset(label_df.columns):
    raise ValueError("Label mapping must contain label and disease.")

label_df["label"] = label_df["label"].astype(int)

if label_df["disease"].duplicated().any():
    raise ValueError("Duplicate disease names in label mapping.")

if sorted(label_df["label"].tolist()) != list(range(len(label_df))):
    raise ValueError("Labels must be consecutive integers starting from 0.")

disease_to_label = dict(
    zip(label_df["disease"], label_df["label"])
)

NUM_LABELS = len(label_df)

print("Number of disease classes:", NUM_LABELS)


# =====================================================
# 3. LOAD BIOBERT TOKENIZER
# =====================================================

print("\nLoading BioBERT tokenizer...")

tokenizer = BertTokenizer.from_pretrained(
    MODEL_NAME,
    do_lower_case=False
)

print("Tokenizer loaded successfully!")


# =====================================================
# 4. TOKENIZATION FUNCTION
# =====================================================

def tokenize_batch(batch):
    return tokenizer(
        batch["symptoms"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False
    )


# =====================================================
# 5. PROCESS V2 DATA SPLITS
# =====================================================

datasets_to_process = {
    "train": SPLIT_DIR / "train.csv",
    "validation": SPLIT_DIR / "validation.csv",
    "test": SPLIT_DIR / "test.csv"
}

for split_name, file_path in datasets_to_process.items():

    print(f"\nProcessing {split_name} dataset...")

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    df = pd.read_csv(file_path)

    required_columns = {"disease", "symptoms", "label"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"{split_name} must contain disease, symptoms and label."
        )

    if df.empty:
        raise ValueError(f"{split_name} dataset is empty.")

    if df[list(required_columns)].isna().any().any():
        raise ValueError(f"Missing values found in {split_name}.")

    df["disease"] = df["disease"].astype(str).str.strip()
    df["symptoms"] = df["symptoms"].astype(str)
    df["label"] = df["label"].astype(int)

    # Verify disease-to-label consistency
    expected_labels = df["disease"].map(disease_to_label)

    if expected_labels.isna().any():
        raise ValueError(
            f"Unknown disease found in {split_name}."
        )

    if not (expected_labels.astype(int) == df["label"]).all():
        raise ValueError(
            f"Disease-label mismatch found in {split_name}."
        )

    if df["label"].min() < 0 or df["label"].max() >= NUM_LABELS:
        raise ValueError(f"Invalid labels in {split_name}.")

    print("Samples:", len(df))
    print("Disease classes:", df["disease"].nunique())

    # Convert to Hugging Face Dataset
    dataset = Dataset.from_pandas(
        df[["symptoms", "label"]],
        preserve_index=False
    )

    # Tokenize
    tokenized_dataset = dataset.map(
        tokenize_batch,
        batched=True,
        batch_size=BATCH_SIZE,
        remove_columns=["symptoms"],
        desc=f"Tokenizing {split_name}"
    )

    # Save independently
    save_path = OUTPUT_DIR / split_name

    if save_path.exists():
        raise FileExistsError(save_path)

    tokenized_dataset.save_to_disk(str(save_path))

    print("Tokenization completed!")
    print("Samples:", len(tokenized_dataset))
    print("Columns:", tokenized_dataset.column_names)
    print(
        "First sample token count:",
        len(tokenized_dataset[0]["input_ids"])
    )
    print("Saved to:", save_path)


# =====================================================
# 6. FINAL VERIFICATION
# =====================================================

print("\n" + "=" * 55)
print("V2 TOKENIZATION COMPLETED SUCCESSFULLY!")
print("=" * 55)

for split_name in datasets_to_process:

    save_path = OUTPUT_DIR / split_name

    if not save_path.exists():
        raise RuntimeError(f"Missing tokenized split: {split_name}")

    print(f"{split_name}: Verified")

print("Number of disease classes:", NUM_LABELS)
print("Maximum sequence length:", MAX_LENGTH)
print("Output directory:", OUTPUT_DIR)

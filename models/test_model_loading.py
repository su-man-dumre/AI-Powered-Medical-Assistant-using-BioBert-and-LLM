
import torch
from transformers import (
    BertConfig,
    BertForSequenceClassification
)

MODEL_NAME = "dmis-lab/biobert-base-cased-v1.1"

NUM_LABELS = 270

config = BertConfig.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS
)

model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    config=config
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model.to(device)

print("BioBERT loaded successfully!")
print("Disease classes:", model.config.num_labels)
print("Device:", next(model.parameters()).device)
print("Parameters:", sum(p.numel() for p in model.parameters()))

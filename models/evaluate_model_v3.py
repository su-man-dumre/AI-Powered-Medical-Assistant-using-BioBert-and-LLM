"""
Phase 1 check of the BioBERT models. Run from the project root:

    python models/evaluate_model_v3.py

It changes no model or data. It writes its results to
evaluation_results/model_evaluation_v3/.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "final_v2" / "upgraded_dataset_clean.csv"
V2_SPLITS = ROOT / "dataset" / "splits_v2"
MODELS = {
    "V2": ROOT / "saved_models" / "biobert_disease_classifier_v2",
    "V3": ROOT / "saved_models" / "biobert_disease_classifier_v3",
}
SERVICES = ROOT / "backend" / "disease_api" / "services"
OUTPUT = ROOT / "evaluation_results" / "model_evaluation_v3"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
MAX_LENGTH = 256
APP_SAMPLE = 1000


def normalize(series):
    return (series.astype(str).str.lower().str.strip()
            .str.replace(r"\s+", " ", regex=True))


def load_model(name):
    folder = MODELS[name]
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True
    ).to(DEVICE).eval()
    mapping = pd.read_csv(folder / "label_mapping.csv")
    names = dict(zip(mapping["label"].astype(int), mapping["disease"].astype(str)))

    # weights, tokenizer and label mapping must agree
    checks = {
        "output classes = mapping rows": model.config.num_labels == len(mapping),
        "label ids are 0..n-1": sorted(names) == list(range(len(names))),
        "no duplicate disease names": mapping["disease"].is_unique,
        "tokenizer fits model": len(tokenizer) <= model.config.vocab_size,
    }
    config_names = {int(k): str(v) for k, v in model.config.id2label.items()}
    if not config_names[0].startswith("LABEL_"):
        checks["config names = mapping names"] = config_names == names

    print(f"\n{name}: {model.config.num_labels} classes")
    for check, passed in checks.items():
        print(f"  [{'OK' if passed else 'FAIL'}] {check}")
    if not all(checks.values()):
        sys.exit(f"{name} files do not match. Stop and send this output.")

    return tokenizer, model, names


def predict(tokenizer, model, texts):
    """Return top-5 label ids and their softmax scores for every text."""
    ids, scores = [], []
    with torch.inference_mode():
        for start in range(0, len(texts), BATCH_SIZE):
            batch = tokenizer(
                texts[start:start + BATCH_SIZE], truncation=True,
                max_length=MAX_LENGTH, padding=True, return_tensors="pt"
            ).to(DEVICE)
            probabilities = torch.softmax(model(**batch).logits.float(), dim=-1)
            top = torch.topk(probabilities, k=min(5, probabilities.shape[1]))
            ids.append(top.indices.cpu().numpy())
            scores.append(top.values.cpu().numpy())
    return np.vstack(ids), np.vstack(scores)


def calibration_error(confidence, correct, bins=10):
    """Average gap between the model score and how often it is right."""
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(sum(
        (index == b).mean() * abs(correct[index == b].mean() - confidence[index == b].mean())
        for b in range(bins) if (index == b).any()
    ))


def measure(true_names, ids, scores, names):
    predicted = np.array([[names[i] for i in row] for row in ids])
    truth = np.array(true_names)
    correct = predicted[:, 0] == truth
    classes = sorted(set(truth))
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted[:, 0], labels=classes, average="macro", zero_division=0
    )
    return {
        "rows": len(truth),
        "classes_in_rows": len(classes),
        "accuracy": float(accuracy_score(truth, predicted[:, 0])),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "top5_accuracy": float((predicted == truth[:, None]).any(axis=1).mean()),
        "mean_top1_score": float(scores[:, 0].mean()),
        "calibration_error": calibration_error(scores[:, 0], correct.astype(float)),
    }


def show(title, metrics):
    print(f"\n{title}")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, SERVICES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = {}

    data = pd.read_csv(DATA)
    data["split"] = data["split"].str.strip().str.lower()
    data["key"] = normalize(data["symptoms"])
    test = data[data["split"] == "test"].reset_index(drop=True)

    models = {name: load_model(name) for name in MODELS}
    v2_names = set(models["V2"][2].values())
    v3_names = set(models["V3"][2].values())

    print("\nDiseases only in V3:", sorted(v3_names - v2_names))
    print("Diseases only in V2:", sorted(v2_names - v3_names))
    pairs = data[["label", "disease"]].drop_duplicates()
    mapping_matches = dict(zip(pairs["label"], pairs["disease"])) == models["V3"][2]
    print("Dataset labels match the V3 mapping:", mapping_matches)

    # ---- leakage: V3 started from V2's weights
    seen_by_v2 = set()
    for file in ("train.csv", "validation.csv"):
        seen_by_v2 |= set(normalize(pd.read_csv(V2_SPLITS / file)["symptoms"]))
    seen_by_v3 = set(data.loc[data["split"] != "test", "key"])
    leaked_v2 = test["key"].isin(seen_by_v2).to_numpy()
    leaked_v3 = test["key"].isin(seen_by_v3).to_numpy()
    report["leakage"] = {
        "test_rows": len(test),
        "test_rows_seen_by_v2_training": int(leaked_v2.sum()),
        "test_rows_in_v3_train_or_val": int(leaked_v3.sum()),
    }
    show("Leakage (exact text matches)", report["leakage"])

    clean = ~(leaked_v2 | leaked_v3)
    shared = test["disease"].isin(v2_names & v3_names).to_numpy()

    for name, (tokenizer, model, names) in models.items():
        print(f"\nRunning {name} on {len(test)} test rows...")
        ids, scores = predict(tokenizer, model, test["symptoms"].tolist())
        subsets = {"unseen_shared_diseases": clean & shared}
        if name == "V3":
            subsets["all_test"] = np.ones(len(test), dtype=bool)
            subsets["unseen_all_diseases"] = clean
        for subset, mask in subsets.items():
            key = f"{name}_{subset}"
            report[key] = measure(test["disease"][mask].tolist(), ids[mask], scores[mask], names)
            show(key, report[key])

    # ---- does the running app give the same top-5 as this script?
    tokenizer, model, names = models["V3"]
    sample = test.sample(min(20, len(test)), random_state=42)["symptoms"].tolist()
    service = load_module("biobert_service").BioBERTService()
    ids, scores = predict(tokenizer, model, sample)
    same = 0
    valid = True
    for row, text in enumerate(sample):
        result = service.predict(text, top_k=5)
        same += [p["label_id"] for p in result] == ids[row].tolist()
        values = [p["score"] for p in result]
        valid &= values == sorted(values, reverse=True) and 0 <= sum(values) <= 1.0001
    report["app_check"] = {
        "same_top5": f"{same}/{len(sample)}",
        "scores_valid": bool(valid),
    }
    show("App service check", report["app_check"])

    # ---- accuracy with the input the app really sends to BioBERT
    nlp = load_module("nlp_service").NLPService()
    part = test.sample(min(APP_SAMPLE, len(test)), random_state=42)
    texts, truth = [], []
    for _, row in part.iterrows():
        found = nlp.extract_symptoms(row["symptoms"]).get("symptoms", [])
        words = dict.fromkeys(
            item["symptom"] for item in found if item.get("status") == "present"
        )
        if words:
            texts.append(" ".join(words))
            truth.append(row["disease"])
    report["app_input"] = {
        "sampled_rows": len(part),
        "rows_with_no_recognized_symptom": len(part) - len(texts),
    }
    if texts:
        ids, scores = predict(tokenizer, model, texts)
        report["app_input"].update(measure(truth, ids, scores, names))
    show("V3 with app-style input (extracted phrases only)", report["app_input"])

    path = OUTPUT / "phase1_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
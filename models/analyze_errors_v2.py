
"""
BioBERT Disease Classifier V2 — Error Analysis

Analyzes existing test predictions and evaluation results.
Does NOT train or modify the model or datasets.

Input:
    evaluation_results/model_evaluation_v2/
        test_metrics.json
        per_disease_classification_report.csv
        confusion_matrix.csv
        test_predictions.csv

    dataset/splits_v2/train.csv

Output:
    evaluation_results/error_analysis_v2/
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = (
    BASE_DIR / "evaluation_results" / "model_evaluation_v2"
)

TRAIN_PATH = BASE_DIR / "dataset" / "splits_v2" / "train.csv"

OUTPUT_DIR = (
    BASE_DIR / "evaluation_results" / "error_analysis_v2"
)


# ============================================================
# 2. LOAD EXISTING RESULTS
# ============================================================

def load_data():

    required_files = {
        "predictions": EVALUATION_DIR / "test_predictions.csv",
        "confusion_matrix": EVALUATION_DIR / "confusion_matrix.csv",
        "metrics": EVALUATION_DIR / "test_metrics.json",
        "classification_report": (
            EVALUATION_DIR / "per_disease_classification_report.csv"
        ),
    }

    for name, path in required_files.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {name} file: {path}"
            )

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_PATH}"
        )

    predictions = pd.read_csv(required_files["predictions"])
    confusion = pd.read_csv(
        required_files["confusion_matrix"],
        index_col=0
    )
    metrics = json.loads(
        required_files["metrics"].read_text(encoding="utf-8")
    )
    classification_report = pd.read_csv(
        required_files["classification_report"],
        index_col=0
    )
    train = pd.read_csv(
        TRAIN_PATH,
        usecols=["label"]
    )

    return predictions, confusion, metrics, classification_report, train


# ============================================================
# 3. VALIDATE AND PREPARE DATA
# ============================================================

def prepare_data(predictions, confusion, classification_report, train):

    required_columns = {
        "true_label",
        "predicted_label",
        "true_disease",
        "predicted_disease",
        "confidence",
        "correct",
    }

    missing = required_columns - set(predictions.columns)
    if missing:
        raise ValueError(
            f"Missing prediction columns: {sorted(missing)}"
        )

    # Work on copies so this function does not unexpectedly mutate inputs.
    predictions = predictions.copy()
    confusion = confusion.copy()
    train = train.copy()

    # Convert numeric prediction fields.
    predictions["true_label"] = pd.to_numeric(
        predictions["true_label"], errors="raise"
    ).astype(int)

    predictions["predicted_label"] = pd.to_numeric(
        predictions["predicted_label"], errors="raise"
    ).astype(int)

    predictions["confidence"] = pd.to_numeric(
        predictions["confidence"], errors="coerce"
    )

    if predictions["confidence"].isna().any():
        raise ValueError("The confidence column contains missing or invalid values.")

    if not predictions["confidence"].between(0, 1).all():
        raise ValueError("Confidence values must be between 0 and 1.")

    # Normalize disease names before building the class mapping.
    for column in ["true_disease", "predicted_disease"]:
        predictions[column] = predictions[column].astype(str).str.strip()

        if predictions[column].isna().any() or (predictions[column] == "").any():
            raise ValueError(f"Empty disease names found in {column}.")

    # Normalize correctness values from CSV.
    normalized_correct = (
        predictions["correct"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "1": True,
            "yes": True,
            "false": False,
            "0": False,
            "no": False,
        })
    )

    if normalized_correct.isna().any():
        raise ValueError(
            "Could not interpret some values in the 'correct' column."
        )

    predictions["correct"] = normalized_correct.astype(bool)

    # Confirm the correctness flag agrees with the numeric labels.
    calculated_correct = (
        predictions["true_label"] == predictions["predicted_label"]
    )

    if not calculated_correct.equals(predictions["correct"]):
        mismatch_count = int(
            (calculated_correct != predictions["correct"]).sum()
        )
        raise ValueError(
            f"The 'correct' column disagrees with true_label and "
            f"predicted_label in {mismatch_count} rows."
        )

    # Build numeric label -> disease name mapping.
    # Every class should occur as a true label in the held-out test set.
    label_to_disease = {}

    for _, row in predictions.iterrows():
        mappings = [
            (int(row["true_label"]), row["true_disease"]),
            (int(row["predicted_label"]), row["predicted_disease"]),
        ]

        for label, disease in mappings:
            if label in label_to_disease:
                if label_to_disease[label] != disease:
                    raise ValueError(
                        f"Inconsistent disease mapping for label {label}: "
                        f"{label_to_disease[label]!r} vs {disease!r}"
                    )
            else:
                label_to_disease[label] = disease

    labels = sorted(label_to_disease)

    if len(labels) != 270:
        raise ValueError(
            f"Expected 270 disease classes, found {len(labels)}."
        )

    if labels != list(range(270)):
        raise ValueError(
            "Numeric class labels must be continuous from 0 to 269. "
            f"Found range {labels[:5]} ... {labels[-5:]}."
        )

    disease_names = [label_to_disease[label] for label in labels]

    if len(set(disease_names)) != len(disease_names):
        raise ValueError("Duplicate disease names found in the prediction mapping.")

    # The confusion matrix CSV uses disease names, NOT numeric class IDs.
    confusion.index = confusion.index.astype(str).str.strip()
    confusion.columns = confusion.columns.astype(str).str.strip()

    confusion = confusion.apply(pd.to_numeric, errors="raise")

    if confusion.shape != (270, 270):
        raise ValueError(
            f"Expected a 270x270 confusion matrix, got {confusion.shape}."
        )

    if confusion.index.has_duplicates:
        raise ValueError("Duplicate row labels in confusion matrix.")

    if confusion.columns.has_duplicates:
        raise ValueError("Duplicate column labels in confusion matrix.")

    missing_rows = set(disease_names) - set(confusion.index)
    missing_columns = set(disease_names) - set(confusion.columns)

    if missing_rows or missing_columns:
        raise ValueError(
            "Confusion matrix disease names do not match prediction disease names. "
            f"Missing rows: {sorted(missing_rows)[:10]}; "
            f"missing columns: {sorted(missing_columns)[:10]}"
        )

    # Critical alignment: reorder disease-name rows/columns into numeric
    # class-ID order so matrix[i, j] corresponds to labels[i], labels[j].
    confusion = confusion.loc[disease_names, disease_names]

    if confusion.isna().any().any():
        raise ValueError("Confusion matrix contains missing values.")

    matrix_values = confusion.to_numpy(dtype=np.int64)

    if (matrix_values < 0).any():
        raise ValueError("Confusion matrix contains negative counts.")

    if int(matrix_values.sum()) != len(predictions):
        raise ValueError(
            "Confusion matrix total does not match prediction count: "
            f"{int(matrix_values.sum())} vs {len(predictions)}."
        )

    # Verify row totals (actual classes) and column totals (predicted classes)
    # against the original test-prediction records.
    true_counts = (
        predictions["true_label"].value_counts().reindex(labels, fill_value=0)
    )
    predicted_counts = (
        predictions["predicted_label"].value_counts().reindex(labels, fill_value=0)
    )

    if not np.array_equal(matrix_values.sum(axis=1), true_counts.to_numpy()):
        raise ValueError(
            "Confusion matrix row totals do not match true-label counts."
        )

    if not np.array_equal(matrix_values.sum(axis=0), predicted_counts.to_numpy()):
        raise ValueError(
            "Confusion matrix column totals do not match predicted-label counts."
        )

    matrix_correct = int(np.trace(matrix_values))
    prediction_correct = int(predictions["correct"].sum())

    if matrix_correct != prediction_correct:
        raise ValueError(
            "Confusion matrix diagonal does not match the number of correct "
            f"predictions: {matrix_correct} vs {prediction_correct}."
        )

    # Load training examples per numeric class.
    train["label"] = pd.to_numeric(train["label"], errors="raise").astype(int)

    train_counts = (
        train["label"]
        .value_counts()
        .reindex(labels, fill_value=0)
        .sort_index()
        .to_dict()
    )

    if len(train_counts) != 270:
        raise ValueError("Training class-frequency mapping is incomplete.")

    return confusion, label_to_disease, train_counts


# ============================================================
# 4. CLASS-WISE PERFORMANCE ANALYSIS
# ============================================================

def analyze_classes(confusion, label_to_disease, train_counts):

    matrix = confusion.to_numpy(dtype=np.int64)

    rows = []
    labels = sorted(label_to_disease.keys())

    for index, label in enumerate(labels):

        true_positive = int(matrix[index, index])

        actual_count = int(matrix[index, :].sum())
        predicted_count = int(matrix[:, index].sum())

        false_negative = actual_count - true_positive
        false_positive = predicted_count - true_positive

        precision = (
            true_positive / predicted_count
            if predicted_count else 0.0
        )

        recall = (
            true_positive / actual_count
            if actual_count else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        errors = false_negative
        error_rate = (
            errors / actual_count
            if actual_count else 0.0
        )

        rows.append({
            "label": label,
            "disease": label_to_disease[label],
            "train_support": int(train_counts.get(label, 0)),
            "test_support": actual_count,
            "predicted_count": predicted_count,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "errors": errors,
            "error_rate": error_rate,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
        })

    return pd.DataFrame(rows)


# ============================================================
# 5. MOST CONFUSED DISEASE PAIRS
# ============================================================

def analyze_confused_pairs(confusion, label_to_disease):

    matrix = confusion.to_numpy(dtype=np.int64)
    labels = sorted(label_to_disease.keys())

    pairs = []

    for i in range(len(labels)):

        for j in range(i + 1, len(labels)):

            a_to_b = int(matrix[i, j])
            b_to_a = int(matrix[j, i])

            total = a_to_b + b_to_a

            if total == 0:
                continue

            pairs.append({
                "disease_1": label_to_disease[labels[i]],
                "disease_2": label_to_disease[labels[j]],
                "label_1": labels[i],
                "label_2": labels[j],
                "disease_1_predicted_as_disease_2": a_to_b,
                "disease_2_predicted_as_disease_1": b_to_a,
                "total_confusions": total,
            })

    result = pd.DataFrame(pairs)

    if not result.empty:
        result = result.sort_values(
            "total_confusions",
            ascending=False
        ).reset_index(drop=True)

    return result


# ============================================================
# 6. PERFORMANCE BY TRAINING FREQUENCY
# ============================================================

def analyze_frequency(class_results):

    results = class_results.copy()

    bins = [0, 50, 100, 200, 500, float("inf")]

    names = [
        "0-49",
        "50-99",
        "100-199",
        "200-499",
        "500+",
    ]

    results["frequency_group"] = pd.cut(
        results["train_support"],
        bins=bins,
        labels=names,
        right=False
    )

    grouped = (
        results.groupby("frequency_group", observed=False)
        .agg(
            disease_count=("disease", "count"),
            total_test_support=("test_support", "sum"),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_f1=("f1_score", "mean"),
            mean_error_rate=("error_rate", "mean"),
        )
        .reset_index()
    )

    return results, grouped


# ============================================================
# 7. VISUALIZATIONS
# ============================================================

def create_charts(class_results, confused_pairs, frequency_results):

    # Chart 1: 20 lowest F1 scores.
    weakest = (
        class_results.sort_values("f1_score")
        .head(20)
        .sort_values("f1_score")
    )

    plt.figure(figsize=(12, 9))
    plt.barh(weakest["disease"], weakest["f1_score"])
    plt.xlabel("F1 Score")
    plt.title("20 Lowest-Performing Diseases — BioBERT V2")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "lowest_20_f1.png", dpi=200)
    plt.close()

    # Chart 2: 20 most confused disease pairs.
    if not confused_pairs.empty:

        top_pairs = confused_pairs.head(20).copy()

        top_pairs["pair"] = (
            top_pairs["disease_1"]
            + " ↔ "
            + top_pairs["disease_2"]
        )

        top_pairs = top_pairs.sort_values("total_confusions")

        plt.figure(figsize=(13, 9))
        plt.barh(
            top_pairs["pair"],
            top_pairs["total_confusions"]
        )
        plt.xlabel("Number of Confusions")
        plt.title("20 Most Confused Disease Pairs — BioBERT V2")
        plt.tight_layout()
        plt.savefig(
            OUTPUT_DIR / "top_20_confused_pairs.png",
            dpi=200
        )
        plt.close()

    # Chart 3: Average F1 by training frequency.
    valid = frequency_results.dropna(
        subset=["mean_f1"]
    )

    if not valid.empty:

        plt.figure(figsize=(10, 6))
        plt.bar(
            valid["frequency_group"].astype(str),
            valid["mean_f1"]
        )
        plt.xlabel("Training Examples per Disease")
        plt.ylabel("Mean Disease-Level F1")
        plt.title("Performance by Training Data Frequency")
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.savefig(
            OUTPUT_DIR / "f1_by_training_frequency.png",
            dpi=200
        )
        plt.close()


# ============================================================
# 8. OVERALL CONFIDENCE ANALYSIS
# ============================================================

def analyze_confidence(predictions):

    correct = predictions[predictions["correct"] == True]
    incorrect = predictions[predictions["correct"] == False]

    return {
        "mean_confidence_correct": (
            float(correct["confidence"].mean())
            if not correct.empty else None
        ),
        "mean_confidence_incorrect": (
            float(incorrect["confidence"].mean())
            if not incorrect.empty else None
        ),
        "correct_prediction_count": int(len(correct)),
        "incorrect_prediction_count": int(len(incorrect)),
    }


# ============================================================
# 9. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 75)
    print("BIOBERT V2 — TEST ERROR ANALYSIS")
    print("=" * 75)

    try:

        predictions, confusion, metrics, report, train = load_data()

        confusion, label_to_disease, train_counts = prepare_data(
            predictions,
            confusion,
            report,
            train
        )

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        print("\nLoaded evaluation files successfully.")
        print(f"Test predictions: {len(predictions):,}")
        print(f"Disease classes: {len(label_to_disease)}")

        # Class-wise analysis.
        class_results = analyze_classes(
            confusion,
            label_to_disease,
            train_counts
        )

        # Confused pairs.
        confused_pairs = analyze_confused_pairs(
            confusion,
            label_to_disease
        )

        # Frequency analysis.
        frequency_results, frequency_summary = analyze_frequency(
            class_results
        )

        # Confidence analysis.
        confidence_summary = analyze_confidence(predictions)

        # Save reports.
        class_results.to_csv(
            OUTPUT_DIR / "class_wise_error_analysis.csv",
            index=False
        )

        confused_pairs.to_csv(
            OUTPUT_DIR / "most_confused_disease_pairs.csv",
            index=False
        )

        frequency_summary.to_csv(
            OUTPUT_DIR / "performance_by_training_frequency.csv",
            index=False
        )

        with open(
            OUTPUT_DIR / "error_analysis_summary.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump({
                "test_metrics": metrics,
                "confidence_analysis": confidence_summary,
                "total_diseases": len(class_results),
                "total_test_predictions": len(predictions),
                "total_confused_pairs": len(confused_pairs),
            }, file, indent=4)

        # Generate charts.
        create_charts(
            class_results,
            confused_pairs,
            frequency_summary
        )

        # Terminal summary.
        print("\n" + "=" * 75)
        print("1. OVERALL TEST PERFORMANCE")
        print("=" * 75)

        for key, value in metrics.items():
            print(f"{key}: {value}")

        print("\n" + "=" * 75)
        print("2. 20 LOWEST-PERFORMING DISEASES")
        print("=" * 75)

        print(
            class_results.sort_values("f1_score")[
                ["disease", "train_support", "test_support",
                 "precision", "recall", "f1_score", "errors"]
            ].head(20).to_string(index=False)
        )

        print("\n" + "=" * 75)
        print("3. 20 MOST CONFUSED DISEASE PAIRS")
        print("=" * 75)

        if confused_pairs.empty:
            print("No off-diagonal confusions found.")
        else:
            print(
                confused_pairs.head(20).to_string(index=False)
            )

        print("\n" + "=" * 75)
        print("4. PERFORMANCE BY TRAINING FREQUENCY")
        print("=" * 75)

        print(frequency_summary.to_string(index=False))

        print("\n" + "=" * 75)
        print("5. CONFIDENCE ANALYSIS")
        print("=" * 75)

        for key, value in confidence_summary.items():
            print(f"{key}: {value}")

        print("\n" + "=" * 75)
        print("ERROR ANALYSIS COMPLETED SUCCESSFULLY")
        print("=" * 75)

        print(f"\nResults saved to:\n{OUTPUT_DIR}")

    except Exception as error:

        print("\nERROR DURING ERROR ANALYSIS")
        print(str(error))
        raise


if __name__ == "__main__":
    main()

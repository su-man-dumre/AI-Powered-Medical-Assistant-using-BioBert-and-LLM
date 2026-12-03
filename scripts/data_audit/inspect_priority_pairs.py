
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FILE = (
    ROOT
    / "evaluation_results"
    / "near_duplicate_audit"
    / "full_cross_label_near_duplicates_v2.csv"
)

df = pd.read_csv(FILE)

pairs = [
    ("Threatened Pregnancy", "Vaginal Cyst"),
    (
        "Idiopathic Excessive Menstruation",
        "Idiopathic Painful Menstruation"
    ),
    ("Bladder Disorder", "Cystitis")
]

for disease_1, disease_2 in pairs:

    print("\n" + "=" * 100)
    print(f"{disease_1} <--> {disease_2}")

    mask = (
        (df["disease_1"] == disease_1)
        & (df["disease_2"] == disease_2)
    ) | (
        (df["disease_1"] == disease_2)
        & (df["disease_2"] == disease_1)
    )

    subset = df[mask].sort_values(
        "similarity",
        ascending=False
    )

    print("Candidate pairs:", len(subset))

    for _, row in subset.head(10).iterrows():

        print("\nSimilarity:", round(row["similarity"], 6))
        print("Disease 1:", row["disease_1"])
        print("Symptoms 1:", row["symptom_1"])
        print("Disease 2:", row["disease_2"])
        print("Symptoms 2:", row["symptom_2"])

        print("-" * 80)

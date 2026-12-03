
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

final = pd.read_csv(
    ROOT / "dataset/cleaned/final_symptoms_clean.csv"
)

s2d = pd.read_csv(
    ROOT / "dataset/cleaned/symptom2disease_clean.csv"
)

datasets = {
    "Final Symptoms": final,
    "Symptom2Disease": s2d
}

pairs = [
    ("Threatened Pregnancy", "Vaginal Cyst"),
    (
        "Idiopathic Excessive Menstruation",
        "Idiopathic Painful Menstruation"
    ),
    ("Bladder Disorder", "Cystitis")
]

for disease_1, disease_2 in pairs:

    print("\n" + "=" * 90)
    print(f"{disease_1} <--> {disease_2}")

    for source_name, source_df in datasets.items():

        subset = source_df[
            source_df["disease"].isin(
                [disease_1, disease_2]
            )
        ]

        print(f"\nSOURCE: {source_name}")

        for disease in [disease_1, disease_2]:

            records = subset[
                subset["disease"] == disease
            ]

            print(f"\n{disease}: {len(records)} records")

            for symptom in records["symptoms"].head(3):
                print("-", symptom)

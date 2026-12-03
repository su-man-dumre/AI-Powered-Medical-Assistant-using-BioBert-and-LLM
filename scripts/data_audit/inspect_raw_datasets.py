
import os
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATASETS = [
    ROOT / "dataset" / "raw" / "final_symptoms_to_disease.csv",
    ROOT / "dataset" / "raw" / "medcorpus_disease.csv",
    ROOT / "dataset" / "raw" / "Symptom2Disease.csv",
]

print("\n========== RAW DATASET INSPECTION ==========")

for path in files:
    print("\n" + "=" * 65)
    print("FILE:", path)

    if not os.path.exists(path):
        print("File not found!")
        continue

    try:
        df = pd.read_csv(path)

        print("Shape:", df.shape)
        print("Columns:", df.columns.tolist())
        print("\nFirst 5 records:")
        print(df.head().to_string(index=False))

        print("\nMissing values:")
        print(df.isnull().sum().to_string())

    except Exception as e:
        print("Error:", e)

print("\nInspection completed.")

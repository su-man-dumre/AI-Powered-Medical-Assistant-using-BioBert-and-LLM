
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FILES = {
    "Final Symptoms": ROOT / "dataset/cleaned/final_symptoms_clean.csv",
    "Symptom2Disease": ROOT / "dataset/cleaned/symptom2disease_clean.csv",
}

for name, path in FILES.items():
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    df = pd.read_csv(path)

    print("File:", path)
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nSample records:")
    print(df.head(3).to_string(index=False))

    if {"disease", "symptoms"}.issubset(df.columns):
        print("\nUnique diseases:", df["disease"].nunique())
        print("Unique symptoms:", df["symptoms"].nunique())


import pandas as pd

PATH = r"D:\majorproject\dataset\final_v2\upgraded_dataset_clean.csv"

df = pd.read_csv(PATH)

diseases = [
    "Spontaneous Abortion",
    "Threatened Pregnancy",
    "Vaginal Cyst"
]

for disease in diseases:
    print("\n" + "=" * 80)
    print("DISEASE:", disease)
    print("=" * 80)

    subset = df[df["disease"] == disease]

    print("Total samples:", len(subset))

    if len(subset) == 0:
        print("No samples found.")
        continue

    print(
        subset[["disease", "symptoms", "source", "split"]]
        .sample(n=min(10, len(subset)), random_state=42)
        .to_string(index=False)
    )

"""How are 'cough' and 'sore throat' spread across diseases in training data?

Run from D:\\majorproject:  python check_covid_bias.py
"""
import pandas as pd

PATH = "dataset/splits_v2/train.csv"
SYMPTOMS = ["cough", "sore throat"]

df = pd.read_csv(PATH)
print("Columns:", list(df.columns))


def pick(names):
    for name in names:
        for column in df.columns:
            if column.lower() == name:
                return column
    raise SystemExit("Column not found. Send me the Columns line above.")


text_col = pick(["symptoms", "text", "symptom_text", "symptom", "input"])
label_col = pick(["disease", "disease_name", "label_name", "label", "diseases"])

text = df[text_col].fillna("").str.lower()
has = {s: text.str.contains(rf"\b{s}\b", regex=True) for s in SYMPTOMS}
both = has["cough"] & has["sore throat"]

print(f"\nRows: {len(df)}   with both symptoms: {both.sum()}")

for name, mask in [*has.items(), ("both", both)]:
    print(f"\nTop diseases among rows containing: {name}")
    share = df.loc[mask, label_col].value_counts(normalize=True).head(8)
    print((share * 100).round(1).to_string())

covid = df[label_col].astype(str).str.contains("covid", case=False)
rows = text[covid]

print(f"\nCovid rows: {len(rows)}   unique texts: {rows.nunique()}")
print(f"Average rows per disease: {len(df) / df[label_col].nunique():.0f}")

for symptom in SYMPTOMS:
    if len(rows):
        print(f"Covid rows with {symptom}: {has[symptom][covid].mean():.1%}")

print("\nSample Covid rows:")
for value in rows.sample(min(5, len(rows)), random_state=1):
    print("-", value[:200])
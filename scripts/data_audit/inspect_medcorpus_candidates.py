
import pandas as pd
import re

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FILE = ROOT / "dataset" / "raw" / "medcorpus_disease.csv"

df = pd.read_csv(FILE).fillna("")

def classify_input(text):
    s = str(text).strip().lower()

    if "patient:" in s:
        return "Patient format"

    if s == "diagnose disease from symptoms:":
        return "Empty generic prompt"

    if s.startswith("diagnose disease from symptoms:"):
        return "Generic prompt with symptoms"

    if "the following are the symptoms of" in s:
        return "Disease embedded in input"

    return "Other format"


def classify_target(text):
    s = str(text).strip().lower()

    if re.match(r"you may have\b", s):
        return "You may have [disease]"

    if "symptoms listed indicates" in s:
        return "Symptoms listed indicates"

    if s.startswith("disease:"):
        return "Structured medical report"

    return "Other target format"


df["input_format"] = df["input_text"].apply(classify_input)
df["target_format"] = df["target_text"].apply(classify_target)

print("\n========== INPUT / TARGET CROSS-TAB ==========")
print(pd.crosstab(df["input_format"], df["target_format"]))

# Inspect generic symptom-prompt records
generic = df[df["input_format"] == "Generic prompt with symptoms"]

print("\n========== GENERIC PROMPT WITH SYMPTOMS ==========")
print("Total:", len(generic))
print("\nTarget distribution:")
print(generic["target_format"].value_counts())

for _, row in generic.sample(
    min(20, len(generic)), random_state=42
).iterrows():
    symptoms = re.sub(
        r"(?i)^diagnose disease from symptoms:\s*",
        "",
        str(row["input_text"])
    )

    print("\nINPUT SYMPTOMS:", symptoms[:500])
    print("TARGET:", str(row["target_text"])[:500])

# Inspect records that did not match known formats
other = df[df["input_format"] == "Other format"]

print("\n========== OTHER INPUT FORMATS ==========")
print("Total:", len(other))

for _, row in other.sample(
    min(25, len(other)), random_state=42
).iterrows():
    print("\nINPUT:", str(row["input_text"])[:500])
    print("TARGET:", str(row["target_text"])[:500])

print("\nInspection completed. No dataset files were modified.")

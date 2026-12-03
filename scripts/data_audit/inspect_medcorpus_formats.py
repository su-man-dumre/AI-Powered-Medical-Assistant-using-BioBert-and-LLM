
import re
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PATH = ROOT / "dataset" / "raw" / "medcorpus_disease.csv"

df = pd.read_csv(PATH)

# --------------------------------------------------
# 1. Categorize input prompt formats
# --------------------------------------------------

def classify_input(text):
    text = str(text).lower()

    if "patient:" in text:
        return "Patient format"

    if "the following are the symptoms of" in text:
        return "Disease embedded in input"

    if text.strip() == "diagnose disease from symptoms:":
        return "Empty generic prompt"

    if text.startswith("diagnose disease from symptoms:"):
        return "Generic prompt with symptoms"

    return "Other format"


df["input_format"] = df["input_text"].apply(classify_input)

print("\n========== INPUT FORMAT DISTRIBUTION ==========")
print(df["input_format"].value_counts().to_string())

# --------------------------------------------------
# 2. Inspect representative examples
# --------------------------------------------------

print("\n========== INPUT FORMAT EXAMPLES ==========")

for category in df["input_format"].unique():
    print("\nFORMAT:", category)

    samples = df[df["input_format"] == category].head(3)

    for _, row in samples.iterrows():
        print("\nINPUT:")
        print(str(row["input_text"])[:700])

        print("TARGET:")
        print(str(row["target_text"])[:300])

# --------------------------------------------------
# 3. Inspect target answer patterns
# --------------------------------------------------

def classify_target(text):
    text = str(text).strip().lower()

    if text.startswith("you may have"):
        return "You may have [disease]"

    if text.startswith("the symptoms listed indicates"):
        return "Symptoms listed indicates"

    if text.startswith("the symptoms listed indicate"):
        return "Symptoms listed indicate"

    if text.startswith("disease:"):
        return "Structured medical report"

    return "Other target format"


df["target_format"] = df["target_text"].apply(classify_target)

print("\n========== TARGET FORMAT DISTRIBUTION ==========")
print(df["target_format"].value_counts().to_string())

# --------------------------------------------------
# 4. Find empty or generic input records
# --------------------------------------------------

generic = df[
    df["input_text"].astype(str).str.strip().str.lower()
    == "diagnose disease from symptoms:"
]

print("\n========== EMPTY GENERIC PROMPTS ==========")
print("Count:", len(generic))

print("\nExamples:")
print(
    generic[["input_text", "target_text"]]
    .head(5)
    .to_string(index=False)
)

# --------------------------------------------------
# 5. Inspect possible patient symptom extraction
# --------------------------------------------------

patient_rows = df[
    df["input_text"].astype(str).str.contains(
        "Patient:", case=False, na=False
    )
]

print("\n========== PATIENT FORMAT INSPECTION ==========")
print("Patient-format records:", len(patient_rows))

for _, row in patient_rows.head(5).iterrows():
    text = str(row["input_text"])

    match = re.search(
        r"Patient:\s*(.*)",
        text,
        flags=re.IGNORECASE | re.DOTALL
    )

    print("\nExtracted patient text:")
    print(match.group(1)[:500] if match else "Not found")

    print("Target:", str(row["target_text"])[:200])

print("\nMedCorpus format inspection completed.")

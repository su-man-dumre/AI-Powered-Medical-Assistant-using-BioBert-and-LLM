import re


# ==================================================
# MEDICAL SYNONYMS
# ==================================================

MEDICAL_SYNONYMS = {

    "high blood pressure": [
        "hypertension",
        "elevated blood pressure",
        "systemic arterial blood pressure",
    ],

    "hypertension": [
        "high blood pressure",
        "elevated blood pressure",
    ],

    "diabetes": [
        "diabetes mellitus",
        "high blood sugar",
        "blood glucose disorder",
    ],

    "type 2 diabetes": [
        "type 2 diabetes mellitus",
        "high blood sugar",
    ],

    "heart attack": [
        "myocardial infarction",
        "coronary event",
    ],

    "stroke": [
        "cerebrovascular accident",
        "brain blood vessel event",
    ],

    "kidney failure": [
        "renal failure",
        "kidney disease",
    ],

    "low blood sugar": [
        "hypoglycemia",
        "low blood glucose",
    ],

    "high blood sugar": [
        "hyperglycemia",
        "elevated blood glucose",
    ],

    "a1c": [
        "hemoglobin a1c",
        "glycated hemoglobin",
        "average blood sugar",
    ],

    "vaccine": [
        "vaccination",
        "immunization",
        "vaccine-induced immunity",
    ],

    "vaccines": [
        "vaccination",
        "immunization",
        "vaccine-induced immunity",
    ],

    "heart failure": [
        "cardiac failure",
        "weakened heart function",
    ],
}


# ==================================================
# QUESTION INTENT KEYWORDS
# ==================================================

INTENT_KEYWORDS = {

    "symptoms": [
        "symptom",
        "symptoms",
        "sign",
        "signs",
        "warning signs",
        "manifestations",
        "how does it feel",
    ],

    "complications": [
        "complications",
        "health problems",
        "consequences",
        "effects",
        "risks",
        "damage",
        "what can it cause",
    ],

    "causes": [
    "causes",
    "cause",
    "caused",
    "caused by",
    "causing",
    "why does",
    "why do",
    "risk factors",
    "what causes",
    "transmitted",
    "transmission",
    "spread",
    "spreads",
],

    "diagnosis": [
    "diagnosis",
    "diagnosed",
    "diagnose",
    "detect",
    "detected",
    "testing",
    "test",
    "tests",
    "screening",
    "check",
    "checks",
    "checking",
    "measure",
    "measures",
    "measuring",
    "measured",
],

    "treatment": [
        "treatment",
        "treatments",
        "treat",
        "treated",
        "treating",
        "medication",
        "medicines",
        "therapy",
        "therapies",
        "management",
        "cure",
        "how to manage",
        "how to treat",
        "available for",
    ],

    "prevention": [
        "prevention",
        "prevent",
        "preventing",
        "prevented",
        "avoid",
        "lower the risk",
        "reduce the risk",
    ],
}


# ==================================================
# INTENT EXPANSIONS
# ==================================================

INTENT_EXPANSIONS = {

    "symptoms": [
        "clinical symptoms",
        "signs and symptoms",
        "warning signs",
        "common manifestations",
    ],

    "complications": [
        "long-term complications",
        "health complications",
        "organ damage",
        "associated health conditions",
    ],

    "causes": [
        "underlying causes",
        "risk factors",
        "contributing factors",
    ],

    "diagnosis": [
        "diagnostic tests",
        "clinical evaluation",
        "diagnostic criteria",
    ],

    "treatment": [
        "medical treatment",
        "treatment options",
        "medications",
        "therapeutic approaches",
        "disease management",
    ],

   "prevention": [
    "prevention",
    "prevent",
    "prevents",
    "prevented",
    "preventing",
    "avoid",
    "lower the risk",
    "reduce the risk",
],
}


# ==================================================
# PHRASE MATCHING
# ==================================================

def contains_phrase(text, phrase):

    pattern = r"\b" + re.escape(phrase) + r"\b"

    return re.search(
        pattern,
        text,
        flags=re.IGNORECASE
    ) is not None


# ==================================================
# DETECT QUESTION INTENT
# ==================================================

def detect_question_intent(query):

    normalized_query = query.lower()

    detected_intents = []

    for intent, keywords in INTENT_KEYWORDS.items():

        for keyword in keywords:

            if contains_phrase(normalized_query, keyword):

                if intent not in detected_intents:
                    detected_intents.append(intent)

                break

    return detected_intents


# ==================================================
# MEDICAL QUERY EXPANSION
# ==================================================

def expand_medical_query(query):

    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    query = query.strip()

    if not query:
        return ""

    normalized_query = query.lower()

    expansions = []

    # Avoid confusing pulmonary hypertension
    # with ordinary systemic hypertension.

    is_pulmonary_hypertension = contains_phrase(
        normalized_query,
        "pulmonary hypertension"
    )

    # --------------------------------------------------
    # MEDICAL SYNONYM EXPANSION
    # --------------------------------------------------

    for medical_term, synonyms in MEDICAL_SYNONYMS.items():

        if (
            medical_term == "hypertension"
            and is_pulmonary_hypertension
        ):
            continue

        if contains_phrase(normalized_query, medical_term):

            for synonym in synonyms:

                if (
                    not contains_phrase(normalized_query, synonym)
                    and synonym not in expansions
                ):
                    expansions.append(synonym)

    # --------------------------------------------------
    # QUESTION INTENT EXPANSION
    # --------------------------------------------------

    detected_intents = detect_question_intent(query)

    for intent in detected_intents:

        for expansion in INTENT_EXPANSIONS[intent]:

            if (
                not contains_phrase(normalized_query, expansion)
                and expansion not in expansions
            ):
                expansions.append(expansion)

    # --------------------------------------------------
    # FINAL QUERY
    # --------------------------------------------------

    if not expansions:
        return query

    return query + " " + " ".join(expansions)


# ==================================================
# TESTING
# ==================================================

if __name__ == "__main__":

    test_queries = [

        "What are the common symptoms and complications of hypertension?",

        "What is pulmonary hypertension?",

        "What health complications can occur due to uncontrolled high blood pressure?",

        "What causes diabetes?",

        "What is an A1C test?",

        "How do vaccines work?",

        "How is high blood pressure diagnosed?",

        "What treatments are available for heart failure?",

        "How can I prevent high blood pressure?",

        "What causes a heart attack?",
    ]

    print("=" * 75)
    print("MEDICAL QUERY EXPANSION TEST")
    print("=" * 75)

    for index, question in enumerate(test_queries, start=1):

        expanded = expand_medical_query(question)

        intents = detect_question_intent(question)

        print(f"\nTest {index}")
        print("-" * 75)

        print("Original:", question)
        print("Detected intents:", intents)
        print("Expanded:", expanded)

    print("\n" + "=" * 75)
    print("TESTING COMPLETED")
    print("=" * 75)
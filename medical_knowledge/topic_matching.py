
"""Disease-specificity and intent-section matching (pure Python, no models)."""

import re

# Different wordings of one concept are rewritten to a single form.
CANONICAL_PHRASES = {
    "high blood pressure": "hypertension",
    "diabetes mellitus": "diabetes",
    "diabetic": "diabetes",
    "chronic obstructive pulmonary disease": "copd",
    "myocardial infarction": "heart attack",
    "cerebrovascular accident": "stroke",
    "renal failure": "kidney failure",
    "low blood sugar": "hypoglycemia",
    "low blood glucose": "hypoglycemia",
    "high blood sugar": "hyperglycemia",
    "hemoglobin a1c": "a1c",
    "type ii": "type 2",
    "type i": "type 1",
    "vaccines": "vaccine",
    "vaccination": "vaccine",
    "immunization": "vaccine",
}

# Words that are never part of a disease name.
FILLER_WORDS = set("""
a about after am an and any are as at be been before between by can common
could difference different do does doing due during explain for from get gets
getting give had has have having health how i if in into is it its living main
major may me might my of often on one or our people person problem problems
related should someone some tell that the their them there these this to
uncontrolled us usually versus vs was we what when where which who why will
with without work works would you your occur occurs lead leads know need
available options option happens happen
""".split())

INTENT_WORDS = set("""
symptom symptoms sign signs warning feel feels complication complications
consequences effects damage cause causes caused risk risks factor factors
diagnosis diagnose diagnosed detect detected test tests testing screening
treatment treatments treat treated treating medication medications medicine
medicines therapy therapies management manage cure prevention prevent
prevented preventing preventive avoid lower reduce increase increased increasing
""".split())

# Extra words that narrow a disease to a form of the SAME disease.
SUBTYPE_WORDS = set("""
type 1 2 gestational juvenile secondary primary chronic acute childhood
children pregnancy pregnant older adults women men
""".split())

# Qualifiers that turn the name into a DIFFERENT disease.
DISTINCT_QUALIFIERS = {"pulmonary", "portal", "intracranial", "ocular"}

# Text that shows a chunk actually answers the question type.
ANSWER_CUES = {
    "symptoms": [
        r"symptoms (of [\w\s]{1,40})?(are|include|may include|can include)",
        r"what are the (signs and )?symptoms", r"signs and symptoms",
        r"(usually|often) (has|have|causes?) no (warning signs or )?symptoms",
        r"(may|might|can) (have|feel|notice|experience)", r"symptoms such as",
        r"warning signs",
    ],
    "causes": [
        r"what causes", r"causes? (of|include)", r"(is|are) caused by",
        r"happens when", r"develops? (when|because)", r"risk factors?",
        r"more likely to (get|develop|have)",
    ],
    "complications": [
        r"complications?", r"(can|may) (lead to|cause|damage)",
        r"raises? (your |the )?risk (of|for)", r"damage to",
    ],
    "diagnosis": [
        r"diagnos(ed|is|e)", r"tests? (to|that|for|can|may)",
        r"blood tests?", r"screening", r"(check|measure)s? (your|for)",
        r"the only way to (know|find out)",
    ],
    "treatment": [
        r"treatments? (for|of|include|may|can|depends)", r"(is|are) treated",
        r"how to treat", r"medicines?", r"medications?", r"therapy", r"surgery",
    ],
    "prevention": [
        r"prevent(ed|ing|ion|s)?", r"(lower|reduce)s? (your |the )?risk",
        r"healthy (lifestyle|diet|weight|eating)",
    ],
}

# Words in an article TITLE that announce what the article is about.
TITLE_INTENT_CUES = {
    "symptoms": r"symptoms|warning signs",
    "causes": r"causes|risk factors",
    "complications": r"complications",
    "diagnosis": r"diagnosis|tests?|testing|screening",
    "treatment": r"treatments?|medicines?|how to treat",
   "prevention": r"prevent\w*|vaccines?|immunization|immunisation",
}


def normalize(text):
    """Normalize phrases and common English plural forms."""
    text = " ".join(re.findall(r"[a-z0-9]+", text.lower()))

    # Normalize known medical phrases first.
    for phrase in sorted(CANONICAL_PHRASES, key=len, reverse=True):
        text = re.sub(
            rf"\b{phrase}\b",
            CANONICAL_PHRASES[phrase],
            text
        )

    # Do not accidentally change singular medical terms ending in 's'.
    singular_s_exceptions = {
        "diabetes", "herpes", "measles", "mumps", "rabies",
        "series", "species", "news"
    }

    # Normalize common English plurals.
    normalized_words = []

    for word in text.split():
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"

        elif (
            len(word) > 3
            and word.endswith("s")
            and not word.endswith(("ss", "us", "is"))
            and word not in singular_s_exceptions
        ):
            word = word[:-1]

        normalized_words.append(word)

    return " ".join(normalized_words)


def topic_terms(text):
    """The disease/concept words left after removing question wording."""
    return {
        word for word in normalize(text).split()
        if word not in FILLER_WORDS and word not in INTENT_WORDS
    }


def topic_relevance(query, title, document=""):
    """How specifically an article matches the disease asked about (0 to 1)."""
    asked = topic_terms(query)

    if not asked:
        return 0.0

    found = topic_terms(title)

    if found == asked:
        return 1.0                      # same disease

    if (found ^ asked) & DISTINCT_QUALIFIERS:
        return 0.1 if found & asked else 0.0

    if found and asked < found:         # article is narrower than the question
        if found - asked <= SUBTYPE_WORDS:
            return 0.5                  # subtype: "diabetes type 1"
        return 0.25                     # related: "diabetes and kidney disease"

    if found and found < asked:         # article is broader than the question
        return 0.5 if asked - found <= SUBTYPE_WORDS else 0.25

    words = set(normalize(document).split())

    return 0.15 if asked <= words else 0.0


def intent_score(document, intents):
    """1.0 per intent if the chunk has two or more answer cues, 0.6 for one."""
    if not intents:
        return 0.0

    text = document.lower()
    total = 0.0

    for intent in intents:
        hits = sum(
            bool(re.search(rf"\b{cue}\b", text))
            for cue in ANSWER_CUES.get(intent, [])
        )

        total += 0.0 if hits == 0 else (0.6 if hits == 1 else 1.0)

    return total / len(intents)


def title_mismatch(title, intents):
    """Detect when an article title focuses on a different question intent."""

    title = normalize(title)

    announced = {
        intent
        for intent, cue in TITLE_INTENT_CUES.items()
        if re.search(rf"\b({cue})\b", title)
    }

    return bool(
        intents
        and announced
        and not announced.intersection(intents)
    )


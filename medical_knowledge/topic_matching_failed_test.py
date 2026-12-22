
"""Disease-specificity and intent-section matching."""

import re


# ==================================================
# MEDICAL TERM NORMALIZATION
# ==================================================

CANONICAL_PHRASES = {
    "high blood pressure": "hypertension",
    "diabetes mellitus": "diabetes",
    "diabetic": "diabetes",
    "myocardial infarction": "heart attack",
    "cerebrovascular accident": "stroke",
    "chronic obstructive pulmonary disease": "copd",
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


FILLER_WORDS = set("""coronavirus disease 2019
a about after am an and any are as at be been before between by can common
could difference different do does doing due during explain for from get gets
getting give had has have having health how i if in into is it its living main
major may me might my of often on one or our people person problem problems
related should someone some tell that the their them there these this to
uncontrolled us usually versus vs was we what when where which who why will
with without work works would you your occur occurs lead leads know need
available options option happens happen help used use healthcare professional
professionals lifestyle change changes
""".split())


INTENT_WORDS = set("""reduced
symptom symptoms sign signs warning feel feels complication complications
consequences effects damage cause causes caused causing transmit transmitted
transmission risk risks factor factors diagnosis diagnose diagnosed detect
detected test tests testing screening treatment treatments treat treated
treating medication medications medicine medicines therapy therapies
management manage cure prevention prevent prevented preventing preventive
avoid lower reduce increase increased increasing check checks checking
measure measures measuring
""".split())


SUBTYPE_WORDS = set("""
type 1 2 gestational juvenile secondary primary chronic acute childhood
children pregnancy pregnant older adults women men
""".split())


# These terms identify medically distinct conditions.
DISTINCT_QUALIFIERS = {
    "pulmonary",
    "portal",
    "intracranial",
    "ocular",
}


# ==================================================
# ARTICLE INTENT DETECTION
# ==================================================

TITLE_INTENT_CUES = {
    "symptoms": (
        r"\bsymptoms?\b|\bsigns\b|\bmanifestations\b"
        r"|\bwarning signs\b"
    ),
    "causes": (
        r"\bcauses?\b|\brisk factors?\b|\bwhy\b"
        r"|\btransmission\b"
    ),
    "complications": (
        r"\bcomplications?\b|\beffects\b"
    ),
    "diagnosis": (
        r"\bdiagnos\w*\b|\btests?\b|\btesting\b"
        r"|\bscreening\b|\bhealth tests\b"
    ),
    "treatment": (
        r"\btreatments?\b|\bmedicines?\b|\bmedications?\b"
        r"|\btherapy\b|\btherapies\b"
    ),
    "prevention": (
        r"\bprevent\w*\b|\bavoid\w*\b"
    ),
}


ANSWER_CUES = {
    "symptoms": [
        r"symptoms (of [\w\s]{1,40})?(are|include|may include|can include)",
        r"what are the (signs and )?symptoms",
        r"signs and symptoms",
        r"(usually|often) (has|have|causes?) no (warning signs or )?symptoms",
        r"(may|might|can) (have|feel|notice|experience)",
        r"symptoms such as",
        r"warning signs",
    ],
    "causes": [
        r"what causes",
        r"causes? (of|include)",
        r"(is|are) caused by",
        r"happens when",
        r"develops? (when|because)",
        r"risk factors?",
        r"more likely to (get|develop|have)",
        r"spreads? (when|through|by)",
        r"transmitted (through|by)",
    ],
    "complications": [
        r"complications?",
        r"(can|may) (lead to|cause|damage)",
        r"raises? (your |the )?risk (of|for)",
        r"damage to",
    ],
    "diagnosis": [
        r"diagnos(ed|is|e)",
        r"tests? (to|that|for|can|may)",
        r"blood tests?",
        r"screening",
        r"(check|measure)s? (your|for)",
        r"the only way to (know|find out)",
        r"viral test",
        r"laboratory tests?",
    ],
    "treatment": [
        r"treatments? (for|of|include|may|can|depends)",
        r"(is|are) treated",
        r"how to treat",
        r"medicines?",
        r"medications?",
        r"therapy",
        r"surgery",
    ],
    "prevention": [
        r"prevent(ed|ing|ion|s)?",
        r"(lower|reduce)s? (your |the )?risk",
        r"healthy (lifestyle|diet|weight|eating)",
    ],
}


# ==================================================
# NORMALIZATION
# ==================================================

def normalize(text):
    """Normalize medical phrases and common English plurals."""

    text = " ".join(
        re.findall(r"[a-z0-9]+", str(text).lower())
    )

    for phrase in sorted(
        CANONICAL_PHRASES,
        key=len,
        reverse=True
    ):
        text = re.sub(
            rf"\b{re.escape(phrase)}\b",
            CANONICAL_PHRASES[phrase],
            text,
        )

    singular_s_exceptions = {
        "diabetes", "herpes", "measles", "mumps", "rabies",
        "series", "species", "news",
    }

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


# ==================================================
# TITLE INTENT
# ==================================================

def detect_title_intents(title):
    """Return article purposes explicitly indicated by its title."""

    normalized_title = normalize(title)

    return {
        intent
        for intent, pattern in TITLE_INTENT_CUES.items()
        if re.search(pattern, normalized_title)
    }


# ==================================================
# TOPIC MATCHING
# ==================================================

def topic_terms(text):
    """Extract disease/concept terms, excluding question wording."""

    return {
        word
        for word in normalize(text).split()
        if word not in FILLER_WORDS
        and word not in INTENT_WORDS
    }


def topic_relevance(query, title, document=""):
    """
    Measure disease identity match.

    Exact disease matches receive the highest score.
    Subtypes receive partial relevance.
    Related conditions are not automatically treated
    as the same disease.
    """

    asked = topic_terms(query)
    found = topic_terms(title)

    if not asked or not found:
        return 0.0

    # Prevent confusion between distinct medical conditions.
    if (found ^ asked) & DISTINCT_QUALIFIERS:
        return 0.0

    # Exact disease/topic match.
    if found == asked:
        return 1.0

    # A subtype or narrower article.
    if asked < found:

        difference = found - asked

        if difference <= SUBTYPE_WORDS:
            return 0.5

        # Do not automatically promote related conditions.
        return 0.0

    # A broader article.
    if found < asked:

        difference = asked - found

        if difference <= SUBTYPE_WORDS:
            return 0.5

        return 0.0

    # Content-based partial match.
    document_words = set(
        normalize(document).split()
    )

    if asked <= document_words:
        return 0.15

    return 0.0


# ==================================================
# INTENT MATCHING
# ==================================================

def intent_score(document, intents):
    """Score how strongly document text answers the requested intent."""

    if not intents:
        return 0.0

    text = normalize(document)

    total = 0.0

    for intent in intents:

        patterns = ANSWER_CUES.get(intent, [])

        hits = sum(
            bool(re.search(pattern, text))
            for pattern in patterns
        )

        if hits == 0:
            score = 0.0
        elif hits == 1:
            score = 0.6
        else:
            score = 1.0

        total += score

    return total / len(intents)


# ==================================================
# TITLE MISMATCH
# ==================================================

def title_mismatch(title, intents):
    """Detect titles explicitly focused on another question type."""

    announced = detect_title_intents(title)

    return bool(
        intents
        and announced
        and not announced.intersection(intents)
    )

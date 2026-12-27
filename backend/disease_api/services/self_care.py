"""
Fixed self-care and prevention guidance.

The text is written by hand and does not come from a language model.
It names no medicines. It paraphrases public advice from the NHS, HSE
(Ireland) and nidirect pages on fever, cough, itchy skin, urinary tract
infections, and diarrhoea and vomiting. It has not been reviewed by a
clinician.
"""

GENERAL = {
    "care": [
        "Rest, and notice whether your symptoms change.",
        "Write down when each symptom started, to tell a doctor.",
        "Wash your hands often to avoid spreading infections.",
    ],
    "see_doctor": [
        "Your symptoms get worse, do not improve, or worry you.",
    ],
}

# Each entry: (recognized symptoms, care tips, reasons to see a doctor)
TOPICS = [
    (
        {"fever", "high temperature", "chills"},
        ["Drink enough fluid, unless a doctor has told you to limit it."],
        [
            "The fever lasts more than 3 days.",
            "Your temperature is 40\u00b0C or higher.",
        ],
    ),
    (
        {"cough", "productive cough", "sore throat"},
        ["Cover your mouth and nose when you cough."],
        [
            "The cough lasts more than 3 weeks.",
            "You cough up blood (see a doctor urgently).",
        ],
    ),
    (
        {"itching", "skin rash", "dry skin"},
        [
            "Pat the skin instead of scratching it.",
            "Hold something cool, such as a damp towel, on the itchy area.",
            "Avoid perfumed soaps and lotions.",
        ],
        ["The itching is severe, all over your body, or keeps coming back."],
    ),
    (
        {"painful urination", "frequent urination"},
        [
            "Drink enough fluid, unless a doctor has told you to limit it.",
            "Wipe from front to back after using the toilet.",
        ],
        [
            "You have these urine symptoms for the first time, or you are "
            "pregnant, male, or over 65.",
            "You have a fever, shivering, back pain under the ribs, or blood "
            "in your urine (see a doctor urgently).",
        ],
    ),
    (
        {"diarrhea", "vomiting", "nausea"},
        [
            "Take small, frequent sips of fluid, unless a doctor has told you "
            "to limit it.",
        ],
        [
            "Vomiting lasts more than 2 days, or diarrhoea more than 7 days.",
            "There is blood, or you cannot keep fluid down.",
        ],
    ),
]


def get_self_care(symptoms):
    """Return guidance for the recognized, currently present symptoms."""

    care, see_doctor = [], []

    for names, tips, reasons in TOPICS:
        if names & set(symptoms):
            care += tips
            see_doctor += reasons

    care += GENERAL["care"]
    see_doctor += GENERAL["see_doctor"]

    # Remove repeats while keeping the order.
    return {
        "care": list(dict.fromkeys(care)),
        "see_doctor": list(dict.fromkeys(see_doctor)),
    }
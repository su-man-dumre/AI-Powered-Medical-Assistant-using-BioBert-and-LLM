
import re


class EmergencyScreeningService:
    """
    Preliminary rule-based emergency warning screening.

    Separates current, historical, resolved, and negated warning signs.

    This is not a diagnostic tool and cannot rule out emergencies.
    """

    def __init__(self):

        self.emergency_patterns = {
            "possible_heart_attack": [
                r"\bsevere chest pain\b",
                r"\bcrushing chest pain\b",
                r"\bchest pain.{0,40}\b(sweating|fainting)\b",
                r"\b(chest pain|chest pressure).{0,40}\b(jaw|arm|back)\b",
            ],

            "severe_breathing_difficulty": [
                r"\b(severe|extreme|sudden)\s+"
                r"(difficulty breathing|shortness of breath|breathlessness)\b",
                r"\bcannot breathe\b",
                r"\bunable to breathe\b",
                r"\bgasping for air\b",
            ],

            "possible_stroke": [
                r"\b(face|facial)\s+drooping\b",
                r"\b(one-sided|one sided)\s+weakness\b",
                r"\bweakness\s+on\s+(my\s+)?(left|right)\s+side\b",
                r"\bslurred speech\b",
                r"\bsudden loss of speech\b",
                r"\bsudden confusion\b",
            ],

            "loss_of_consciousness": [
                r"\b(unconscious|unresponsive)\b",
                r"\blost consciousness\b",
                r"\bpassed out\b",
                r"\bnot waking up\b",
            ],

            "seizure": [
                r"\b(having|experiencing|suffering)\s+a\s+seizure\b",
                r"\bseizures?\b",
                r"\bconvulsions?\b",
            ],

            "severe_bleeding": [
                r"\bsevere bleeding\b",
                r"\buncontrolled bleeding\b",
                r"\bbleeding heavily\b",
                r"\bbleeding that will not stop\b",
            ],

            "severe_allergic_reaction": [
                r"\banaphylaxis\b",
                r"\bsevere allergic reaction\b",
                r"\btongue swelling\b",
                r"\bthroat swelling\b",
                r"\bthroat closing\b",
            ],
        }

        self.negation_patterns = [
            r"\bno\b",
            r"\bnot\b",
            r"\bnever\b",
            r"\bwithout\b",
            r"\bdenies\b",
            r"\bdenied\b",
        ]

        self.historical_patterns = [
            r"\bpreviously\b",
            r"\bformerly\b",
            r"\bin the past\b",
            r"\bhistory of\b",
            r"\byesterday\b",
            r"\blast night\b",
            r"\blast week\b",
            r"\blast month\b",
            r"\blast year\b",
            r"\b\d+\s+(?:hours?|days?|weeks?|months?|years?)\s+ago\b",
        ]

        self.resolution_patterns = [
            r"\bresolved\b",
            r"\bgone away\b",
            r"\bdisappeared\b",
            r"\bstopped\b",
            r"\bsubsided\b",
            r"\bno longer\b",
            r"\bhas cleared\b",
            r"\bhave cleared\b",
        ]

    # --------------------------------------------------
    # CONTEXT EXTRACTION
    # --------------------------------------------------

    def _get_context(self, text, start, end):

        # Limit context to the same sentence to reduce
        # accidental matches across unrelated sentences.
        sentence_start = max(
            text.rfind(".", 0, start),
            text.rfind("!", 0, start),
            text.rfind("?", 0, start),
            text.rfind(";", 0, start),
        ) + 1

        sentence_end_candidates = [
            position
            for separator in [".", "!", "?", ";"]
            if (position := text.find(separator, end)) != -1
        ]

        sentence_end = (
            min(sentence_end_candidates)
            if sentence_end_candidates
            else len(text)
        )

        sentence = text[sentence_start:sentence_end].lower()

        relative_start = start - sentence_start
        relative_end = end - sentence_start

        before = sentence[max(0, relative_start - 60):relative_start]
        after = sentence[relative_end:relative_end + 60]

        return before, after

    def _classify_context(self, text, start, end):

        before, after = self._get_context(text, start, end)

        # Resolved symptoms must be distinguished from negation.
        resolution_found = any(
            re.search(pattern, before) or re.search(pattern, after)
            for pattern in self.resolution_patterns
        )

        if resolution_found:
            return "resolved"

        historical_found = any(
            re.search(pattern, before) or re.search(pattern, after)
            for pattern in self.historical_patterns
        )

        if historical_found:
            return "historical"

        # Check nearby negation before treating a sign as current.
        for pattern in self.negation_patterns:

            matches = list(re.finditer(pattern, before))

            if matches:

                last_match = matches[-1]

                intervening = before[last_match.end():]

                if len(intervening.split()) <= 6:
                    return "negated"

        return "current"

    # --------------------------------------------------
    # EMERGENCY SCREENING
    # --------------------------------------------------

    def screen(self, text):

        if not isinstance(text, str) or not text.strip():

            return {
                "emergency_detected": False,
                "emergency_level": "none",
                "warning_signs": [],
                "historical_warning_signs": [],
                "resolved_warning_signs": [],
                "safety_review_required": False,
                "message": None,
            }

        current_signs = []
        historical_signs = []
        resolved_signs = []

        seen = set()

        for emergency_type, patterns in self.emergency_patterns.items():

            for pattern in patterns:

                for match in re.finditer(
                    pattern,
                    text,
                    flags=re.IGNORECASE
                ):

                    classification = self._classify_context(
                        text,
                        match.start(),
                        match.end()
                    )

                    if classification == "negated":
                        continue

                    sign = {
                        "type": emergency_type,
                        "matched_text": match.group(0),
                    }

                    # Avoid duplicate warning categories.
                    unique_key = (
                        emergency_type,
                        classification
                    )

                    if unique_key in seen:
                        continue

                    seen.add(unique_key)

                    if classification == "current":
                        current_signs.append(sign)

                    elif classification == "historical":
                        historical_signs.append(sign)

                    elif classification == "resolved":
                        resolved_signs.append(sign)

        emergency_detected = bool(current_signs)

        safety_review_required = bool(
            historical_signs or resolved_signs
        )

        if emergency_detected:

            message = (
                "Potential emergency warning signs were detected. "
                "Do not rely on an AI prediction. Seek emergency "
                "medical care immediately or contact local emergency "
                "services."
            )

        elif safety_review_required:

            message = (
                "A historical or resolved serious warning sign was "
                "identified. This does not establish that the situation "
                "is safe. Consider prompt assessment by a qualified "
                "healthcare professional. If symptoms are occurring "
                "now or return, seek emergency medical care."
            )

        else:
            message = None

        return {
            "emergency_detected": emergency_detected,

            "emergency_level": (
                "urgent" if emergency_detected else "none"
            ),

            "warning_signs": current_signs,

            "historical_warning_signs": historical_signs,

            "resolved_warning_signs": resolved_signs,

            "safety_review_required": safety_review_required,

            "message": message,
        }

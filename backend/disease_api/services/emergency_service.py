import re


class EmergencyScreeningService:
    """
    Preliminary rule-based safety screening.

    Identifies:
    - Current emergency warning signs
    - Current symptoms requiring additional safety review
    - Historical warning signs
    - Resolved warning signs
    - Negated warning signs

    This is a prototype, not a diagnostic tool. It cannot rule out
    medical emergencies or establish that a person is medically safe.
    """

    def __init__(self):

        # --------------------------------------------------
        # 1. EMERGENCY WARNING PATTERNS
        # --------------------------------------------------

        self.emergency_patterns = {
            "possible_heart_attack": [
                r"\bsevere chest pain\b",
                r"\bcrushing chest pain\b",
                r"\bsevere chest pressure\b",
                r"\bcrushing chest pressure\b",

                # Chest pain with associated warning signs
                r"\bchest pain.{0,60}\b(sweating|fainting|jaw|left arm|right arm|arm)\b",
                r"\b(chest pain|chest pressure).{0,60}\b(jaw|left arm|right arm|arm|sweating|fainting)\b",
                r"\b(jaw|left arm|right arm|arm).{0,60}\b(chest pain|chest pressure)\b",

                # Explicit pain spreading or radiating to the back
                r"\b(chest pain|chest pressure).{0,40}\b(radiating to|radiates to|spread(?:s|ing)? to|moving to)\s+(?:my\s+)?back\b",
                r"\b(back pain).{0,40}\b(chest pain|chest pressure)\b",

                r"\bpossible heart attack\b",
            ],

            "severe_breathing_difficulty": [
                r"\b(severe|extreme|sudden)\s+(difficulty breathing|shortness of breath|breathlessness)\b",
                r"\b(cannot|unable to|can not)\s+breathe\b",
                r"\bstruggling to breathe\b",
                r"\bgasping for air\b",
                r"\bnot able to breathe\b",
            ],

            "possible_stroke": [
                r"\b(face|facial)\s+drooping\b",
                r"\b(one-sided|one sided)\s+weakness\b",
                r"\bweakness\s+on\s+(my\s+)?(left|right)\s+side\b",
                r"\bslurred speech\b",
                r"\bsudden loss of speech\b",
                r"\bsudden confusion\b",
                r"\bsudden vision loss\b",
            ],

            "loss_of_consciousness": [
                r"\b(unconscious|unresponsive)\b",
                r"\blost consciousness\b",
                r"\bpassed out\b",
                r"\bfainted\b",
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
                r"\bblood loss that will not stop\b",
            ],

            "severe_allergic_reaction": [
                r"\banaphylaxis\b",
                r"\bsevere allergic reaction\b",
                r"\btongue swelling\b",
                r"\bthroat swelling\b",
                r"\bthroat closing\b",
            ],
        }

        # --------------------------------------------------
        # 2. SAFETY REVIEW PATTERNS
        # --------------------------------------------------

        self.safety_review_patterns = {
            "headache_after_head_injury": [
                # Headache occurring after a blow, hit, trauma, or injury
                # to the head requires prompt medical assessment.
                r"\bheadache\b.{0,80}\b(?:head injury|head trauma|"
                r"blow to (?:the )?head|hit (?:to|on) (?:the )?head)\b",
                r"\b(?:head injury|head trauma|blow to (?:the )?head|"
                r"hit (?:to|on) (?:the )?head)\b.{0,80}\bheadache\b",
            ],
            "headache_with_additional_warning_signs": [
                r"\bheadache\b.{0,80}\b(?:stiff neck|confusion|"
                r"loss of consciousness|fainted|passed out)\b",
                r"\b(?:stiff neck|confusion|loss of consciousness|"
                r"fainted|passed out)\b.{0,80}\bheadache\b",
            ],
            "chest_discomfort_review": [
                r"\bchest pain\b",
                r"\bpain in (?:my |the )?chest\b",
                r"\bpain across (?:my |the )?chest\b",
                r"\bchest heaviness\b",
                r"\bheavy chest\b",
                r"\bchest feels? (?:really |very |quite )?heavy\b",
                r"\bheaviness in (?:my |the )?chest\b",
                r"\bchest tightness\b",
                r"\btightness in (?:my |the )?chest\b",
                r"\bchest feels? tight\b",
                r"\bchest pressure\b",
                r"\bpressure in (?:my |the )?chest\b",
                r"\bchest discomfort\b",
                r"\bdiscomfort in (?:my |the )?chest\b",
            ],
        }

        # --------------------------------------------------
        # 3. CONTEXT PATTERNS
        # --------------------------------------------------

        self.negation_patterns = [
            r"\bno\b",
            r"\bnot\b",
            r"\bnever\b",
            r"\bwithout\b",
            r"\bdenies?\b",
            r"\bdo not\b",
            r"\bdoes not\b",
            r"\bdid not\b",
            r"\bcannot\b",
            r"\bcan not\b",
            r"\bfree of\b",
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
            r"\bused to\b",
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
            r"\bwent away\b",
        ]

        # --------------------------------------------------
        # 4. RECURRENCE PATTERN
        # --------------------------------------------------

        self.recurrence_reference_pattern = re.compile(
            r"\b(?:but|however|although|though|yet|and)\b"
            r".{0,50}\b(?:it|this|that|the pain|the discomfort|"
            r"the heaviness|the pressure|the tightness|chest pain|"
            r"chest discomfort|chest heaviness|chest pressure|"
            r"chest tightness)\b"
            r".{0,50}\b(?:started(?:\s+happening)?\s+again|"
            r"came\s+back|has\s+come\s+back|comes\s+back|"
            r"returned|has\s+returned|is\s+back|"
            r"happening\s+again|recurred|reappeared)\b",
            re.IGNORECASE,
        )

        # --------------------------------------------------
        # 5. TEXT BOUNDARIES
        # --------------------------------------------------

        self.clause_boundary_pattern = re.compile(
            r"[.!?;]|\b(?:but|however|although|though|yet)\b",
            re.IGNORECASE,
        )

        self.sentence_boundary_pattern = re.compile(
            r"[.!?;]"
        )

        # --------------------------------------------------
        # 6. CROSS-CLAUSE RESOLUTION PATTERN
        # --------------------------------------------------

        self.resolution_reference_pattern = re.compile(
            r"\b(?:but|however|although|though|yet)\b"
            r".{0,50}\b(?:it|this|that|the pain|the discomfort|"
            r"the heaviness|the pressure|the tightness)\b",
            re.IGNORECASE,
        )

    # --------------------------------------------------
    # 7. TEXT NORMALIZATION
    # --------------------------------------------------

    def normalize_text(self, text):
        """Normalize contractions and common speech-to-text formatting."""

        normalized = text.lower().strip()

        normalized = normalized.replace("’", "'")
        normalized = normalized.replace("‘", "'")

        replacements = [
            (r"\bcan't\b|\bcant\b|\bcan\s+t\b", "cannot"),
            (r"\bdon't\b|\bdon\s+t\b", "do not"),
            (r"\bdoesn't\b|\bdoesn\s+t\b", "does not"),
            (r"\bdidn't\b|\bdidn\s+t\b", "did not"),
            (r"\bisn't\b|\bisn\s+t\b", "is not"),
            (r"\baren't\b|\baren\s+t\b", "are not"),
            (r"\bwasn't\b|\bwasn\s+t\b", "was not"),
            (r"\bweren't\b|\bweren\s+t\b", "were not"),
            (r"\bhaven't\b|\bhaven\s+t\b", "have not"),
            (r"\bhasn't\b|\bhasn\s+t\b", "has not"),
            (r"\bhadn't\b|\bhadn\s+t\b", "had not"),
            (r"\bi've\b|\bi\s+ve\b", "i have"),
            (r"\bi'm\b|\bi\s+m\b", "i am"),
            (r"\bit's\b|\bit\s+s\b", "it is"),
            (r"\bthere's\b|\bthere\s+s\b", "there is"),
            (r"\bwon't\b|\bwon\s+t\b", "will not"),
        ]

        for pattern, replacement in replacements:
            normalized = re.sub(
                pattern,
                replacement,
                normalized,
            )

        return re.sub(r"\s+", " ", normalized)

    # --------------------------------------------------
    # 8. CONTEXT EXTRACTION
    # --------------------------------------------------

    def _get_clause_context(self, text, start, end):

        clause_start = 0
        clause_end = len(text)

        for boundary in self.clause_boundary_pattern.finditer(text):

            if boundary.end() <= start:
                clause_start = boundary.end()

            elif boundary.start() >= end:
                clause_end = boundary.start()
                break

        before = text[clause_start:start].lower()
        after = text[end:clause_end].lower()

        return before, after

    def _get_sentence_context(self, text, start, end):

        sentence_start = 0
        sentence_end = len(text)

        for boundary in self.sentence_boundary_pattern.finditer(text):

            if boundary.end() <= start:
                sentence_start = boundary.end()

            elif boundary.start() >= end:
                sentence_end = boundary.start()
                break

        before = text[sentence_start:start].lower()
        after = text[end:sentence_end].lower()

        return before, after

    # --------------------------------------------------
    # 9. CONTEXT CUE DETECTION
    # --------------------------------------------------

    @staticmethod
    def _cue_within_words(
        patterns,
        context,
        cue_before_match,
        max_words=8,
    ):

        for pattern in patterns:

            for match in re.finditer(
                pattern,
                context,
                flags=re.IGNORECASE,
            ):

                if cue_before_match:
                    words_between = context[match.end():].split()
                else:
                    words_between = context[:match.start()].split()

                if len(words_between) <= max_words:
                    return True

        return False

    def _has_cross_clause_resolution(self, sentence_after):

        reference = self.resolution_reference_pattern.search(
            sentence_after
        )

        if not reference:
            return False

        remaining_context = sentence_after[reference.end():]

        return self._cue_within_words(
            self.resolution_patterns,
            remaining_context,
            False,
            max_words=8,
        )

    def _has_cross_clause_recurrence(self, sentence_after):
        """
        Detect a symptom returning in a later clause.

        Examples:
        - chest pain yesterday but it started again
        - chest pain yesterday but the pain came back
        - chest pain last night and it has returned
        """

        return bool(
            self.recurrence_reference_pattern.search(
                sentence_after
            )
        )

    # --------------------------------------------------
    # 10. CONTEXT CLASSIFICATION
    # --------------------------------------------------

    def _classify_context(self, text, start, end):

        clause_before, clause_after = self._get_clause_context(
            text,
            start,
            end,
        )

        sentence_before, sentence_after = self._get_sentence_context(
            text,
            start,
            end,
        )

        # --------------------------------------------------
        # RECURRENT SYMPTOM
        # --------------------------------------------------

        # A historical symptom that subsequently returns
        # should be classified as current for safety screening.
        if self._has_cross_clause_recurrence(sentence_after):
            return "current"

        # --------------------------------------------------
        # RESOLVED
        # --------------------------------------------------

        if self._cue_within_words(
            self.resolution_patterns,
            clause_before,
            True,
            max_words=8,
        ):
            return "resolved"

        if self._cue_within_words(
            self.resolution_patterns,
            clause_after,
            False,
            max_words=8,
        ):
            return "resolved"

        if self._has_cross_clause_resolution(sentence_after):
            return "resolved"

        # --------------------------------------------------
        # HISTORICAL
        # --------------------------------------------------

        if self._cue_within_words(
            self.historical_patterns,
            clause_before,
            True,
            max_words=8,
        ):
            return "historical"

        if self._cue_within_words(
            self.historical_patterns,
            clause_after,
            False,
            max_words=8,
        ):
            return "historical"

        # --------------------------------------------------
        # NEGATED
        # --------------------------------------------------

        if self._cue_within_words(
            self.negation_patterns,
            clause_before,
            True,
            max_words=6,
        ):
            return "negated"

        return "current"

    # --------------------------------------------------
    # 11. MATCH COLLECTION
    # --------------------------------------------------

    def _collect_matches(self, text, pattern_groups):

        matches = []
        seen = set()

        for category, patterns in pattern_groups.items():

            for pattern in patterns:

                for match in re.finditer(
                    pattern,
                    text,
                    flags=re.IGNORECASE,
                ):

                    status = self._classify_context(
                        text,
                        match.start(),
                        match.end(),
                    )

                    if status == "negated":
                        continue

                    key = (
                        category,
                        status,
                        match.start(),
                        match.end(),
                    )

                    if key in seen:
                        continue

                    seen.add(key)

                    matches.append({
                        "type": category,
                        "matched_text": match.group(0),
                        "status": status,
                        "_start": match.start(),
                    })

        matches.sort(key=lambda item: item["_start"])

        for item in matches:
            item.pop("_start", None)

        return matches

    # --------------------------------------------------
    # 12. RESPONSE HELPERS
    # --------------------------------------------------

    @staticmethod
    def _without_status(items):

        return [
            {
                "type": item["type"],
                "matched_text": item["matched_text"],
            }
            for item in items
        ]

    @staticmethod
    def _empty_result():

        return {
            "emergency_detected": False,
            "emergency_level": "none",
            "warning_signs": [],
            "safety_review_signs": [],
            "historical_warning_signs": [],
            "resolved_warning_signs": [],
            "safety_review_required": False,
            "message": None,
        }

    # --------------------------------------------------
    # 13. MAIN SCREENING FUNCTION
    # --------------------------------------------------

    def screen(self, text):

        if not isinstance(text, str) or not text.strip():
            return self._empty_result()

        normalized = self.normalize_text(text)

        emergency_matches = self._collect_matches(
            normalized,
            self.emergency_patterns,
        )

        review_matches = self._collect_matches(
            normalized,
            self.safety_review_patterns,
        )

        # --------------------------------------------------
        # CURRENT EMERGENCY SIGNS
        # --------------------------------------------------

        current_emergency = [
            item
            for item in emergency_matches
            if item["status"] == "current"
        ]

        historical_emergency = [
            item
            for item in emergency_matches
            if item["status"] == "historical"
        ]

        resolved_emergency = [
            item
            for item in emergency_matches
            if item["status"] == "resolved"
        ]

        # --------------------------------------------------
        # SAFETY REVIEW SIGNS
        # --------------------------------------------------

        current_review = [
            item
            for item in review_matches
            if item["status"] == "current"
        ]

        historical_review = [
            item
            for item in review_matches
            if item["status"] == "historical"
        ]

        resolved_review = [
            item
            for item in review_matches
            if item["status"] == "resolved"
        ]

        # --------------------------------------------------
        # FINAL CLASSIFICATION
        # --------------------------------------------------

        emergency_detected = bool(current_emergency)

        historical_signs = (
            self._without_status(historical_emergency)
            + self._without_status(historical_review)
        )

        resolved_signs = (
            self._without_status(resolved_emergency)
            + self._without_status(resolved_review)
        )

        safety_review_signs = (
            self._without_status(current_review)
            + historical_signs
            + resolved_signs
        )

        safety_review_required = bool(
            current_review
            or historical_signs
            or resolved_signs
        )

        # --------------------------------------------------
        # PRIORITY 1: CURRENT EMERGENCY
        # --------------------------------------------------

        if emergency_detected:

            emergency_level = "urgent"

            message = (
                "Potential emergency warning signs were detected. "
                "Do not rely on an AI prediction. Seek emergency "
                "medical care immediately or contact local emergency "
                "services."
            )

        # --------------------------------------------------
        # PRIORITY 2: CURRENT SAFETY REVIEW
        # --------------------------------------------------

        elif current_review:

            emergency_level = "review"

            current_review_types = {
                item["type"] for item in current_review
            }

            if "headache_after_head_injury" in current_review_types:
                message = (
                    "A headache following a head injury was reported. "
                    "This requires prompt medical assessment. Do not "
                    "rely on the AI disease predictions or wait for an "
                    "AI-generated explanation. Seek medical help right "
                    "away. If there is loss of consciousness, a seizure, "
                    "worsening confusion, severe or worsening symptoms, "
                    "or difficulty waking, seek emergency medical care."
                )

            elif "headache_with_additional_warning_signs" in current_review_types:
                message = (
                    "A headache together with an additional warning sign "
                    "was reported. This cannot be safely assessed by this "
                    "AI system. Seek prompt medical assessment. If there "
                    "is loss of consciousness, a seizure, severe confusion, "
                    "or difficulty waking, seek emergency medical care."
                )

            else:
                message = (
                    "Chest discomfort or pain was reported. This can have "
                    "different causes and cannot be assessed safely by "
                    "this AI system. Arrange prompt medical assessment. "
                    "If it is severe, sudden, worsening, or occurs with "
                    "breathing difficulty, sweating, faintness, or pain "
                    "spreading to the arm, jaw, or back, seek emergency "
                    "medical care immediately."
                )

        # --------------------------------------------------
        # PRIORITY 3: HISTORICAL OR RESOLVED SIGNS
        # --------------------------------------------------

        elif safety_review_required:

            emergency_level = "review"

            message = (
                "A historical or resolved warning sign was identified. "
                "This does not establish that the situation is safe. "
                "Consider assessment by a qualified healthcare "
                "professional. If the symptom is happening now or "
                "returns, seek urgent medical advice or emergency "
                "care as appropriate."
            )

        # --------------------------------------------------
        # PRIORITY 4: NO MATCHING WARNING SIGNS
        # --------------------------------------------------

        else:

            emergency_level = "none"
            message = None

        # --------------------------------------------------
        # FINAL RESPONSE
        # --------------------------------------------------

        return {
            "emergency_detected": emergency_detected,
            "emergency_level": emergency_level,

            "warning_signs": self._without_status(
                current_emergency
            ),

            "safety_review_signs": safety_review_signs,

            "historical_warning_signs": historical_signs,

            "resolved_warning_signs": resolved_signs,

            "safety_review_required": safety_review_required,

            "message": message,
        }
import re

import spacy
from spacy.matcher import PhraseMatcher


class NLPService:
    """
    Rule-based symptom extraction service.

    Recognizes configured symptom phrases and aliases, then classifies
    each match as present, negated, historical, resolved, uncertain,
    or conditional.

    This service is a prototype. It is not a clinical NLP system and
    must not be used to rule out disease or emergencies.
    """

    def __init__(self):
        self.nlp = spacy.blank("en")
        self.nlp.add_pipe("sentencizer")

        self.matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")

        # --------------------------------------------------
        # SYMPTOM PHRASES
        # --------------------------------------------------

        self.symptom_phrases = [
            "chest pain",
            "chest tightness",
            "chest heaviness",
            "shortness of breath",
            "difficulty breathing",
            "abdominal pain",
            "back pain",
            "headache",
            "fever",
            "high temperature",
            "fatigue",
            "tiredness",

            "excessive thirst",
            "increased hunger",
            "frequent urination",

            "dizziness",
            "lightheadedness",
            "nausea",
            "vomiting",
            "cough",
            "productive cough",
            "sore throat",
            "nasal congestion",
            "loss of smell",
            "joint pain",
            "muscle pain",
            "body aches",
            "body ache",
            "leg pain",
            "skin rash",
            "loss of sensation",
            "stomach pain",
            "eye redness",
            "eye swelling",
            "constipation",
            "difficulty passing stool",
            "painful bowel movement",
            "anal pain",
            "rectal bleeding",
        ]

        # --------------------------------------------------
        # SYMPTOM ALIASES
        # --------------------------------------------------

        self.symptom_aliases = {
            # General aliases
            "dizzy": "dizziness",
            "feeling dizzy": "dizziness",
            "light-headed": "lightheadedness",
            "light headed": "lightheadedness",
            "stomach ache": "stomach pain",
            "tummy ache": "stomach pain",
            "belly pain": "abdominal pain",
            "breathlessness": "shortness of breath",
            "tired": "fatigue",
            "feeling tired": "fatigue",
            "throwing up": "vomiting",

            # Diabetes-related symptom expressions
            "thirsty": "excessive thirst",
            "very thirsty": "excessive thirst",
            "feeling thirsty": "excessive thirst",
            "excessively thirsty": "excessive thirst",
            "always thirsty": "excessive thirst",
            "increased thirst": "excessive thirst",
            "extreme thirst": "excessive thirst",

            "hungry": "increased hunger",
            "very hungry": "increased hunger",
            "feeling hungry": "increased hunger",
            "always hungry": "increased hunger",
            "increased appetite": "increased hunger",
            "excessive hunger": "increased hunger",
            "extreme hunger": "increased hunger",

            "urinate frequently": "frequent urination",
            "urinating frequently": "frequent urination",
            "frequent urination": "frequent urination",
            "peeing frequently": "frequent urination",
            "urinate often": "frequent urination",
            "urinating often": "frequent urination",
            "pee frequently": "frequent urination",
            "peeing a lot": "frequent urination",
            "urinate a lot": "frequent urination",
            "urinating a lot": "frequent urination",
            "passing urine frequently": "frequent urination",
            "going to the toilet frequently": "frequent urination",

            # Cough / respiratory
            "coughing up mucus": "productive cough",
            "coughing up phlegm": "productive cough",
            "coughing up goo": "productive cough",
            "coughing up a lot of goo": "productive cough",
            "coughing up a lot of mucus": "productive cough",
            "coughing up a lot of phlegm": "productive cough",
            "bringing up mucus": "productive cough",
            "bringing up phlegm": "productive cough",

            # Chest heaviness
            "heavy chest": "chest heaviness",
            "chest feels heavy": "chest heaviness",
            "my chest feels heavy": "chest heaviness",
            "chest feels really heavy": "chest heaviness",
            "my chest feels really heavy": "chest heaviness",
            "heaviness in my chest": "chest heaviness",
            "heaviness in the chest": "chest heaviness",

            # Smell
            "cannot smell": "loss of smell",
            "cannot smell anything": "loss of smell",
            "cant smell anything": "loss of smell",
            "can't smell anything": "loss of smell",
            "unable to smell": "loss of smell",
            "i cannot smell anything": "loss of smell",

            # Eyes
            "red eyes": "eye redness",
            "eyes are red": "eye redness",
            "my eyes are red": "eye redness",
            "eyes are always red": "eye redness",
            "bloodshot eyes": "eye redness",
            "swollen eyes": "eye swelling",
            "eyes are swollen": "eye swelling",
            "my eyes are swollen": "eye swelling",
            "eyes are red and swollen": "eye redness",
            "my eyes are red and swollen": "eye redness",

            # Nasal congestion
            "blocked nose": "nasal congestion",
            "stuffy nose": "nasal congestion",
            "blocked sinuses": "nasal congestion",
            "something blocking my sinuses": "nasal congestion",
            "my sinuses are blocked": "nasal congestion",
            "sinus blockage": "nasal congestion",

            # Muscles and body aches
            "body aches": "muscle pain",
            "body ache": "muscle pain",
            "generalized body aches": "muscle pain",
            "generalised body aches": "muscle pain",
            "whole body aches": "muscle pain",
            "aching all over": "muscle pain",
            "sore muscles": "muscle pain",
            "muscles are sore": "muscle pain",
            "my muscles are sore": "muscle pain",
            "muscles are really sore": "muscle pain",
            "my muscles are really sore": "muscle pain",
            "muscle aches": "muscle pain",
            "aching muscles": "muscle pain",

            # Bowel / constipation
            "constipated": "constipation",
            "hard to pass stool": "constipation",
            "difficulty passing stool": "difficulty passing stool",
            "trouble passing stool": "difficulty passing stool",
            "difficulty going to the toilet": "difficulty passing stool",

            # Pain during bowel movements
            "pain when passing stool": "painful bowel movement",
            "painful bowel movements": "painful bowel movement",
            "it hurts when i pass stool": "painful bowel movement",

            # Anal pain
            "sore anus": "anal pain",
            "my anus is sore": "anal pain",
            "my anus is really sore": "anal pain",
            "anus is really sore": "anal pain",
            "anal soreness": "anal pain",

            # Rectal bleeding
            "blood in stool": "rectal bleeding",
            "bleeding when passing stool": "rectal bleeding",
            "bleeding during bowel movements": "rectal bleeding",
            "blood when passing stool": "rectal bleeding",
        }

        # --------------------------------------------------
        # COMMON SYMPTOMS
        # --------------------------------------------------

        common_symptoms = {
            "weight loss": ["losing weight", "lost weight"],
            "weight gain": ["gaining weight", "gained weight"],

            "palpitations": [
                "racing heart",
                "heart racing",
                "heart is racing",
                "pounding heart",
            ],

            "sweating": ["sweaty", "night sweats"],

            "tremor": [
                "shaky hands",
                "shaking hands",
                "hands shake",
                "hands are shaking",
                "trembling",
            ],

            "diarrhea": [
                "diarrhoea",
                "loose stools",
                "watery stools",
            ],

            "runny nose": ["running nose"],
            "sneezing": ["sneeze", "sneezes"],
            "chills": ["shivering", "feeling chills"],

            "loss of appetite": [
                "no appetite",
                "not hungry",
            ],

            "blurred vision": ["blurry vision"],
            "itching": ["itchy", "itchy skin"],
            "skin rash": ["rash"],
            "swelling": ["swollen"],
            "weakness": ["feeling weak"],

            "painful urination": [
                "burns when i pee",
                "burning when i pee",
                "pain when urinating",
            ],

            # Do not automatically map chest burning to heartburn.
            "heartburn": ["acid reflux"],

            "insomnia": [
                "cannot sleep",
                "trouble sleeping",
            ],

            "dry skin": [],
            "wheezing": ["wheeze"],
        }

        for standard, variants in common_symptoms.items():
            for phrase in [standard, *variants]:
                self.symptom_aliases[phrase] = standard

        phrases = list(dict.fromkeys(
            self.symptom_phrases + list(self.symptom_aliases.keys())
        ))

        patterns = [
            self.nlp.make_doc(phrase)
            for phrase in phrases
        ]

        self.matcher.add("SYMPTOM", patterns)

        # --------------------------------------------------
        # CONTEXT CUES
        # --------------------------------------------------

        self.negation_cues = {
            "not",
            "never",
            "no",
            "without",
            "denies",
            "denied",
            "neither",
        }

        self.historical_cues = {
            "previously",
            "formerly",
            "earlier",
            "before",
            "yesterday",
            "last",
            "ago",
            "used",
        }

        self.uncertainty_cues = {
            "might",
            "may",
            "maybe",
            "possibly",
            "perhaps",
            "could",
            "suspect",
        }

        self.resolution_cues = {
            "gone",
            "resolved",
            "disappeared",
            "stopped",
            "subsided",
            "ended",
            "cleared",
        }

        # These indicate hypothetical or future conditions when
        # they occur before the symptom phrase.
        #
        # "after", "before", "during", and "while" are deliberately
        # excluded because they can describe ordinary timing.
        self.conditional_cues = {
            "if",
            "when",
            "whenever",
            "unless",
        }

        self.severity_words = {
            "severe",
            "mild",
            "moderate",
            "intense",
            "extreme",
            "slight",
            "bad",
            "terrible",
        }

        self.frequency_words = {
            "occasionally",
            "occasional",
            "frequently",
            "frequent",
            "sometimes",
            "constantly",
            "regularly",
            "intermittently",
            "rarely",
            "often",
            "always",
        }

        self.clause_breaks = {
            "but",
            "however",
            "although",
            "though",
            "yet",
            "nevertheless",
        }

        # --------------------------------------------------
        # CONTEXTUAL BOWEL SYMPTOMS
        # --------------------------------------------------

        self.bowel_context_pattern = re.compile(
            r"\b(anus|anal|stool|bowel|rectal|poop|"
            r"bowel movement|passing stool)\b",
            re.IGNORECASE,
        )

        self.contextual_bowel_patterns = {
            "difficulty passing stool": [
                r"\btrouble going to the bathroom\b",
                r"\bhard to go\b",
                r"\bdifficult to go\b",
                r"\bhaving trouble going\b",
            ],

            "painful bowel movement": [
                r"\bit hurts when i do\b",
                r"\bit hurts when i go\b",
                r"\bit is painful when i go\b",
                r"\bpain when i go\b",
            ],

            "rectal bleeding": [
                r"\bbleeding when i go\b",
                r"\bblood when i go\b",
                r"\bit has been bleeding when i go\b",
            ],
        }

    # --------------------------------------------------
    # TEXT NORMALIZATION
    # --------------------------------------------------

    def normalize_text(self, text):
        normalized = text.lower().strip()

        normalized = normalized.replace(
            "’", "'"
        ).replace(
            "‘", "'"
        )

        replacements = [
            (r"\bi\s+ve\b", "i have"),
            (r"\bi've\b", "i have"),
            (r"\bi\s+m\b", "i am"),
            (r"\bi'm\b", "i am"),

            (r"\bit\s+s\b", "it is"),
            (r"\bit's\s+been\b", "it has been"),
            (r"\bit's\b", "it is"),

            (r"\bthere\s+s\b", "there is"),
            (r"\bthere's\b", "there is"),

            (r"\bthey\s+re\b", "they are"),
            (r"\bthey're\b", "they are"),

            (r"\bwe\s+re\b", "we are"),
            (r"\bwe're\b", "we are"),

            (r"\byou\s+re\b", "you are"),
            (r"\byou're\b", "you are"),

            (r"\bcan\s+t\b", "cannot"),
            (r"\bcan't\b", "cannot"),
            (r"\bcant\b", "cannot"),

            (r"\bdon\s+t\b", "do not"),
            (r"\bdon't\b", "do not"),

            (r"\bdoesn\s+t\b", "does not"),
            (r"\bdoesn't\b", "does not"),

            (r"\bdidn\s+t\b", "did not"),
            (r"\bdidn't\b", "did not"),

            (r"\bisn\s+t\b", "is not"),
            (r"\bisn't\b", "is not"),

            (r"\baren\s+t\b", "are not"),
            (r"\baren't\b", "are not"),

            (r"\bwasn\s+t\b", "was not"),
            (r"\bwasn't\b", "was not"),

            (r"\bweren\s+t\b", "were not"),
            (r"\bweren't\b", "were not"),

            (r"\bhaven\s+t\b", "have not"),
            (r"\bhaven't\b", "have not"),

            (r"\bhasn\s+t\b", "has not"),
            (r"\bhasn't\b", "has not"),

            (r"\bhadn\s+t\b", "had not"),
            (r"\bhadn't\b", "had not"),

            (r"\bwon\s+t\b", "will not"),
            (r"\bwon't\b", "will not"),
        ]

        for pattern, replacement in replacements:
            normalized = re.sub(
                pattern,
                replacement,
                normalized,
            )

        normalized = re.sub(
            r"\s+",
            " ",
            normalized,
        )

        return normalized

    # --------------------------------------------------
    # CLAUSE DETECTION
    # --------------------------------------------------

    def get_clauses(self, doc):
        clauses = []

        for sentence in doc.sents:
            start = sentence.start

            for token in sentence:
                if (
                    token.lower_ in self.clause_breaks
                    or token.text == ";"
                ):
                    if start < token.i:
                        clauses.append((start, token.i))

                    start = token.i + 1

            if start < sentence.end:
                clauses.append((start, sentence.end))

        return clauses

    def find_clause(self, token_index, clauses):
        for clause_index, (start, end) in enumerate(clauses):
            if start <= token_index < end:
                return clause_index, start, end

        return None, 0, 0

    # --------------------------------------------------
    # DURATION EXTRACTION
    # --------------------------------------------------

    def extract_durations(self, text):
        patterns = [
            r"\bfor\s+(?:(?:the\s+)?(?:last|past)\s+)?\d+\s+"
            r"(?:hours?|days?|weeks?|months?|years?)\b",

            r"\bsince\s+(?:yesterday|today|last\s+"
            r"(?:week|month|year|night)|"
            r"monday|tuesday|wednesday|thursday|"
            r"friday|saturday|sunday)\b",

            r"\b(?:started|began)\s+(?:yesterday|today)\b",

            r"\b(?:yesterday|today|last\s+"
            r"(?:night|week|month|year))\b",

            r"\b\d+\s+(?:hours?|days?|weeks?|months?|years?)\s+ago\b",
        ]

        durations = []

        for pattern in patterns:
            for match in re.finditer(
                pattern,
                text,
                re.IGNORECASE,
            ):
                durations.append({
                    "text": match.group(0),
                    "start": match.start(),
                    "end": match.end(),
                })

        unique = {}

        for item in durations:
            unique[(item["start"], item["end"])] = item

        return sorted(
            unique.values(),
            key=lambda item: item["start"],
        )

    def is_ongoing_time(self, words, index):
        """
        True when a time word tells when a current symptom began.
        """

        if words[index] not in {"yesterday", "last", "ago"}:
            return False

        earlier = words[max(0, index - 5):index]

        if {"since", "started", "began"} & set(earlier):
            return True

        # "for the last two days", "over the last week"
        return (
            words[index] == "last"
            and bool({"for", "over"} & set(earlier[-2:]))
        )

    # --------------------------------------------------
    # CONTEXT CLASSIFICATION
    # --------------------------------------------------

    def classify_context(
        self,
        doc,
        start,
        end,
        clause_start,
        clause_end,
    ):
        tokens = list(doc[clause_start:clause_end])

        relative_start = start - clause_start
        relative_end = end - clause_start

        before = tokens[:relative_start]
        after = tokens[relative_end:]

        preceding = [
            token.lower_
            for token in before[-6:]
        ]

        following = [
            token.lower_
            for token in after[:6]
        ]

        # 1. Negated symptoms
        if any(
            cue in preceding[-4:]
            for cue in self.negation_cues
        ):
            return "negated"

        # 2. Resolved symptoms
        if any(
            cue in following[:4]
            for cue in self.resolution_cues
        ):
            return "resolved"

        # 3. Historical symptoms
        #
        # "since yesterday", "for the last two days" and
        # "started yesterday" describe symptoms that are still going on.
        words = [token.lower_ for token in tokens]
        past_words = [
            "" if self.is_ongoing_time(words, index) else word
            for index, word in enumerate(words)
        ]

        if any(
            cue in past_words[:relative_start][-5:]
            for cue in self.historical_cues
        ):
            return "historical"

        if any(
            cue in past_words[relative_end:][:5]
            for cue in self.historical_cues
        ):
            return "historical"

        # "I had fever" is past, but "I have had a cough and fever"
        # and "I had a cold and now have fever" are current.
        first_in_window = max(0, relative_start - 6)

        for index in range(first_in_window, relative_start):
            if words[index] != "had":
                continue

            around = (
                words[max(0, index - 3):index]
                + words[index + 1:relative_start]
            )

            if not {"have", "has", "now"} & set(around):
                return "historical"

        # 4. Uncertain symptoms
        if any(
            cue in preceding[-4:]
            for cue in self.uncertainty_cues
        ):
            return "uncertain"

        # 5. Conditional symptoms
        #
        # Important:
        # Check cues BEFORE the symptom only.
        #
        # Example:
        # "I have headache and if I develop fever"
        #
        # Headache has no conditional cue before it.
        # Fever has "if" before it.
        #
        # Therefore:
        # headache -> present
        # fever -> conditional

        # "burning when I pee" says where it hurts, not "if".
        condition_words = re.sub(
            r"\bwhen i (?:pee|urinate|pass|go)\b",
            "",
            " ".join(preceding[-6:]),
        ).split()

        if any(
            cue in condition_words
            for cue in self.conditional_cues
        ):
            return "conditional"

        # 6. Default status
        return "present"

    # --------------------------------------------------
    # SEVERITY AND FREQUENCY
    # --------------------------------------------------

    def extract_modifiers(
        self,
        doc,
        start,
        end,
        clause_start,
    ):
        before = [
            token.lower_
            for token in doc[clause_start:start]
        ]

        recent_words = before[-3:]

        severity = next(
            (
                word
                for word in reversed(recent_words)
                if word in self.severity_words
            ),
            None,
        )

        frequency = next(
            (
                word
                for word in reversed(recent_words)
                if word in self.frequency_words
            ),
            None,
        )

        return severity, frequency

    # --------------------------------------------------
    # DURATION ASSIGNMENT
    # --------------------------------------------------

    def assign_durations(self, extracted, doc, clauses):

        def are_coordinated(first, second):
            gap_text = doc.text[
                first["end"]:second["start"]
            ]

            allowed_words = (
                self.severity_words
                | self.frequency_words
                | {"and", "or", ","}
            )

            words = re.findall(
                r"[a-z']+",
                gap_text.lower(),
            )

            return all(
                word in allowed_words
                for word in words
            )

        for clause_index, (
            clause_start,
            clause_end,
        ) in enumerate(clauses):

            clause_text = doc[
                clause_start:clause_end
            ].text

            if not clause_text:
                continue

            clause_char_start = doc[
                clause_start
            ].idx

            durations = self.extract_durations(
                clause_text
            )

            clause_symptoms = sorted(
                [
                    symptom
                    for symptom in extracted
                    if symptom["_clause_index"] == clause_index
                ],
                key=lambda symptom: symptom["start"],
            )

            for duration in durations:

                duration_start = (
                    clause_char_start + duration["start"]
                )

                duration_end = (
                    clause_char_start + duration["end"]
                )

                preceding = [
                    symptom
                    for symptom in clause_symptoms
                    if symptom["end"] <= duration_start
                    and symptom["duration"] is None
                ]

                following = [
                    symptom
                    for symptom in clause_symptoms
                    if symptom["start"] >= duration_end
                    and symptom["duration"] is None
                ]

                if preceding:

                    group = [preceding[-1]]

                    for symptom in reversed(preceding[:-1]):
                        if are_coordinated(
                            symptom,
                            group[0],
                        ):
                            group.insert(0, symptom)
                        else:
                            break

                elif following:

                    group = [following[0]]

                    for symptom in following[1:]:
                        if are_coordinated(
                            group[-1],
                            symptom,
                        ):
                            group.append(symptom)
                        else:
                            break

                else:
                    continue

                for symptom in group:
                    symptom["duration"] = duration["text"]

    # --------------------------------------------------
    # CONTEXTUAL EYE SYMPTOMS
    # --------------------------------------------------

    def add_contextual_eye_symptoms(
        self,
        normalized_text,
        doc,
        clauses,
        extracted,
    ):
        pattern = r"\beyes?\b.{0,45}\bswollen\b"

        if any(
            item["symptom"] == "eye swelling"
            for item in extracted
        ):
            return

        match = re.search(
            pattern,
            normalized_text,
            re.IGNORECASE,
        )

        if not match:
            return

        span = doc.char_span(
            match.start(),
            match.end(),
            alignment_mode="expand",
        )

        if span is None:
            return

        clause_index, clause_start, clause_end = (
            self.find_clause(span.start, clauses)
        )

        if clause_index is None:
            return

        status = self.classify_context(
            doc,
            span.start,
            span.end,
            clause_start,
            clause_end,
        )

        severity, frequency = self.extract_modifiers(
            doc,
            span.start,
            span.end,
            clause_start,
        )

        extracted.append({
            "symptom": "eye swelling",
            "status": status,
            "severity": severity,
            "frequency": frequency,
            "duration": None,
            "start": match.start(),
            "end": match.end(),
            "_clause_index": clause_index,
        })

    # --------------------------------------------------
    # CONTEXTUAL BOWEL SYMPTOMS
    # --------------------------------------------------

    def add_contextual_bowel_symptoms(
        self,
        normalized_text,
        doc,
        clauses,
        extracted,
    ):
        if not self.bowel_context_pattern.search(
            normalized_text
        ):
            return

        existing = {
            item["symptom"]
            for item in extracted
        }

        for canonical, patterns in (
            self.contextual_bowel_patterns.items()
        ):

            if canonical in existing:
                continue

            for pattern in patterns:

                match = re.search(
                    pattern,
                    normalized_text,
                    re.IGNORECASE,
                )

                if not match:
                    continue

                span = doc.char_span(
                    match.start(),
                    match.end(),
                    alignment_mode="expand",
                )

                if span is None:
                    continue

                clause_index, clause_start, clause_end = (
                    self.find_clause(span.start, clauses)
                )

                if clause_index is None:
                    continue

                status = self.classify_context(
                    doc,
                    span.start,
                    span.end,
                    clause_start,
                    clause_end,
                )

                severity, frequency = (
                    self.extract_modifiers(
                        doc,
                        span.start,
                        span.end,
                        clause_start,
                    )
                )

                extracted.append({
                    "symptom": canonical,
                    "status": status,
                    "severity": severity,
                    "frequency": frequency,
                    "duration": None,
                    "start": match.start(),
                    "end": match.end(),
                    "_clause_index": clause_index,
                })

                existing.add(canonical)
                break

    # --------------------------------------------------
    # MAIN SYMPTOM EXTRACTION
    # --------------------------------------------------

    def extract_symptoms(self, text):

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "Please provide a valid symptom description."
            )

        normalized_text = self.normalize_text(text)

        doc = self.nlp(normalized_text)

        clauses = self.get_clauses(doc)

        matches = sorted(
            self.matcher(doc),
            key=lambda match: (
                match[1],
                -(match[2] - match[1]),
            ),
        )

        extracted = []
        previous_end = -1

        for _, start, end in matches:

            if start < previous_end:
                continue

            previous_end = end

            clause_index, clause_start, clause_end = (
                self.find_clause(start, clauses)
            )

            if clause_index is None:
                continue

            status = self.classify_context(
                doc,
                start,
                end,
                clause_start,
                clause_end,
            )

            severity, frequency = self.extract_modifiers(
                doc,
                start,
                end,
                clause_start,
            )

            matched_phrase = doc[start:end].text.lower()

            canonical = self.symptom_aliases.get(
                matched_phrase,
                matched_phrase,
            )

            extracted.append({
                "symptom": canonical,
                "status": status,
                "severity": severity,
                "frequency": frequency,
                "duration": None,
                "start": doc[start].idx,
                "end": (
                    doc[end - 1].idx
                    + len(doc[end - 1].text)
                ),
                "_clause_index": clause_index,
            })

        # Additional contextual extraction
        self.add_contextual_eye_symptoms(
            normalized_text,
            doc,
            clauses,
            extracted,
        )

        self.add_contextual_bowel_symptoms(
            normalized_text,
            doc,
            clauses,
            extracted,
        )

        # Assign durations
        self.assign_durations(
            extracted,
            doc,
            clauses,
        )

        # --------------------------------------------------
        # RESOLUTION ACROSS CLAUSES
        # --------------------------------------------------

        for symptom in extracted:

            if symptom["status"] != "historical":
                continue

            next_clause_index = (
                symptom["_clause_index"] + 1
            )

            if next_clause_index >= len(clauses):
                continue

            next_start, next_end = clauses[
                next_clause_index
            ]

            next_text = (
                doc[next_start:next_end]
                .text.lower()
                .strip()
            )

            refers_to_previous = re.match(
                r"^(it|this|that)\b",
                next_text,
            )

            mentions_resolution = any(
                re.search(
                    r"\b" + re.escape(cue) + r"\b",
                    next_text,
                )
                for cue in self.resolution_cues
            )

            if (
                refers_to_previous
                and mentions_resolution
            ):
                symptom["status"] = "resolved"

        # Remove internal processing fields
        for symptom in extracted:
            symptom.pop("_clause_index", None)

        return {
            "original_text": text,
            "normalized_text": normalized_text,
            "symptoms": extracted,
        }
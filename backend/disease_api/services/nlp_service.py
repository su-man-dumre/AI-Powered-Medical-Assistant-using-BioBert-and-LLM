
import re

import spacy
from spacy.matcher import PhraseMatcher


class NLPService:
    def __init__(self):
        self.nlp = spacy.blank("en")
        self.nlp.add_pipe("sentencizer")

        self.matcher = PhraseMatcher(
            self.nlp.vocab,
            attr="LOWER"
        )

        # Canonical symptom names used by the NLP pipeline.
        self.symptom_phrases = [
            "chest pain",
            "chest tightness",
            "shortness of breath",
            "difficulty breathing",
            "abdominal pain",
            "back pain",
            "headache",
            "fever",
            "fatigue",
            "tiredness",
            "dizziness",
            "lightheadedness",
            "nausea",
            "vomiting",
            "cough",
            "sore throat",
            "nasal congestion",
            "joint pain",
            "muscle pain",
            "leg pain",
            "skin rash",
            "loss of sensation",
            "stomach pain",
            "high temperature",
        ]

        # Common expressions mapped to canonical symptoms.
        self.symptom_aliases = {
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
        }

        # Match both canonical names and their aliases.
        all_phrases = (
            self.symptom_phrases
            + list(self.symptom_aliases.keys())
        )

        patterns = [
            self.nlp.make_doc(phrase)
            for phrase in all_phrases
        ]

        self.matcher.add("SYMPTOM", patterns)

        self.negation_cues = {
            "not", "n't", "never", "no", "without",
            "denies", "denied"
        }

        self.historical_cues = {
            "previously", "formerly", "earlier", "before"
        }

        self.uncertainty_cues = {
            "might", "may", "maybe", "possibly", "perhaps"
        }

        self.resolution_cues = {
            "gone", "resolved", "disappeared",
            "stopped", "subsided", "ended"
        }

        self.conditional_cues = {
            "when", "whenever", "during", "while"
        }

        self.severity_words = {
            "severe", "mild", "moderate",
            "intense", "extreme"
        }

        self.frequency_words = {
            "occasionally", "occasional",
            "frequently", "frequent",
            "sometimes", "constantly",
            "regularly", "intermittently",
            "rarely", "often"
        }

        self.clause_breaks = {
            "but", "however", "although",
            "though", "yet", "nevertheless"
        }

    def get_clauses(self, doc):
        """Split sentences at contrast words and semicolons."""

        clauses = []

        for sentence in doc.sents:
            start = sentence.start

            for token in sentence:
                is_break = (
                    token.lower_ in self.clause_breaks
                    or token.text == ";"
                )

                if is_break:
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

    def extract_durations(self, text):
        """Find duration expressions and their character positions."""

        patterns = [
            r"\bfor\s+(?:(?:the\s+)?(?:last|past)\s+)?\d+\s+"
            r"(?:hours?|days?|weeks?|months?|years?)\b",

            r"\bsince\s+(?:yesterday|today|last\s+"
            r"(?:week|month|year|night)|"
            r"monday|tuesday|wednesday|thursday|"
            r"friday|saturday|sunday)\b",

            r"\b(?:started|began)\s+(?:yesterday|today)\b",
        ]

        durations = []

        for pattern in patterns:
            for match in re.finditer(
                pattern, text, re.IGNORECASE
            ):
                durations.append({
                    "text": match.group(0),
                    "start": match.start(),
                    "end": match.end()
                })

        return sorted(
            durations,
            key=lambda item: item["start"]
        )

    def classify_context(
        self, doc, start, end, clause_start, clause_end
    ):
        tokens = list(doc[clause_start:clause_end])

        symptom_position = start - clause_start

        before = tokens[:symptom_position]
        after = tokens[end - clause_start:]

        preceding = [token.lower_ for token in before[-8:]]
        following = [token.lower_ for token in after[:8]]

        # Explicit negation.
        if any(
            cue in preceding
            for cue in self.negation_cues
        ):
            return "negated"

        # Explicit resolution.
        if any(
            cue in following
            for cue in self.resolution_cues
        ):
            return "resolved"

        # Historical descriptions.
        if any(
            cue in preceding
            for cue in self.historical_cues
        ):
            return "historical"

        # Past-tense descriptions.
        for i, word in enumerate(preceding):
            if word == "experienced":
                previous_word = (
                    preceding[i - 1] if i > 0 else None
                )

                if previous_word not in {"have", "has", "had"}:
                    return "historical"

            if word == "had":
                previous_word = (
                    preceding[i - 1] if i > 0 else None
                )

                if previous_word not in {"have", "has"}:
                    return "historical"

        # Uncertain symptoms.
        if any(
            cue in preceding
            for cue in self.uncertainty_cues
        ):
            return "uncertain"

        # Conditional symptoms.
        if any(
            cue in following
            for cue in self.conditional_cues
        ):
            return "conditional"

        return "present"

    def extract_modifiers(self, doc, start, end, clause_start):
        before = [
            token.lower_
            for token in doc[clause_start:start]
        ]

        recent_words = before[-2:]

        severity = next(
            (
                word for word in reversed(recent_words)
                if word in self.severity_words
            ),
            None
        )

        frequency = next(
            (
                word for word in reversed(recent_words)
                if word in self.frequency_words
            ),
            None
        )

        return severity, frequency

    def assign_durations(self, extracted, doc, clauses):
        """
        Assign durations to individual symptoms or
        coordinated symptom groups.
        """

        def are_coordinated(first, second):
            gap_text = doc.text[
                first["end"]:second["start"]
            ]

            allowed_words = (
                self.severity_words
                | self.frequency_words
                | {"and", "or"}
            )

            words = re.findall(
                r"[a-z']+",
                gap_text.lower()
            )

            return all(
                word in allowed_words
                for word in words
            )

        for clause_index, (clause_start, clause_end) in enumerate(clauses):

            clause_text = doc[clause_start:clause_end].text
            clause_char_start = doc[clause_start].idx

            durations = self.extract_durations(clause_text)

            clause_symptoms = sorted(
                [
                    symptom for symptom in extracted
                    if symptom["_clause_index"] == clause_index
                ],
                key=lambda symptom: symptom["start"]
            )

            for duration in durations:

                duration_start = (
                    clause_char_start + duration["start"]
                )

                duration_end = (
                    clause_char_start + duration["end"]
                )

                preceding = [
                    symptom for symptom in clause_symptoms
                    if symptom["end"] <= duration_start
                    and symptom["duration"] is None
                ]

                following = [
                    symptom for symptom in clause_symptoms
                    if symptom["start"] >= duration_end
                    and symptom["duration"] is None
                ]

                # Duration after symptoms.
                if preceding:

                    group = [preceding[-1]]

                    for symptom in reversed(preceding[:-1]):

                        if are_coordinated(symptom, group[0]):
                            group.insert(0, symptom)
                        else:
                            break

                # Duration before symptoms.
                elif following:

                    group = [following[0]]

                    for symptom in following[1:]:

                        if are_coordinated(group[-1], symptom):
                            group.append(symptom)
                        else:
                            break

                else:
                    continue

                for symptom in group:
                    symptom["duration"] = duration["text"]

    def extract_symptoms(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "Please provide a valid symptom description."
            )

        doc = self.nlp(text)

        clauses = self.get_clauses(doc)

        matches = self.matcher(doc)

        # Prefer longer matches when phrases overlap.
        matches = sorted(
            matches,
            key=lambda match: (
                match[1],
                -(match[2] - match[1])
            )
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

            status = self.classify_context(
                doc,
                start,
                end,
                clause_start,
                clause_end
            )

            severity, frequency = self.extract_modifiers(
                doc,
                start,
                end,
                clause_start
            )

            # Normalize aliases to canonical symptom names.
            matched_phrase = doc[start:end].text.lower()

            canonical_symptom = self.symptom_aliases.get(
                matched_phrase,
                matched_phrase
            )

            extracted.append({
                "symptom": canonical_symptom,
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

        self.assign_durations(extracted, doc, clauses)

        # Handle indirect resolution.
        for symptom in extracted:

            if symptom["status"] != "historical":
                continue

            next_clause_index = symptom["_clause_index"] + 1

            if next_clause_index >= len(clauses):
                continue

            next_start, next_end = clauses[next_clause_index]

            next_text = (
                doc[next_start:next_end].text.lower().strip()
            )

            refers_to_previous = re.match(
                r"^(it|this|that)\b",
                next_text
            )

            mentions_resolution = any(
                re.search(
                    r"\b" + re.escape(cue) + r"\b",
                    next_text
                )
                for cue in self.resolution_cues
            )

            if refers_to_previous and mentions_resolution:
                symptom["status"] = "resolved"

        # Remove internal processing information.
        for symptom in extracted:
            symptom.pop("_clause_index", None)

        return {
            "original_text": text,
            "symptoms": extracted
        }

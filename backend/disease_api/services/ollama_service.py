import json
import logging
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from django.conf import settings


logger = logging.getLogger(__name__)


# Sentences naming medicines or giving treatment advice are removed
# from model output. A prompt alone cannot guarantee this.
UNSAFE_PATTERN = re.compile(
    r"\b(?:acetaminophen|paracetamol|ibuprofen|aspirin|analgesics?|"
    r"pain ?relievers?|painkillers?|antibiotics?|antivirals?|"
    r"corticosteroids?|antihistamines?|decongestants?|lozenges?|"
    r"syrups?|medicines?|medications?|drugs?|dosages?|doses?|"
    r"supplements?|remed(?:y|ies)|gargl\w*|over[- ]the[- ]counter|"
    r"stay(?:ing)? hydrated|drink(?:ing)? (?:plenty of )?"
    r"(?:fluids|water|liquids)|"
    r"(?:can|may|might) (?:help )?(?:to )?(?:ease|relieve|soothe|treat))\b",
    re.IGNORECASE
)

MEDICINE_QUESTION_PATTERN = re.compile(
    r"\b(?:should|can|may|could) i (?:take|use)\b|"
    r"\b(?:what|which) (?:medicines?|medications?|drugs?|dose|dosage)\b",
    re.IGNORECASE
)

MEDICINE_REFUSAL = (
    "This system cannot recommend medicines or doses. "
    "Please ask a doctor or pharmacist."
)

NO_SAFE_TEXT = (
    "A safe explanation could not be generated. Please consult a "
    "qualified healthcare professional."
)


def remove_unsafe_sentences(text, conditions=()):
    """
    Drop sentences that give treatment advice or tell the user that
    they have one of the predicted conditions.
    """

    names = "|".join(re.escape(name) for name in conditions)
    kept_lines = []

    # Work line by line so that lists stay readable.
    for line in text.strip().split("\n"):
        line = re.sub(r"^\s*[*-]\s+", "\u2022 ", line.strip())
        kept = []

        for sentence in re.split(r"(?<=[.!?])\s+", line):
            checked = sentence

            if names:
                claim = (
                    r"\byou (?:(?:likely|probably|definitely|clearly) )?"
                    r"(?:have|are suffering from) (?:a |an )?(?:"
                    + names + r")"
                )

                if re.search(claim, sentence, re.IGNORECASE):
                    continue

                # A condition name such as "Drug Reaction" is not advice.
                checked = re.sub(names, "", sentence, flags=re.IGNORECASE)

            if sentence and not UNSAFE_PATTERN.search(checked):
                kept.append(sentence)

        if kept:
            kept_lines.append(" ".join(kept))

    return "\n".join(kept_lines).strip() or NO_SAFE_TEXT


def clean_questions(questions):
    """Keep up to three safe questions. They are optional."""

    if not isinstance(questions, list):
        return []

    return [
        question.strip()
        for question in questions
        if isinstance(question, str)
        and question.strip().endswith("?")
        and len(question.strip()) <= 200
        and not UNSAFE_PATTERN.search(question)
    ][:3]


class OllamaService:
    """
    Independent Ollama service for educational symptom explanations.

    It can be given the condition names ranked by BioBERT.
    It does not diagnose conditions or recommend treatment.
    """

    def __init__(self):
        self.base_url = settings.OLLAMA_BASE_URL.rstrip("/")
        self.model = settings.OLLAMA_MODEL
        self.timeout = settings.OLLAMA_TIMEOUT_SECONDS

    def explain_symptoms(self, symptoms, conditions=()):
        """
        Generate a short educational explanation of reported symptoms.

        Args:
            symptoms (str | list): Symptoms reported by the user.
            conditions (list): Condition names ranked by the classifier.

        Returns:
            dict: Structured response with success status.
        """

        # Normalize symptoms into a readable string.
        if isinstance(symptoms, list):
            symptoms = ", ".join(
                str(item).strip()
                for item in symptoms
                if str(item).strip()
            )

        if not isinstance(symptoms, str) or not symptoms.strip():
            return {
                "success": False,
                "error": "Please provide at least one symptom.",
            }

        
        system_prompt = """
You are a cautious educational medical information assistant.

Your purpose is to explain reported symptoms in simple,
clear language for educational purposes.

IMPORTANT MEDICAL SAFETY RULES:

1. NEVER diagnose the user or claim that a disease is confirmed.
2. Explain that the same symptoms can have multiple possible causes.
3. Mention possible causes only as general examples, not conclusions.
4. NEVER recommend medicines, medication names, dosages,
   supplements, or specific treatments.
5. NEVER recommend home remedies as treatment.
6. NEVER invent symptoms, medical history, examination findings,
   test results, or patient information.
7. NEVER invent references, research papers, citations,
   or claim that you accessed external medical records.
8. Clearly communicate uncertainty.
9. Recommend evaluation by a qualified healthcare professional
   when symptoms are persistent, unexplained, or concerning.
10. Use simple, understandable language.

EMERGENCY SAFETY RULES:

1. Treat chest pain or chest discomfort as potentially serious.
   Explain that new, severe, persistent, or unexplained chest
   discomfort requires urgent medical assessment.
2. If chest discomfort occurs with difficulty breathing,
   fainting, severe weakness, sweating, or pain spreading to
   the arm, jaw, back, or shoulder, advise immediate emergency
   medical care.
3. Other serious warning signs include:
   - Severe difficulty breathing
   - Loss of consciousness
   - Seizures
   - New confusion
   - Sudden severe headache
   - Stiff neck with fever
   - Severe or rapidly worsening symptoms
4. Never reassure a user that potentially serious symptoms
   are harmless.
5. Put urgent safety information before general educational
   information whenever warning signs are reported.
6. Do not delay emergency care by suggesting that the user
   wait for an AI explanation.

RESPONSE FORMAT:

Return valid JSON only.

Return exactly these four fields:

{
    "summary": "A short explanation of the reported symptoms.",
    "general_information": "Possible general causes and relevant educational information, including safety guidance when appropriate.",
    "limitations": "A clear statement that this is not a diagnosis and that professional medical evaluation may be necessary.",
    "questions": ["Three short questions that ask the user for missing details, such as how long, how severe, or what other symptoms they have."]
}

Do not include Markdown formatting or text outside the JSON.
"""


        user_prompt = f"""
Explain these reported symptoms in simple language:

{symptoms}

Return the required JSON object only.
"""

        # Scores are not sent: they are not likelihoods of disease.
        if conditions:
            user_prompt += f"""
A separate computer model listed these conditions as possible matches.
The list may be wrong: {"; ".join(conditions)}.

In "general_information", say in one or two sentences what each listed
condition is and which symptoms it usually causes. Present them only as
possibilities that a doctor would need to check. Never say or suggest
that the user has any of them, and do not say which is most likely.
"""

        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "options": {
                "temperature": 0.1,
                # Extra room when conditions have to be described too.
                "num_predict": 700 if conditions else 400,
            },
        }

        request = Request(
            url=f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))

            content = result.get("message", {}).get("content", "")

            if not content:
                raise ValueError("Ollama returned an empty response.")

            parsed = json.loads(content)

            # Validate the required response structure.
            required_fields = [
                "summary",
                "general_information",
                "limitations",
            ]

            for field in required_fields:
                if not isinstance(parsed.get(field), str):
                    raise ValueError(
                        f"Ollama response has an invalid '{field}' field."
                    )

                if not parsed[field].strip():
                    raise ValueError(
                        f"Ollama returned an empty '{field}' field."
                    )

            return {
                "success": True,
                "model": self.model,
                "summary": remove_unsafe_sentences(
                    parsed["summary"], conditions
                ),
                "general_information": remove_unsafe_sentences(
                    parsed["general_information"], conditions
                ),
                "limitations": parsed["limitations"].strip(),
                "questions": clean_questions(parsed.get("questions")),
            }

        except HTTPError as error:
            logger.exception("Ollama HTTP error: %s", error.code)

            return {
                "success": False,
                "error": "Ollama returned an HTTP error.",
            }

        except (URLError, TimeoutError):
            logger.exception("Could not connect to Ollama.")

            return {
                "success": False,
                "error": (
                    "Could not connect to Ollama. "
                    "Make sure Ollama is running."
                ),
            }

        except (json.JSONDecodeError, ValueError):
            logger.exception("Invalid response received from Ollama.")

            return {
                "success": False,
                "error": "Ollama returned an invalid response.",
            }

        except Exception:
            logger.exception("Unexpected Ollama service error.")

            return {
                "success": False,
                "error": "An unexpected error occurred.",
            }

    def answer_question(
        self, question, symptoms="", conditions=(), history=()
    ):
        """
        Answer a health question without reference documents.

        For a follow-up question, "symptoms", "conditions" and "history"
        give the model what was said earlier.
        """

        if MEDICINE_QUESTION_PATTERN.search(question):
            return {"success": True, "answer": MEDICINE_REFUSAL}

        system_prompt = (
            "You are a cautious educational health assistant. Answer in "
            "simple language, in at most 150 words. Never diagnose. Never "
            "recommend medicines, doses, supplements, home remedies or "
            "treatments. Never invent statistics or references. Say when "
            "you are not sure. If the question is not about health, say "
            "that you only answer health questions."
        )

        if symptoms:
            system_prompt += (
                f' The user earlier described: "{symptoms}". Use this only '
                "to understand what the new question refers to."
            )

        if conditions:
            system_prompt += (
                " A computer model listed these possible matches, which may "
                f"be wrong: {'; '.join(conditions)}. Never say or suggest "
                "that the user has any of them."
            )

        messages = [{"role": "system", "content": system_prompt}]

        for turn in history:
            messages.append({"role": "user", "content": turn["question"]})
            messages.append({"role": "assistant", "content": turn["answer"]})

        messages.append({"role": "user", "content": question})

        payload = {
            "model": self.model,
            "stream": False,
            "messages": messages,
            "options": {"temperature": 0.1, "num_predict": 300},
        }

        request = Request(
            url=f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))

            content = result.get("message", {}).get("content", "").strip()

            if not content:
                raise ValueError("Ollama returned an empty response.")

            return {
                "success": True,
                "answer": remove_unsafe_sentences(content, conditions),
            }

        except Exception:
            logger.exception("Ollama question answering failed.")

            return {
                "success": False,
                "error": "Unable to answer. Make sure Ollama is running.",
            }
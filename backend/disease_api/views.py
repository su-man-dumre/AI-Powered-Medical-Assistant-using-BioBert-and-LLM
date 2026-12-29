import logging
import re

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.permissions import IsAuthenticated
from rest_framework import status

from .services.biobert_service import BioBERTService
from .services.nlp_service import NLPService
from .services.emergency_service import EmergencyScreeningService
from .services.ollama_service import OllamaService
from .services.self_care import get_self_care

logger = logging.getLogger(__name__)


# --------------------------------------------------
# BREATHING EMERGENCY CHECK
# --------------------------------------------------

BREATHING_PATTERN = re.compile(
    r"\b(?:"
    r"(?:difficulty|trouble|problems?) (?:in )?breathing|"
    r"(?:difficult|hard) to breathe|"
    r"(?:can't|cant|cannot|can not|unable to|struggling to) breathe?|"
    r"shortness of breath|short of breath|breathless(?:ness)?|"
    r"breathing difficult(?:y|ies)"
    r")\b",
    re.IGNORECASE
)

NEGATION_PATTERN = re.compile(
    r"\b(?:no|not|without|denies|don't have|do not have)"
    r"(?:\s+(?:any|a|the|much|having|experiencing))*\s*$",
    re.IGNORECASE
)


def has_breathing_emergency(text):
    text = text.replace("\u2019", "'")

    return any(
        not NEGATION_PATTERN.search(text[:match.start()])
        for match in BREATHING_PATTERN.finditer(text)
    )


def screen_for_emergency(text):
    """Run the existing emergency service and supplementary breathing check."""

    result = get_emergency_service().screen(text)

    if (
        has_breathing_emergency(text)
        and not result.get("emergency_detected", False)
    ):
        result = {
            **result,
            "emergency_detected": True,
            "emergency_level": "emergency",
            "message": (
                "Difficulty breathing can be an emergency. Seek "
                "emergency medical care immediately or contact local "
                "emergency services."
            )
        }

    return result


# Informational questions such as "What causes slurred speech?"
GENERAL_QUESTION_PATTERN = re.compile(
    r"^\s*(?:what|how|why|when|which|who|is|are|does|do|can|"
    r"explain|define|describe|tell me about)\b",
    re.IGNORECASE
)

FIRST_PERSON_PATTERN = re.compile(
    r"\b(?:i|i'm|i've|im|my|me|he|she|his|her)\b",
    re.IGNORECASE
)

CRISIS_DISCLAIMER = (
    "This assistant cannot provide crisis care. Please contact a "
    "person who can help you now."
)


# Parts of a description that deny a symptom, such as "no fever".
DENIED_PART_PATTERN = re.compile(
    r"^\s*(?:(?:and|but)\s+)?(?:i\s+)?(?:(?:have|had|am having)\s+no|"
    r"(?:do not|don't|dont) have|not having|no|without)\b",
    re.IGNORECASE
)


def prepare_model_input(text):
    """
    Give BioBERT the user's own words, as it was trained on full
    descriptions, leaving out parts that deny a symptom.
    """

    parts = re.split(r"(?<=[.;!?,])\s+|\s+(?=but\b|without\b)", text)

    kept = [
        part for part in parts
        if not DENIED_PART_PATTERN.search(part)
    ]

    return " ".join(kept).strip(" ,;") or text


def read_follow_up_context(data):
    """
    Read what was said earlier, sent by the browser with a follow-up
    question. It is not trusted, so its size and shape are limited.
    """

    symptoms = data.get("context_symptoms")
    symptoms = symptoms.strip()[:1000] if isinstance(symptoms, str) else ""

    conditions = data.get("context_conditions")
    conditions = [
        name.strip()[:100]
        for name in (conditions if isinstance(conditions, list) else [])
        if isinstance(name, str) and name.strip()
    ][:3]

    history = data.get("history")
    history = [
        {
            "question": turn["question"][:500],
            "answer": turn["answer"][:1500],
        }
        for turn in (history if isinstance(history, list) else [])
        if isinstance(turn, dict)
        and isinstance(turn.get("question"), str)
        and isinstance(turn.get("answer"), str)
    ][-3:]

    return {
        "symptoms": symptoms,
        "conditions": conditions,
        "history": history,
    }


# Low-ranked matches are often unrelated, and asking the language
# model to describe them invites it to invent a connection.
MIN_EXPLAINED_SCORE = 0.05


def conditions_to_explain(predictions):
    """The top match, plus up to two more with a meaningful score."""

    return [
        item["disease"]
        for index, item in enumerate(predictions[:3])
        if index == 0 or item["score"] >= MIN_EXPLAINED_SCORE
    ]


# --------------------------------------------------
# SERVICE INSTANCES
# --------------------------------------------------

biobert_service = None
nlp_service = None
emergency_service = None


def get_biobert_service():
    global biobert_service

    if biobert_service is None:
        biobert_service = BioBERTService()

    return biobert_service


def get_nlp_service():
    global nlp_service

    if nlp_service is None:
        nlp_service = NLPService()

    return nlp_service


def get_emergency_service():
    global emergency_service

    if emergency_service is None:
        emergency_service = EmergencyScreeningService()

    return emergency_service


# --------------------------------------------------
# DISEASE PREDICTION API
# --------------------------------------------------

class DiseasePredictionView(APIView):

    permission_classes = [IsAuthenticated]

    def post(self, request):

        # --------------------------------------------------
        # STEP 1: INPUT VALIDATION
        # --------------------------------------------------

        mode = request.data.get("mode", "symptom")

        if mode not in {"symptom", "question"}:
            return Response(
                {
                    "success": False,
                    "error": "Invalid mode. Use 'symptom' or 'question'.",
                    "predictions": []
                },
                status=status.HTTP_400_BAD_REQUEST
            )

        symptoms = (
            request.data.get("symptoms")
            or request.data.get("question")
            or request.data.get("text")
        )

        if not isinstance(symptoms, str) or not symptoms.strip():
            return Response(
                {
                    "success": False,
                    "error": (
                        "Please provide a valid symptom description."
                        if mode == "symptom"
                        else "Please provide a valid question."
                    ),
                    "predictions": []
                },
                status=status.HTTP_400_BAD_REQUEST
            )

        symptoms = symptoms.strip()

        if len(symptoms) > 5000:
            return Response(
                {
                    "success": False,
                    "error": "Input is too long. Maximum 5000 characters.",
                    "predictions": []
                },
                status=status.HTTP_400_BAD_REQUEST
            )

        try:

            # --------------------------------------------------
            # QUESTION MODE
            # --------------------------------------------------

            if mode == "question":

                # ----------------------------------------------
                # STEP 2: SAFETY SCREENING
                # ----------------------------------------------
                # Every question is screened. Only clearly general
                # questions may skip the physical warning signs;
                # self-harm wording is never skipped.

                emergency_result = screen_for_emergency(symptoms)

                is_crisis = (
                    emergency_result.get("emergency_level") == "crisis"
                )

                is_general_question = bool(
                    GENERAL_QUESTION_PATTERN.search(symptoms)
                    and not FIRST_PERSON_PATTERN.search(symptoms)
                )

                if is_crisis or not is_general_question:

                    if (
                        emergency_result.get("emergency_detected", False)
                        or emergency_result.get("safety_review_required", False)
                    ):

                        is_emergency = emergency_result.get(
                            "emergency_detected", False
                        )

                        logger.warning(
                            "Question requires safety "
                            "screening. Routine answer generation skipped."
                        )

                        return Response(
                            {
                                "success": True,
                                "mode": "question",
                                "original_text": symptoms,

                                "emergency_detected": is_emergency,
                                "safety_review_required": emergency_result.get(
                                    "safety_review_required", False
                                ),
                                "prediction_skipped": True,

                                "emergency_level": emergency_result.get(
                                    "emergency_level"
                                ),

                                "warning_signs": emergency_result.get(
                                    "warning_signs", []
                                ),

                                "safety_review_signs": emergency_result.get(
                                    "safety_review_signs", []
                                ),

                                "historical_warning_signs": emergency_result.get(
                                    "historical_warning_signs", []
                                ),

                                "resolved_warning_signs": emergency_result.get(
                                    "resolved_warning_signs", []
                                ),

                                "message": emergency_result.get("message"),

                                "predictions": [],
                                "answer": None,
                                "medical_explanation": None,

                                "disclaimer": CRISIS_DISCLAIMER if is_crisis else (
                                    "This automated screening is not a "
                                    "medical diagnosis and cannot determine "
                                    "whether a person is medically safe. "
                                    "Seek immediate medical attention for "
                                    "emergency warning signs. Historical or "
                                    "resolved symptoms may also require "
                                    "professional assessment."
                                )
                            },
                            status=status.HTTP_200_OK
                        )

                # ----------------------------------------------
                # STEP 3: ANSWER WITH THE LOCAL MODEL
                # ----------------------------------------------

                result = OllamaService().answer_question(
                    symptoms,
                    **read_follow_up_context(request.data)
                )
                answer = result.get("answer")

                return Response(
                    {
                        "success": True,
                        "mode": "question",
                        "original_text": symptoms,

                        "prediction_skipped": True,
                        "emergency_detected": False,
                        "safety_review_required": False,

                        "predictions": [],

                        "answer": answer,
                        "medical_explanation": answer,
                        "explanation_status": (
                            "success" if answer else "unavailable"
                        ),

                        "disclaimer": (
                            "This answer was generated by a local AI model "
                            "without checked reference sources. It may be "
                            "wrong or incomplete. It is not a medical "
                            "diagnosis or a substitute for professional "
                            "medical advice."
                        )
                    },
                    status=status.HTTP_200_OK
                )

            # --------------------------------------------------
            # SYMPTOM MODE: EXISTING BIOBERT + OLLAMA WORKFLOW
            # --------------------------------------------------

            # --------------------------------------------------
            # STEP 6: EMERGENCY SCREENING
            # --------------------------------------------------

            emergency_result = screen_for_emergency(symptoms)

            current_warning_signs = emergency_result.get(
                "warning_signs", []
            )

            historical_warning_signs = emergency_result.get(
                "historical_warning_signs", []
            )

            resolved_warning_signs = emergency_result.get(
                "resolved_warning_signs", []
            )

            safety_review_required = emergency_result.get(
                "safety_review_required", False
            )

            # --------------------------------------------------
            # STEP 7: CURRENT EMERGENCY
            # --------------------------------------------------

            if emergency_result.get("emergency_detected", False):

                logger.warning(
                    "Current emergency warning detected."
                )

                return Response(
                    {
                        "success": True,
                        "original_text": symptoms,

                        "emergency_detected": True,
                        "safety_review_required": safety_review_required,
                        "prediction_skipped": True,

                        "emergency_level": emergency_result.get(
                            "emergency_level"
                        ),

                        "warning_signs": current_warning_signs,
                        "historical_warning_signs": historical_warning_signs,
                        "resolved_warning_signs": resolved_warning_signs,

                        "message": emergency_result.get("message"),

                        "extracted_symptoms": [],
                        "model_input": None,
                        "predictions": [],

                        "disclaimer": CRISIS_DISCLAIMER if (
                            emergency_result.get("emergency_level") == "crisis"
                        ) else (
                            "This automated screening is not a medical "
                            "diagnosis and cannot rule out an emergency. "
                            "Seek immediate medical attention when "
                            "experiencing emergency warning signs."
                        )
                    },
                    status=status.HTTP_200_OK
                )

            # --------------------------------------------------
            # STEP 8: SAFETY REVIEW REQUIRED
            # --------------------------------------------------

            if safety_review_required:

                logger.warning(
                    "Safety review required. Routine BioBERT "
                    "prediction skipped."
                )

                return Response(
                    {
                        "success": True,
                        "original_text": symptoms,

                        "emergency_detected": False,
                        "safety_review_required": True,
                        "prediction_skipped": True,

                        "emergency_level": emergency_result.get(
                            "emergency_level",
                            "review"
                        ),

                        "warning_signs": current_warning_signs,

                        "safety_review_signs": emergency_result.get(
                            "safety_review_signs",
                            []
                        ),

                        "historical_warning_signs": historical_warning_signs,
                        "resolved_warning_signs": resolved_warning_signs,

                        "message": emergency_result.get("message"),

                        "extracted_symptoms": [],
                        "model_input": None,
                        "predictions": [],

                        "disclaimer": (
                            "This automated screening is not a "
                            "medical diagnosis and cannot determine "
                            "whether a person is medically safe. "
                            "Historical or resolved symptoms may "
                            "still require professional assessment. "
                            "Seek emergency medical care if symptoms "
                            "are severe, worsening, or return with "
                            "emergency warning signs."
                        )
                    },
                    status=status.HTTP_200_OK
                )

            # --------------------------------------------------
            # STEP 9: NLP SYMPTOM EXTRACTION
            # --------------------------------------------------

            nlp = get_nlp_service()
            nlp_result = nlp.extract_symptoms(symptoms)

            extracted_symptoms = nlp_result.get("symptoms", [])

            # Only currently present symptoms are sent to BioBERT.

            usable_symptoms = [
                item["symptom"]
                for item in extracted_symptoms
                if item.get("status") == "present"
                and item.get("symptom")
            ]

            normalized_symptoms = list(
                dict.fromkeys(usable_symptoms)
            )

            # --------------------------------------------------
            # STEP 10: NO CURRENT SYMPTOMS
            # --------------------------------------------------

            if not normalized_symptoms:

                return Response(
                    {
                        "success": False,
                        "original_text": symptoms,

                        "emergency_detected": False,
                        "safety_review_required": False,
                        "prediction_skipped": True,

                        "error": (
                            "No currently present symptoms were "
                            "recognized. Please describe your "
                            "symptoms more clearly."
                        ),

                        "extracted_symptoms": extracted_symptoms,
                        "model_input": None,
                        "predictions": [],

                        "disclaimer": (
                            "This system recognizes a limited set "
                            "of symptoms and may not identify every "
                            "symptom in your description."
                        )
                    },
                    status=status.HTTP_400_BAD_REQUEST
                )

            # --------------------------------------------------
            # STEP 11: PREPARE BIOBERT INPUT
            # --------------------------------------------------

            model_input = prepare_model_input(symptoms)

            # --------------------------------------------------
            # STEP 12: BIOBERT PREDICTION
            # --------------------------------------------------

            service = get_biobert_service()

            predictions = service.predict(
                model_input,
                top_k=5
            )

            # --------------------------------------------------
            # STEP 13: HANDLE EMPTY PREDICTIONS
            # --------------------------------------------------

            if not predictions:

                logger.error(
                    "BioBERT returned an empty prediction list."
                )

                return Response(
                    {
                        "success": False,
                        "original_text": symptoms,

                        "emergency_detected": False,
                        "safety_review_required": False,
                        "prediction_skipped": False,

                        "error": (
                            "Unable to generate predictions. "
                            "Please try again."
                        ),

                        "extracted_symptoms": extracted_symptoms,
                        "model_input": model_input,
                        "predictions": []
                    },
                    status=status.HTTP_500_INTERNAL_SERVER_ERROR
                )

            # --------------------------------------------------
            # STEP 14: OLLAMA EXPLANATION
            # --------------------------------------------------

            # Predictions are still returned if Ollama is unavailable.
            explanation = OllamaService().explain_symptoms(
                symptoms,
                conditions=conditions_to_explain(predictions)
            )

            medical_explanation = None

            if explanation.get("success"):
                medical_explanation = (
                    f"{explanation['summary']}\n\n"
                    f"{explanation['general_information']}"
                )

            # --------------------------------------------------
            # STEP 15: SYMPTOM MODE SUCCESS RESPONSE
            # --------------------------------------------------

            return Response(
                {
                    "success": True,
                    "original_text": symptoms,

                    "emergency_detected": False,
                    "safety_review_required": False,
                    "prediction_skipped": False,

                    "extracted_symptoms": extracted_symptoms,
                    "model_input": model_input,

                    "predictions": predictions,

                    "medical_explanation": medical_explanation,
                    "explanation_status": (
                        "success" if medical_explanation else "unavailable"
                    ),
                    "follow_up_questions": explanation.get("questions", []),
                    "self_care": get_self_care(normalized_symptoms),

                    "disclaimer": (
                        "These are preliminary AI-generated predictions, "
                        "not a medical diagnosis. Model scores are not "
                        "calibrated probabilities of having a disease. "
                        "The explanation comes from a local AI model "
                        "without checked reference sources; it does "
                        "not confirm any predicted condition. Consult a "
                        "qualified healthcare professional for medical "
                        "advice."
                    )
                },
                status=status.HTTP_200_OK
            )

        except ValueError as error:

            logger.warning(
                "Prediction validation failed: %s",
                error
            )

            return Response(
                {
                    "success": False,
                    "error": str(error),
                    "predictions": []
                },
                status=status.HTTP_400_BAD_REQUEST
            )

        except Exception:

            logger.exception(
                "Unexpected error during request processing."
            )

            return Response(
                {
                    "success": False,
                    "error": (
                        "An internal error occurred while "
                        "processing your request. Please try again."
                    ),
                    "predictions": []
                },
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


# --------------------------------------------------
# INDEPENDENT OLLAMA FRONTEND TEST API
# --------------------------------------------------

class OllamaTestView(APIView):

    permission_classes = [IsAuthenticated]

    def post(self, request):

        symptoms = request.data.get("symptoms")

        # --------------------------------------------------
        # STEP 1: INPUT VALIDATION
        # --------------------------------------------------

        if not isinstance(symptoms, (str, list)):
            return Response(
                {
                    "success": False,
                    "error": "Symptoms must be a string or a list."
                },
                status=status.HTTP_400_BAD_REQUEST
            )

        if isinstance(symptoms, str):

            symptoms = symptoms.strip()

            if not symptoms:
                return Response(
                    {
                        "success": False,
                        "error": "Please provide at least one symptom."
                    },
                    status=status.HTTP_400_BAD_REQUEST
                )

            if len(symptoms) > 1000:
                return Response(
                    {
                        "success": False,
                        "error": "Maximum 1000 characters allowed."
                    },
                    status=status.HTTP_400_BAD_REQUEST
                )

        elif isinstance(symptoms, list):

            if (
                not symptoms
                or len(symptoms) > 20
                or any(
                    not isinstance(item, str) or len(item) > 200
                    for item in symptoms
                )
            ):
                return Response(
                    {
                        "success": False,
                        "error": "Invalid symptom list."
                    },
                    status=status.HTTP_400_BAD_REQUEST
                )

            symptoms = ", ".join(
                item.strip()
                for item in symptoms
                if item.strip()
            )

            if not symptoms:
                return Response(
                    {
                        "success": False,
                        "error": "Please provide at least one symptom."
                    },
                    status=status.HTTP_400_BAD_REQUEST
                )

            if len(symptoms) > 1000:
                return Response(
                    {
                        "success": False,
                        "error": "Maximum 1000 characters allowed."
                    },
                    status=status.HTTP_400_BAD_REQUEST
                )

        try:

            # --------------------------------------------------
            # STEP 2: REUSE EXISTING EMERGENCY SCREENING
            # --------------------------------------------------

            emergency_result = screen_for_emergency(symptoms)

            emergency_detected = emergency_result.get(
                "emergency_detected", False
            )

            safety_review_required = emergency_result.get(
                "safety_review_required", False
            )

            # --------------------------------------------------
            # STEP 3: SKIP OLLAMA IF SAFETY SCREENING TRIGGERS
            # --------------------------------------------------

            if emergency_detected or safety_review_required:

                logger.warning(
                    "Ollama generation skipped because "
                    "medical safety screening was triggered."
                )

                if emergency_detected:

                    summary = emergency_result.get(
                        "message",
                        "A potential emergency warning sign was detected."
                    )

                    general_information = (
                        "Do not wait for an AI-generated explanation. "
                        "Seek emergency medical care immediately or "
                        "contact local emergency services."
                    )

                else:

                    summary = emergency_result.get(
                        "message",
                        "A warning sign requiring medical assessment was identified."
                    )

                    general_information = (
                        "A warning sign requiring medical assessment "
                        "was identified. Contact a qualified healthcare "
                        "professional promptly. If symptoms become severe "
                        "or worsen, seek emergency medical care."
                    )

                limitations = (
                    "This automated screening is not a medical "
                    "diagnosis and cannot determine whether a "
                    "person is medically safe. It may miss warning "
                    "signs or incorrectly identify them."
                )

                if emergency_result.get("emergency_level") == "crisis":
                    general_information = CRISIS_DISCLAIMER

                return Response(
                    {
                        "success": True,
                        "model": "Medical Safety Screening",

                        "summary": summary,

                        "general_information": general_information,

                        "limitations": limitations,

                        "emergency_detected": emergency_detected,
                        "safety_review_required": safety_review_required,

                        "emergency_level": emergency_result.get(
                            "emergency_level"
                        ),

                        "warning_signs": emergency_result.get(
                            "warning_signs", []
                        ),

                        "safety_review_signs": emergency_result.get(
                            "safety_review_signs", []
                        ),

                        "historical_warning_signs": emergency_result.get(
                            "historical_warning_signs", []
                        ),

                        "resolved_warning_signs": emergency_result.get(
                            "resolved_warning_signs", []
                        ),

                        "prediction_skipped": True,
                        "ollama_skipped": True
                    },
                    status=status.HTTP_200_OK
                )

            # --------------------------------------------------
            # STEP 4: GENERATE OLLAMA EXPLANATION
            # --------------------------------------------------

            service = OllamaService()

            result = service.explain_symptoms(symptoms)

            if not result.get("success"):

                return Response(
                    result,
                    status=status.HTTP_503_SERVICE_UNAVAILABLE
                )

            # --------------------------------------------------
            # STEP 5: NORMAL OLLAMA RESPONSE
            # --------------------------------------------------

            result["emergency_detected"] = False
            result["safety_review_required"] = False
            result["prediction_skipped"] = False
            result["ollama_skipped"] = False

            return Response(
                result,
                status=status.HTTP_200_OK
            )

        except Exception:

            logger.exception(
                "Ollama test API failed."
            )

            return Response(
                {
                    "success": False,
                    "error": "Unable to generate an explanation."
                },
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )
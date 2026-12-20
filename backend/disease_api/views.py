
import logging
import re

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.permissions import AllowAny
from rest_framework import status

from .services.biobert_service import BioBERTService
from .services.nlp_service import NLPService
from .services.emergency_service import EmergencyScreeningService
from .services.rag_service import RAGService


logger = logging.getLogger(__name__)


# --------------------------------------------------
# PERSONAL HEALTH QUESTION DETECTION
# --------------------------------------------------

PERSONAL_HEALTH_PATTERN = re.compile(
    r"\b(?:"
    r"i have|i've got|i am experiencing|i'm experiencing|"
    r"i feel|i am feeling|i'm feeling|"
    r"i've been|i think i'm having|"
    r"if i have|if i am experiencing|"
    r"my symptoms|my chest|my breathing|my pain|"
    r"my condition|my health|"
    r"my child|my father|my mother|my dad|my mom|"
    r"my husband|my wife|my son|my daughter|"
    r"my friend|my family member"
    r")\b",
    re.IGNORECASE
)


# --------------------------------------------------
# SERVICE INSTANCES
# --------------------------------------------------

biobert_service = None
nlp_service = None
emergency_service = None
rag_service = None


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


def get_rag_service():
    global rag_service

    if rag_service is None:
        rag_service = RAGService()

    return rag_service


# --------------------------------------------------
# DISEASE PREDICTION API
# --------------------------------------------------

class DiseasePredictionView(APIView):

    permission_classes = [AllowAny]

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
            # QUESTION MODE: DIRECT RAG
            # --------------------------------------------------

            if mode == "question":

                is_personal_health_report = bool(
                    PERSONAL_HEALTH_PATTERN.search(symptoms)
                )

                # ----------------------------------------------
                # STEP 2: SAFETY SCREENING FOR PERSONAL REPORTS
                # ----------------------------------------------

                if is_personal_health_report:

                    emergency = get_emergency_service()
                    emergency_result = emergency.screen(symptoms)

                    if (
                        emergency_result["emergency_detected"]
                        or emergency_result.get("safety_review_required")
                    ):

                        is_emergency = emergency_result[
                            "emergency_detected"
                        ]

                        logger.warning(
                            "Personal health question requires safety "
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
                                "medical_sources": [],

                                "disclaimer": (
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
                # STEP 3: SELECT KNOWLEDGE SOURCE TYPE
                # ----------------------------------------------

                answer_type = (
                    "medical"
                    if is_personal_health_report
                    else "general"
                )

                # ----------------------------------------------
                # STEP 4: RETRIEVE AND GENERATE ANSWER
                # ----------------------------------------------

                try:

                    rag = get_rag_service()

                    rag_result = rag.answer_question(
                        symptoms,
                        answer_type=answer_type
                    )

                    answer = rag_result.get("answer")
                    sources = rag_result.get("sources", [])

                    rag_status = (
                        "success"
                        if rag_result.get("evidence_found")
                        else "no_relevant_evidence"
                    )

                except Exception:

                    logger.exception(
                        "RAG question-answering failed."
                    )

                    answer = (
                        "Unable to generate an answer right now. "
                        "Please try again."
                    )

                    sources = []
                    rag_status = "unavailable"

                # ----------------------------------------------
                # STEP 5: QUESTION MODE RESPONSE
                # ----------------------------------------------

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
                        "medical_sources": sources,
                        "rag_status": rag_status,

                        "disclaimer": (
                            "This answer is educational information "
                            "generated from retrieved reference material. "
                            "User-provided documents may be incomplete or "
                            "unverified. It is not a medical diagnosis or "
                            "a substitute for professional medical advice."
                        )
                    },
                    status=status.HTTP_200_OK
                )

            # --------------------------------------------------
            # SYMPTOM MODE: EXISTING BIOBERT + RAG WORKFLOW
            # --------------------------------------------------

            # --------------------------------------------------
            # STEP 6: EMERGENCY SCREENING
            # --------------------------------------------------

            emergency = get_emergency_service()
            emergency_result = emergency.screen(symptoms)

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

            if emergency_result["emergency_detected"]:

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

                        "emergency_level": emergency_result[
                            "emergency_level"
                        ],

                        "warning_signs": current_warning_signs,
                        "historical_warning_signs": historical_warning_signs,
                        "resolved_warning_signs": resolved_warning_signs,

                        "message": emergency_result["message"],

                        "extracted_symptoms": [],
                        "model_input": None,
                        "predictions": [],

                        "disclaimer": (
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

            usable_symptoms = [
                item["symptom"]
                for item in extracted_symptoms
                if item.get("status") in {"present", "conditional"}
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

            model_input = " ".join(normalized_symptoms)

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
            # STEP 14: RAG MEDICAL EXPLANATION
            # --------------------------------------------------

            medical_explanation = None
            medical_sources = []
            rag_status = "unavailable"

            try:

                rag = get_rag_service()

                rag_query = (
                    "Explain general medical information relevant "
                    "to these reported symptoms: "
                    f"{model_input}. "
                    "Discuss relevant information found in the "
                    "medical evidence without making a diagnosis."
                )

                rag_result = rag.answer_question(
                    rag_query,
                    answer_type="medical"
                )

                medical_explanation = rag_result.get("answer")
                medical_sources = rag_result.get("sources", [])

                if rag_result.get("evidence_found"):
                    rag_status = "success"
                else:
                    rag_status = "no_relevant_evidence"

            except Exception:

                logger.exception(
                    "RAG explanation generation failed. "
                    "Returning BioBERT predictions without explanation."
                )

                medical_explanation = None
                medical_sources = []
                rag_status = "unavailable"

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
                    "medical_sources": medical_sources,
                    "rag_status": rag_status,

                    "disclaimer": (
                        "These are preliminary AI-generated predictions, "
                        "not a medical diagnosis. Model scores are not "
                        "calibrated probabilities of having a disease. "
                        "The medical explanation is educational and "
                        "based on retrieved reference material; it does "
                        "not confirm any predicted condition. Consult a "
                        "qualified healthcare professional for medical "
                        "advice."
                    )
                },
                status=status.HTTP_200_OK
            )

        # --------------------------------------------------
        # STEP 16: VALIDATION ERRORS
        # --------------------------------------------------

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

        # --------------------------------------------------
        # STEP 17: UNEXPECTED ERRORS
        # --------------------------------------------------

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

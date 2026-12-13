
import logging

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.permissions import AllowAny
from rest_framework import status

from .services.biobert_service import BioBERTService
from .services.nlp_service import NLPService
from .services.emergency_service import EmergencyScreeningService


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logger = logging.getLogger(__name__)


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

    permission_classes = [AllowAny]

    def post(self, request):

        # --------------------------------------------------
        # STEP 1: INPUT VALIDATION
        # --------------------------------------------------

        symptoms = request.data.get("symptoms")

        if not isinstance(symptoms, str) or not symptoms.strip():

            return Response(
                {
                    "success": False,
                    "error": "Please provide a valid symptom description.",
                    "predictions": []
                },
                status=status.HTTP_400_BAD_REQUEST
            )

        symptoms = symptoms.strip()

        if len(symptoms) > 5000:

            return Response(
                {
                    "success": False,
                    "error": (
                        "Symptom description is too long. "
                        "Maximum 5000 characters."
                    ),
                    "predictions": []
                },
                status=status.HTTP_400_BAD_REQUEST
            )

        try:

            # --------------------------------------------------
            # STEP 2: EMERGENCY SCREENING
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
                "safety_review_required",
                False
            )

            # --------------------------------------------------
            # STEP 3: CURRENT EMERGENCY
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
            # STEP 4: SAFETY REVIEW REQUIRED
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

                        # Preserve the classification from the
                        # emergency screening service.
                        "emergency_level": emergency_result.get(
                            "emergency_level",
                            "review"
                        ),

                        # Current emergency warnings.
                        "warning_signs": current_warning_signs,

                        # Current, historical, and resolved
                        # safety-review findings.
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
            # STEP 5: NLP SYMPTOM EXTRACTION
            # --------------------------------------------------

            nlp = get_nlp_service()

            nlp_result = nlp.extract_symptoms(symptoms)

            extracted_symptoms = nlp_result.get("symptoms", [])

            # Only present and conditional symptoms are eligible
            # for routine BioBERT prediction.

            usable_symptoms = [
                item["symptom"]
                for item in extracted_symptoms
                if item.get("status") in {"present", "conditional"}
                and item.get("symptom")
            ]

            # Remove duplicates while preserving order.

            normalized_symptoms = list(
                dict.fromkeys(usable_symptoms)
            )

            # --------------------------------------------------
            # STEP 6: NO CURRENT SYMPTOMS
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
            # STEP 7: PREPARE BIOBERT INPUT
            # --------------------------------------------------

            model_input = " ".join(normalized_symptoms)

            # --------------------------------------------------
            # STEP 8: BIOBERT V2 PREDICTION
            # --------------------------------------------------

            service = get_biobert_service()

            predictions = service.predict(
                model_input,
                top_k=5
            )

            # --------------------------------------------------
            # STEP 9: HANDLE EMPTY PREDICTIONS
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
            # STEP 10: SUCCESS RESPONSE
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

                    "disclaimer": (
                        "These are preliminary AI-generated predictions, "
                        "not a medical diagnosis. Model scores are not "
                        "calibrated probabilities of having a disease. "
                        "Consult a qualified healthcare professional "
                        "for medical advice."
                    )
                },
                status=status.HTTP_200_OK
            )

        # --------------------------------------------------
        # STEP 11: VALIDATION ERRORS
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
        # STEP 12: UNEXPECTED ERRORS
        # --------------------------------------------------

        except Exception:

            logger.exception(
                "Unexpected error during disease prediction."
            )

            return Response(
                {
                    "success": False,
                    "error": (
                        "An internal error occurred while "
                        "generating predictions. Please try again."
                    ),
                    "predictions": []
                },
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )

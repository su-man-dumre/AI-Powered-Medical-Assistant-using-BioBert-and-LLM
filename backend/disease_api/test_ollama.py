import json
from unittest.mock import MagicMock, patch

from django.test import SimpleTestCase
from rest_framework.test import APIClient

from .services.ollama_service import OllamaService

URLOPEN = "disease_api.services.ollama_service.urlopen"


def fake_reply(content):
    """Stand in for Ollama so the tests run without it."""
    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps(
        {"message": {"content": content}}
    ).encode("utf-8")
    return response


class OllamaTests(SimpleTestCase):

    def test_medicine_questions_are_refused(self):
        with patch(URLOPEN) as urlopen:
            result = OllamaService().answer_question(
                "Which medicine should I use for fever?"
            )
        self.assertIn("cannot recommend", result["answer"])
        urlopen.assert_not_called()

    def test_medicine_advice_is_removed(self):
        reply = fake_reply("Fever has many causes. Take paracetamol.")
        with patch(URLOPEN, return_value=reply):
            result = OllamaService().answer_question("What causes fever?")
        self.assertEqual(result["answer"], "Fever has many causes.")

    def test_question_mode_uses_ollama(self):
        reply = fake_reply("Fever is a raised body temperature.")
        with patch(URLOPEN, return_value=reply):
            data = APIClient().post(
                "/api/predict/",
                {"mode": "question", "question": "What is fever?"},
                format="json",
            ).json()
        self.assertEqual(data["explanation_status"], "success")

    def test_predictions_survive_when_ollama_is_off(self):
        nlp, biobert = MagicMock(), MagicMock()
        nlp.extract_symptoms.return_value = {
            "symptoms": [{"symptom": "cough", "status": "present"}]
        }
        biobert.predict.return_value = [
            {"label_id": 1, "disease": "Example", "score": 0.5}
        ]
        with patch("disease_api.views.get_nlp_service", return_value=nlp), \
                patch("disease_api.views.get_biobert_service",
                      return_value=biobert), \
                patch(URLOPEN, side_effect=TimeoutError):
            data = APIClient().post(
                "/api/predict/",
                {"mode": "symptom", "symptoms": "I have a mild cough"},
                format="json",
            ).json()
        self.assertEqual(len(data["predictions"]), 1)
        self.assertEqual(data["explanation_status"], "unavailable")

    def test_biobert_receives_the_full_description(self):
        nlp, biobert = MagicMock(), MagicMock()
        nlp.extract_symptoms.return_value = {
            "symptoms": [{"symptom": "cough", "status": "present"}]
        }
        biobert.predict.return_value = [
            {"label_id": 1, "disease": "Example", "score": 0.5}
        ]
        text = "I have had a dry cough for two weeks, no fever"
        with patch("disease_api.views.get_nlp_service", return_value=nlp), \
                patch("disease_api.views.get_biobert_service",
                      return_value=biobert), \
                patch(URLOPEN, side_effect=TimeoutError):
            APIClient().post(
                "/api/predict/",
                {"mode": "symptom", "symptoms": text},
                format="json",
            )
        biobert.predict.assert_called_once_with(
            "I have had a dry cough for two weeks", top_k=5
        )

    def test_condition_names_are_sent_without_scores(self):
        reply = fake_reply(json.dumps({
            "summary": "You report a rash.",
            "general_information": "Drug Reaction can cause a rash. "
                                   "You have Dengue. You may need tests.",
            "limitations": "This is not a diagnosis.",
        }))
        with patch(URLOPEN, return_value=reply) as urlopen:
            result = OllamaService().explain_symptoms(
                "I have a rash", conditions=["Drug Reaction", "Dengue"]
            )
        sent = json.loads(urlopen.call_args[0][0].data)
        self.assertIn("Drug Reaction; Dengue", sent["messages"][1]["content"])
        self.assertEqual(
            result["general_information"],
            "Drug Reaction can cause a rash. You may need tests.",
        )
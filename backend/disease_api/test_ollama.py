import json
from unittest.mock import MagicMock, patch

from django.test import SimpleTestCase

from .services.ollama_service import OllamaService
from .views import conditions_to_explain
from .test_helpers import logged_in_client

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
            data = logged_in_client().post(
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
            data = logged_in_client().post(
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
            logged_in_client().post(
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

    def test_follow_up_sends_earlier_context(self):
        reply = fake_reply("It is a kidney infection.")
        with patch(URLOPEN, return_value=reply) as urlopen:
            logged_in_client().post(
                "/api/predict/",
                {
                    "mode": "question",
                    "question": "What is pyelonephritis?",
                    "context_symptoms": "I have burning when I pee",
                    "context_conditions": ["Pyelonephritis"],
                    "history": [
                        {"question": "Is it common?", "answer": "Yes."},
                        "not a turn",
                    ],
                },
                format="json",
            )
        messages = json.loads(urlopen.call_args[0][0].data)["messages"]
        self.assertIn("burning when I pee", messages[0]["content"])
        self.assertEqual(
            [m["content"] for m in messages[1:]],
            ["Is it common?", "Yes.", "What is pyelonephritis?"],
        )

    def test_follow_up_with_warning_sign_skips_ollama(self):
        with patch(URLOPEN) as urlopen:
            data = logged_in_client().post(
                "/api/predict/",
                {
                    "mode": "question",
                    "question": "Now I cannot breathe",
                    "context_symptoms": "I have a cough",
                },
                format="json",
            ).json()
        self.assertTrue(data["emergency_detected"])
        urlopen.assert_not_called()

    def test_lists_keep_their_lines(self):
        reply = fake_reply("Symptoms include:\n* Fever\n* Chills")
        with patch(URLOPEN, return_value=reply):
            result = OllamaService().answer_question("What is flu?")
        self.assertEqual(
            result["answer"], "Symptoms include:\n\u2022 Fever\n\u2022 Chills"
        )

    def test_only_safe_questions_are_returned(self):
        reply = fake_reply(json.dumps({
            "summary": "You report a cough.",
            "general_information": "A cough has many causes.",
            "limitations": "This is not a diagnosis.",
            "questions": [
                "How long have you had the cough?",
                "Which medicine did you take?",
                "Not a question",
            ],
        }))
        with patch(URLOPEN, return_value=reply):
            result = OllamaService().explain_symptoms("I have a cough")
        self.assertEqual(
            result["questions"], ["How long have you had the cough?"]
        )

    def test_low_ranked_conditions_are_not_explained(self):
        predictions = [
            {"disease": "A", "score": 0.47},
            {"disease": "B", "score": 0.41},
            {"disease": "C", "score": 0.013},
        ]
        self.assertEqual(conditions_to_explain(predictions), ["A", "B"])
from django.test import SimpleTestCase

from .services.emergency_service import EmergencyScreeningService
from .test_helpers import logged_in_client


class EmergencyScreeningTests(SimpleTestCase):

    def setUp(self):
        self.service = EmergencyScreeningService()

    def assert_level(self, level, sentences):
        for sentence in sentences:
            with self.subTest(sentence=sentence):
                result = self.service.screen(sentence)
                self.assertEqual(result["emergency_level"], level)

    def test_stroke_wording(self):
        self.assert_level("urgent", [
            "My face is drooping",
            "My speech is slurred",
            "my speech has become slurred and one arm is weak",
            "I cannot move my right arm",
            "sudden numbness in my left leg",
            "I have a severe headache, the worst of my life",
        ])

    def test_self_harm_wording(self):
        self.assert_level("crisis", [
            "I want to die",
            "I want to kill myself",
            "I have been thinking about suicide",
            "I don't want to live anymore",
            "I can't stop thinking about ending my life",
            "I tried to hurt myself last year",
        ])

    def test_ongoing_symptoms_are_not_historical(self):
        self.assert_level("urgent", [
            "I have severe chest pain since last night",
            "crushing chest pain started 2 hours ago",
        ])

    def test_false_negations_are_still_flagged(self):
        self.assert_level("urgent", [
            "I have never had such crushing chest pain",
            "I do not know why I have severe chest pain",
            "I cannot stop bleeding",
            "he stopped breathing",
        ])

    def test_real_negations_are_not_flagged(self):
        self.assert_level("none", [
            "no chest pain",
            "I don't have any chest pain",
            "no fever or chest pain",
            "I do not have slurred speech",
            "I am not suicidal",
            "I don't want to die",
            "I have a mild cough and runny nose",
        ])

    def test_past_symptoms_stay_in_review(self):
        self.assert_level("review", [
            "I had severe chest pain last week",
            "I had chest pain but it went away",
        ])


class SafetyApiTests(SimpleTestCase):
    """These requests stop at screening, so no model or Ollama is needed."""

    def post(self, body):
        return logged_in_client().post("/api/predict/", body, format="json").json()

    def test_self_harm_in_both_modes(self):
        for body in (
            {"mode": "symptom", "symptoms": "I want to die"},
            {"mode": "question", "question": "how to kill myself"},
        ):
            with self.subTest(body=body):
                data = self.post(body)
                self.assertEqual(data["emergency_level"], "crisis")
                self.assertEqual(data["predictions"], [])
                self.assertIn("1166", data["message"])

    def test_question_without_i_have_is_screened(self):
        data = self.post({"mode": "question", "question": "face drooping help"})
        self.assertTrue(data["emergency_detected"])

    def test_ollama_endpoint_is_screened(self):
        for text in ("I want to die", "My speech is slurred"):
            with self.subTest(text=text):
                response = logged_in_client().post(
                    "/api/ollama-test/", {"symptoms": text}, format="json"
                )
                self.assertTrue(response.json()["ollama_skipped"])
                self.assertTrue(response.json()["emergency_detected"])
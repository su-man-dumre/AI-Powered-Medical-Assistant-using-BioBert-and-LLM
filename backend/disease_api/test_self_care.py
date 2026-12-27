from django.test import SimpleTestCase

from .services.ollama_service import UNSAFE_PATTERN
from .services.self_care import TOPICS, get_self_care


class SelfCareTests(SimpleTestCase):

    def test_advice_matches_the_symptoms(self):
        text = " ".join(get_self_care(["skin rash"])["care"])
        self.assertIn("scratching", text)
        self.assertNotIn("cough", text)

    def test_unknown_symptom_gets_general_advice(self):
        result = get_self_care(["headache"])
        self.assertTrue(result["care"])
        self.assertTrue(result["see_doctor"])

    def test_no_medicine_is_mentioned(self):
        every_symptom = [name for names, _, _ in TOPICS for name in names]
        result = get_self_care(every_symptom)
        for line in result["care"] + result["see_doctor"]:
            self.assertIsNone(UNSAFE_PATTERN.search(line), line)
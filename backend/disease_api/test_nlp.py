from django.test import SimpleTestCase

from disease_api.services.nlp_service import NLPService


class SymptomTimingTests(SimpleTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.nlp = NLPService()

    def check(self, expected, sentences):
        for sentence in sentences:
            with self.subTest(sentence=sentence):
                found = {
                    item["symptom"]: item["status"]
                    for item in self.nlp.extract_symptoms(sentence)["symptoms"]
                }
                self.assertEqual(found.get("fever"), expected)

    def test_current_fever(self):
        self.check("present", [
            "I have had a dry cough and high fever for three days, no chest pain",
            "I have had a high fever since yesterday",
            "I have had fever for the last two days",
            "Since last night I have fever",
            "My fever started two days ago",
            "I have also had fever",
            "I had a cold and now have fever",
        ])

    def test_past_fever(self):
        self.check("historical", [
            "I had fever last week",
            "I had a fever",
            "I had fever two days ago",
            "Yesterday I had fever",
        ])

    def test_when_i_pee_is_not_a_condition(self):
        found = self.nlp.extract_symptoms(
            "I have burning when I pee and frequent urination"
        )["symptoms"]
        self.assertEqual({item["status"] for item in found}, {"present"})

    def test_if_is_still_a_condition(self):
        self.check("conditional", ["I will rest if I get fever"])

    def test_negated_fever(self):
        self.check("negated", ["I have a cough but no fever"])
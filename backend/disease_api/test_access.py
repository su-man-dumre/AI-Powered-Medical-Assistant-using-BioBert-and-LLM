from django.test import SimpleTestCase
from rest_framework.test import APIClient


class LoginRequiredTests(SimpleTestCase):

    def test_analysis_needs_login(self):
        for url in ("/api/predict/", "/api/ollama-test/"):
            with self.subTest(url=url):
                response = APIClient().post(
                    url, {"symptoms": "I have fever"}, format="json"
                )
                self.assertEqual(response.status_code, 401)
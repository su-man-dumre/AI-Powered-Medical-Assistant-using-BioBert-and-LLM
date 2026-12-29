from django.core.cache import cache
from rest_framework.test import APITestCase

ACCOUNT = {
    "name": "Test User",
    "email": "test@example.com",
    "password": "a-long-Test-pass-91",
}


class AuthTests(APITestCase):

    def setUp(self):
        cache.clear()  # resets the login attempt limit

    def register(self, **changes):
        return self.client.post(
            "/api/auth/register/", {**ACCOUNT, **changes}, format="json"
        )

    def test_register_and_read_own_account(self):
        token = self.register().json()["token"]
        self.client.credentials(HTTP_AUTHORIZATION=f"Token {token}")
        user = self.client.get("/api/auth/me/").json()["user"]
        self.assertEqual(user["email"], "test@example.com")

    def test_weak_password_is_rejected(self):
        self.assertEqual(self.register(password="12345").status_code, 400)

    def test_email_can_register_only_once(self):
        self.register()
        again = self.register(email="TEST@example.com")
        self.assertEqual(again.status_code, 400)

    def test_wrong_password_is_rejected(self):
        self.register()
        response = self.client.post(
            "/api/auth/login/",
            {"email": ACCOUNT["email"], "password": "wrong"},
            format="json",
        )
        self.assertEqual(response.status_code, 400)

    def test_logout_cancels_the_token(self):
        token = self.register().json()["token"]
        self.client.credentials(HTTP_AUTHORIZATION=f"Token {token}")
        self.client.post("/api/auth/logout/")
        self.assertEqual(self.client.get("/api/auth/me/").status_code, 401)

    def test_account_page_needs_login(self):
        self.assertEqual(self.client.get("/api/auth/me/").status_code, 401)
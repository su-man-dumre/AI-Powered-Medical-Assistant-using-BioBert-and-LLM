from django.contrib.auth.models import User
from rest_framework.test import APIClient


def logged_in_client():
    """An API client that acts as a logged-in user (nothing is saved)."""
    client = APIClient()
    client.force_authenticate(user=User(username="tester"))
    return client
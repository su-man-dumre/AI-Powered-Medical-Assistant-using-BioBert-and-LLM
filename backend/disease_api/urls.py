from django.urls import path

from .auth_views import LoginView, LogoutView, MeView, RegisterView
from .views import DiseasePredictionView, OllamaTestView

urlpatterns = [
    path("auth/register/", RegisterView.as_view(), name="register"),
    path("auth/login/", LoginView.as_view(), name="login"),
    path("auth/logout/", LogoutView.as_view(), name="logout"),
    path("auth/me/", MeView.as_view(), name="me"),
    path(
        "predict/",
        DiseasePredictionView.as_view(),
        name="disease-predict"
    ),
    path(
        "ollama-test/",
        OllamaTestView.as_view(),
        name="ollama-test"
    ),
]
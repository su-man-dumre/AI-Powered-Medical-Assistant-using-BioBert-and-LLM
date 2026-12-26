
from django.urls import path
from .views import DiseasePredictionView, OllamaTestView

urlpatterns = [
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

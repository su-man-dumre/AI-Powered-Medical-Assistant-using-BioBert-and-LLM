
import os
import sys

os.environ.setdefault(
    "DJANGO_SETTINGS_MODULE",
    "config.settings"
)

sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "backend")
)

import django
django.setup()

from disease_api.services.rag_service import RAGService

rag = RAGService()

print("Configured model:", rag.model)
print("Ollama URL:", rag.base_url)

print("\nTesting retrieval...")

results = rag.retrieve_evidence(
    "What are the symptoms of diabetes?"
)

print("Retrieved passages:", len(results))

for result in results[:3]:
    print(
        result["metadata"].get("title"),
        result.get("final_score")
    )

print("\nTesting context assembly...")

context, sources = rag.build_context(results)
print("\nRetrieved evidence sent to Mistral:")
print(context)
print("\nTesting Mistral generation...")

answer = rag.generate_answer(
    "What are the symptoms of diabetes?",
    context
)

print("\nGenerated answer:")
print(answer)

print("\nMistral generation test completed.")
print("Context length:", len(context))
print("Sources:", len(sources))

print("\nRAG retrieval test completed.")

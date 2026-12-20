from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# Configuration
BASE_DIR = Path(__file__).parent
VECTOR_STORE_DIR = BASE_DIR / "vector_store"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "medical_knowledge"

TOP_K = 5


def main():

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Connecting to ChromaDB...")

    client = chromadb.PersistentClient(
        path=str(VECTOR_STORE_DIR)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    print("Stored chunks:", collection.count())

    while True:

        query = input("\nEnter a medical question (or 'exit'): ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        # Generate query embedding
        query_embedding = model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        # Retrieve relevant medical chunks
        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=TOP_K,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        print("\n" + "=" * 65)
        print("RETRIEVAL RESULTS")
        print("=" * 65)

        for index, (document, metadata, distance) in enumerate(
            zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            ),
            start=1
        ):

            similarity = 1 - distance

            print(f"\nResult #{index}")
            print("-" * 65)

            print("Title:", metadata.get("title"))
            print("Source:", metadata.get("source"))
            print("Similarity:", round(similarity, 4))

            if metadata.get("page_number") is not None:
                print("Page:", metadata["page_number"])

            print("URL:", metadata.get("source_url"))

            print("\nContent:")
            print(document[:700])

        print("\n" + "=" * 65)


if __name__ == "__main__":
    main()
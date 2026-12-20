import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).parent

INPUT_FILE = BASE_DIR / "processed_documents" / "medical_chunks.jsonl"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

COLLECTION_NAME = "medical_knowledge"

EMBEDDING_BATCH_SIZE = 32
CHROMA_BATCH_SIZE = 128


# --------------------------------------------------
# LOAD DOCUMENTS
# --------------------------------------------------

def load_chunks():
    chunks = []

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    return chunks


# --------------------------------------------------
# PREPARE CHROMA METADATA
# --------------------------------------------------

def prepare_metadata(chunk):
    metadata = {
        key: value
        for key, value in chunk.items()
        if key not in ("text", "categories")
        and value is not None
    }

    categories = chunk.get("categories", [])

    metadata["categories"] = json.dumps(
        categories,
        ensure_ascii=False
    )

    return metadata


# --------------------------------------------------
# MAIN EMBEDDING PIPELINE
# --------------------------------------------------

def main():

    print("\nLoading medical chunks...")

    chunks = load_chunks()

    if not chunks:
        raise ValueError("No medical chunks found.")

    print(f"Loaded {len(chunks)} chunks.")

    # Extract text and metadata
    texts = [chunk["text"] for chunk in chunks]

    ids = [chunk["chunk_id"] for chunk in chunks]

    metadatas = [
        prepare_metadata(chunk)
        for chunk in chunks
    ]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    # Load embedding model
    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded.")
    print("Embedding dimensions:", model.get_embedding_dimension())
    print("Model device:", model.device)

    # Generate embeddings
    print("\nGenerating embeddings...")

    # Embed each chunk together with its article title, so a chunk that
    # never names its disease can still be found. Stored text is unchanged.
    embedding_inputs = [
        f"{chunk.get('title', '')}. {chunk['text']}"
        for chunk in chunks
    ]

    embeddings = model.encode(
        embedding_inputs,
        batch_size=EMBEDDING_BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    print("Embeddings generated:", embeddings.shape)

    # Initialize persistent ChromaDB
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(VECTOR_STORE_DIR)
    )

    # Rebuild from scratch so chunks from an earlier run cannot linger.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # first build: nothing to delete

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # Store vectors in batches
    print("\nStoring vectors in ChromaDB...")

    for start in range(0, len(chunks), CHROMA_BATCH_SIZE):

        end = min(start + CHROMA_BATCH_SIZE, len(chunks))

        collection.upsert(
            ids=ids[start:end],
            documents=texts[start:end],
            metadatas=metadatas[start:end],
            embeddings=embeddings[start:end].tolist()
        )

        print(f"Stored {end}/{len(chunks)} chunks.")

    # Final verification
    print("\nVerifying vector database...")

    stored_count = collection.count()

    print("\n" + "=" * 50)
    print("VECTOR DATABASE BUILD COMPLETED")
    print("=" * 50)

    print("Collection:", COLLECTION_NAME)
    print("Expected chunks:", len(chunks))
    print("Stored chunks:", stored_count)
    print("Embedding dimensions:", embeddings.shape[1])
    print("Distance metric: cosine")
    print("Vector store:", VECTOR_STORE_DIR)

    if stored_count < len(chunks):
        raise ValueError("Vector database count is lower than expected.")

    print("\nVerification successful.")


if __name__ == "__main__":
    main()
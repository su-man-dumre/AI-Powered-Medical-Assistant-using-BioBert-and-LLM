
import hashlib
import json
import sys
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).parent

CUSTOM_PDF_DIR = BASE_DIR / "raw_documents" / "custom"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"
METADATA_DIR = BASE_DIR / "metadata"

MANIFEST_FILE = METADATA_DIR / "pdf_ingestion_manifest.json"

COLLECTION_NAME = "medical_knowledge"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDING_BATCH_SIZE = 32
CHROMA_BATCH_SIZE = 128

# Reuse the existing project's chunking implementation.
sys.path.insert(0, str(BASE_DIR))
from chunk_documents import split_text


# --------------------------------------------------
# UTILITIES
# --------------------------------------------------

def calculate_file_hash(path):
    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


def load_manifest():
    if not MANIFEST_FILE.exists():
        return {}

    with MANIFEST_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_manifest(manifest):
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    temporary_file = MANIFEST_FILE.with_suffix(".tmp")

    with temporary_file.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4, ensure_ascii=False)

    temporary_file.replace(MANIFEST_FILE)


# --------------------------------------------------
# PDF EXTRACTION
# --------------------------------------------------

def extract_pdf_chunks(pdf_path, file_hash):

    print(f"\nExtracting: {pdf_path.name}")

    reader = PdfReader(str(pdf_path))

    title = pdf_path.stem.replace("_", " ").replace("-", " ")

    chunks = []

    for page_index, page in enumerate(reader.pages):

        page_number = page_index + 1

        try:
            text = page.extract_text() or ""
        except Exception as error:
            print(f"Warning: Page {page_number}: {error}")
            continue

        text = text.strip()

        if not text:
            continue

        page_chunks = split_text(text)

        for chunk_index, chunk_text in enumerate(page_chunks):

            chunk_id = (
                f"custom_{file_hash[:16]}"
                f"_p{page_number}_{chunk_index}"
            )

            chunks.append({
                "chunk_id": chunk_id,
                "text": chunk_text,
                "title": title,
                "source": "User-added PDF",
                "attribution": "User-provided document",
                "license": "User-provided; usage rights not verified",
                "document_type": "user_added_pdf_page",
                "pdf_filename": pdf_path.name,
                "pdf_sha256": file_hash,
                "page_number": page_number,
                "language": "Unknown",
                "chunk_index": chunk_index,
                "total_chunks": len(page_chunks)
            })

    print("Total PDF pages:", len(reader.pages))
    print("Extracted chunks:", len(chunks))

    return chunks


# --------------------------------------------------
# INCREMENTAL VECTOR INDEXING
# --------------------------------------------------

def index_chunks(collection, model, chunks):

    if not chunks:
        raise ValueError("No text chunks extracted from PDF.")

    texts = [chunk["text"] for chunk in chunks]
    ids = [chunk["chunk_id"] for chunk in chunks]

    metadatas = [
        {
            key: value
            for key, value in chunk.items()
            if key not in ("text", "chunk_id")
        }
        for chunk in chunks
    ]

    embedding_inputs = [
        f"{chunk['title']}. {chunk['text']}"
        for chunk in chunks
    ]

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        embedding_inputs,
        batch_size=EMBEDDING_BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    print("Embedding dimensions:", embeddings.shape)

    print("\nAdding chunks to existing ChromaDB...")

    for start in range(0, len(chunks), CHROMA_BATCH_SIZE):

        end = min(start + CHROMA_BATCH_SIZE, len(chunks))

        collection.upsert(
            ids=ids[start:end],
            documents=texts[start:end],
            metadatas=metadatas[start:end],
            embeddings=embeddings[start:end].tolist()
        )

        print(f"Indexed {end}/{len(chunks)} chunks.")

    return ids


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    CUSTOM_PDF_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(CUSTOM_PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        print("\nNo PDFs found.")
        print("Add PDF files to:", CUSTOM_PDF_DIR)
        return

    print("\nFound PDFs:", len(pdf_files))

    manifest = load_manifest()

    print("\nConnecting to existing ChromaDB...")

    client = chromadb.PersistentClient(
        path=str(VECTOR_STORE_DIR)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    print("Existing chunks:", collection.count())

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    processed_count = 0
    skipped_count = 0

    for pdf_path in pdf_files:

        relative_path = str(pdf_path.relative_to(CUSTOM_PDF_DIR))
        file_hash = calculate_file_hash(pdf_path)

        previous = manifest.get(relative_path, {})

        # Skip unchanged PDFs.
        if previous.get("sha256") == file_hash:
            print(f"\nAlready processed: {pdf_path.name}")
            skipped_count += 1
            continue

        print(f"\nNew or modified PDF: {pdf_path.name}")

        chunks = extract_pdf_chunks(pdf_path, file_hash)

        # Do not replace previously indexed content if extraction fails.
        if not chunks:
            print("No usable text found. Keeping previous index unchanged.")
            continue

        new_ids = index_chunks(collection, model, chunks)

        # Remove previous version only after the new version is indexed.
        old_ids = previous.get("chunk_ids", [])

        if old_ids:
            print("\nRemoving previous version of this PDF...")
            collection.delete(ids=old_ids)

        manifest[relative_path] = {
            "sha256": file_hash,
            "filename": pdf_path.name,
            "total_chunks": len(new_ids),
            "chunk_ids": new_ids
        }

        save_manifest(manifest)

        processed_count += 1

        print(f"\nSuccessfully indexed: {pdf_path.name}")

    print("\n" + "=" * 50)
    print("PDF INGESTION COMPLETED")
    print("=" * 50)

    print("New or updated PDFs:", processed_count)
    print("Unchanged PDFs skipped:", skipped_count)
    print("Total ChromaDB chunks:", collection.count())
    print("Manifest:", MANIFEST_FILE)


if __name__ == "__main__":
    main()

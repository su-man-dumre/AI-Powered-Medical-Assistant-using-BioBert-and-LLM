
import json
import re
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer

# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).parent
PROCESSED_DIR = BASE_DIR / "processed_documents"
METADATA_DIR = BASE_DIR / "metadata"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

MAX_TOKENS = 220

OVERLAP_TOKENS = 25

OUTPUT_FILE = PROCESSED_DIR / "medical_chunks.jsonl"
PREVIEW_FILE = PROCESSED_DIR / "chunking_preview.jsonl"
REPORT_FILE = METADATA_DIR / "chunking_report.json"

MEDLINE_FILE = PROCESSED_DIR / "medlineplus_english.jsonl"
CDC_FILE = PROCESSED_DIR / "cdc_pink_book_pages.jsonl"

# --------------------------------------------------
# TOKENIZER
# --------------------------------------------------

print("Loading MiniLM tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=True
)

print("Tokenizer loaded successfully.")


def token_count(text):
    return len(
        tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
            verbose=False
        )["input_ids"]
    )



# --------------------------------------------------
# TEXT CHUNKING
# --------------------------------------------------
def split_text(text):
    # Use character offsets to preserve the exact original text.
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False
    )

    offsets = encoded["offset_mapping"]

    if not offsets:
        return []

    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    token_budget = MAX_TOKENS - special_tokens

    chunks = []
    start = 0

    while start < len(offsets):
        end = min(start + token_budget, len(offsets))

        while True:
            char_start = offsets[start][0]
            char_end = offsets[end - 1][1]

            # Preserve original characters.
            chunk = text[char_start:char_end].strip()

            if not chunk:
                raise ValueError("Generated an empty chunk.")

            if token_count(chunk) <= MAX_TOKENS:
                break

            # Reduce token range if necessary.
            end -= 5

            if end <= start:
                raise ValueError("Unable to create a valid chunk.")

        chunks.append(chunk)

        if end >= len(offsets):
            break

        # Maintain token-level overlap.
        start = max(start + 1, end - OVERLAP_TOKENS)

    return chunks


def load_jsonl(path):
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


# --------------------------------------------------
# MEDLINEPLUS PROCESSING
# --------------------------------------------------

def process_medlineplus():
    records = load_jsonl(MEDLINE_FILE)
    output = []

    for record in records:
        text = record.get("summary", "").strip()

        if not text:
            continue

        chunks = split_text(text)

        for index, chunk in enumerate(chunks):
            output.append({
                "chunk_id": f"medlineplus_{record['topic_id']}_{index}",
                "source": record["source"],
                "attribution": record["attribution"],
                "license": record["license"],
                "document_type": record["document_type"],
                "topic_id": record["topic_id"],
                "title": record["title"],
                "source_url": record["source_url"],
                "language": record["language"],
                "categories": record["categories"],
                "chunk_index": index,
                "total_chunks": len(chunks),
                "text": chunk
            })

    return output


# --------------------------------------------------
# CDC PROCESSING
# --------------------------------------------------

def process_cdc():
    records = load_jsonl(CDC_FILE)
    output = []
    skipped = []

    for record in records:
        text = record.get("text", "").strip()

        # Exclude empty and heading-only/very short pages.
        if len(text) < 250:
            skipped.append(record.get("page_number"))
            continue

        chunks = split_text(text)

        for index, chunk in enumerate(chunks):
            output.append({
                "chunk_id": (
                    f"cdc_pinkbook_p{record['page_number']}_{index}"
                ),
                "source": record["source"],
                "attribution": record["attribution"],
                "license": record["license"],
                "document_type": record["document_type"],
                "title": record["title"],
                "edition": record["edition"],
                "source_url": record["source_url"],
                "pdf_filename": record["pdf_filename"],
                "page_number": record["page_number"],
                "language": record["language"],
                "chunk_index": index,
                "total_chunks": len(chunks),
                "text": chunk
            })

    return output, skipped


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def main():
    print("\nProcessing MedlinePlus...")
    medline_chunks = process_medlineplus()

    print("Processing CDC Pink Book...")
    cdc_chunks, skipped_pages = process_cdc()

    all_chunks = medline_chunks + cdc_chunks

    # Final validation
    token_lengths = [
        token_count(chunk["text"])
        for chunk in all_chunks
    ]

    oversized = [
        chunk["chunk_id"]
        for chunk, count in zip(all_chunks, token_lengths)
        if count > MAX_TOKENS
    ]

    if oversized:
        raise ValueError(
            f"{len(oversized)} chunks exceed token limit."
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    # Write all chunks
    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for chunk in all_chunks:
            file.write(json.dumps(
                chunk, ensure_ascii=False
            ) + "\n")

    # Write first 10 chunks for inspection
    with PREVIEW_FILE.open("w", encoding="utf-8") as file:
        for chunk in all_chunks[:10]:
            file.write(json.dumps(
                chunk, ensure_ascii=False
            ) + "\n")

    source_counts = Counter(
        chunk["source"] for chunk in all_chunks
    )

    report = {
        "embedding_model": MODEL_NAME,
        "max_token_limit": MAX_TOKENS,
       
        "overlap_tokens": OVERLAP_TOKENS,
        "medlineplus_chunks": source_counts.get(
            "MedlinePlus", 0
        ),
        "cdc_chunks": source_counts.get(
            "CDC Pink Book", 0
        ),
        "total_chunks": len(all_chunks),
        "skipped_cdc_pages": skipped_pages,
        "minimum_tokens": min(token_lengths),
        "maximum_tokens": max(token_lengths),
        "average_tokens": round(
            sum(token_lengths) / len(token_lengths), 2
        ),
        "oversized_chunks": len(oversized)
    }

    with REPORT_FILE.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 50)
    print("CHUNKING COMPLETED")
    print("=" * 50)

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nGenerated files:")
    print(OUTPUT_FILE)
    print(PREVIEW_FILE)
    print(REPORT_FILE)


if __name__ == "__main__":
    main()

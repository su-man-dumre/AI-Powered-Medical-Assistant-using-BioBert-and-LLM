import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from medical_query_expansion import (
    expand_medical_query,
    detect_question_intent
)
from topic_matching import (
    topic_relevance as calculate_topic_relevance,
    topic_terms,
    intent_score as calculate_intent_score,
    title_mismatch,
    normalize,
)


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).parent

VECTOR_STORE_DIR = BASE_DIR / "vector_store"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

COLLECTION_NAME = "medical_knowledge"

TOP_K_SEMANTIC = 30
TOP_K_KEYWORD = 30
TOP_K_FINAL = 5

RRF_K = 60

TITLE_WEIGHT = 0.40
CONTENT_WEIGHT = 0.60

# Final score = weighted sum of three signals, each on a 0-1 scale.
RETRIEVAL_WEIGHT = 0.35
TOPIC_WEIGHT = 0.40
INTENT_WEIGHT = 0.25

# Multiplier for articles about another question type (e.g. a
# "How to Prevent ..." page when the user asks about symptoms).
TITLE_MISMATCH_PENALTY = 0.25


# ==================================================
# TEXT PROCESSING
# ==================================================

def tokenize(text):

    # normalize() maps synonyms, e.g. "high blood pressure" -> "hypertension",
    # for queries, titles and content alike.
    return normalize(text).split()


def normalize_scores(scores):

    max_score = max(scores) if len(scores) else 0

    if max_score <= 0:
        return [0.0] * len(scores)

    return [
        max(float(score), 0.0) / max_score
        for score in scores
    ]


# ==================================================
# LOAD DATABASE AND MODELS
# ==================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(MODEL_NAME)

print("Connecting to ChromaDB...")

client = chromadb.PersistentClient(
    path=str(VECTOR_STORE_DIR)
)

collection = client.get_collection(
    name=COLLECTION_NAME
)

print("Loading medical chunks...")

all_data = collection.get(
    include=["documents", "metadatas"]
)

documents = all_data["documents"]
metadatas = all_data["metadatas"]
chunk_ids = all_data["ids"]

print("Total chunks:", len(documents))


# ==================================================
# CREATE BM25 INDEXES
# ==================================================

print("\nCreating BM25 indexes...")

title_documents = [
    metadata.get("title", "")
    for metadata in metadatas
]

tokenized_titles = [
    tokenize(title)
    for title in title_documents
]

tokenized_content = [
    tokenize(document)
    for document in documents
]

bm25_title = BM25Okapi(tokenized_titles)
bm25_content = BM25Okapi(tokenized_content)

print("Title BM25 index created successfully.")
print("Content BM25 index created successfully.")


# ==================================================
# SEMANTIC RETRIEVAL
# ==================================================

def semantic_search(query):

    query_embedding = embedding_model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=TOP_K_SEMANTIC,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    ranked = []

    for index, chunk_id in enumerate(results["ids"][0]):

        ranked.append({
            "id": chunk_id,
            "document": results["documents"][0][index],
            "metadata": results["metadatas"][0][index],
            "similarity": 1 - results["distances"][0][index]
        })

    return ranked


# ==================================================
# KEYWORD RETRIEVAL
# ==================================================

def keyword_search(query):

    query_tokens = tokenize(query)

    title_scores = bm25_title.get_scores(query_tokens)
    content_scores = bm25_content.get_scores(query_tokens)

    normalized_title = normalize_scores(title_scores)
    normalized_content = normalize_scores(content_scores)

    ranked = []

    for index in range(len(documents)):

        combined_score = (
            TITLE_WEIGHT * normalized_title[index]
            + CONTENT_WEIGHT * normalized_content[index]
        )

        if combined_score <= 0:
            continue

        ranked.append({
            "id": chunk_ids[index],
            "document": documents[index],
            "metadata": metadatas[index],
            "bm25_score": float(combined_score),
            "title_bm25_score": float(normalized_title[index]),
            "content_bm25_score": float(normalized_content[index])
        })

    ranked.sort(
        key=lambda result: result["bm25_score"],
        reverse=True
    )

    return ranked[:TOP_K_KEYWORD]


# ==================================================
# RECIPROCAL RANK FUSION
# ==================================================

def reciprocal_rank_fusion(
    semantic_results,
    keyword_results
):

    fused_scores = {}
    chunk_lookup = {}

    for results in [
        semantic_results,
        keyword_results
    ]:

        for rank, result in enumerate(results, start=1):

            chunk_id = result["id"]

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0)
                + 1 / (RRF_K + rank)
            )

            if chunk_id not in chunk_lookup:
                chunk_lookup[chunk_id] = result.copy()
            else:
                chunk_lookup[chunk_id].update(result)

    ranked_ids = sorted(
        fused_scores,
        key=lambda chunk_id: fused_scores[chunk_id],
        reverse=True
    )

    final_results = []

    for chunk_id in ranked_ids:

        result = chunk_lookup[chunk_id].copy()

        result["rrf_score"] = fused_scores[chunk_id]

        final_results.append(result)

    return final_results


# ==================================================
# DOCUMENT GROUPING
# ==================================================

def document_key(metadata, chunk_id):
    """One key per article. CDC pages share a URL, so add the page."""

    return (
        metadata.get("source_url") or chunk_id,
        metadata.get("page_number")
    )


document_chunks = {}

for chunk_id, document, metadata in zip(
    chunk_ids, documents, metadatas
):
    document_chunks.setdefault(
        document_key(metadata, chunk_id), []
    ).append((chunk_id, document, metadata))

for chunks in document_chunks.values():
    chunks.sort(key=lambda chunk: chunk[2].get("chunk_index", 0))


# ==================================================
# NEIGHBORING CHUNK RECONSTRUCTION
# ==================================================


def reconstruct_document_context(chunks, selected_chunk_id):
    """
    Reconstruct a selected chunk with its immediate neighbors.
    Remove duplicated overlapping text using character matching.
    """

    selected_index = next(
        (
            index
            for index, chunk in enumerate(chunks)
            if chunk[0] == selected_chunk_id
        ),
        None
    )

    if selected_index is None:
        return ""

    start = max(0, selected_index - 1)
    end = min(len(chunks), selected_index + 2)

    selected_chunks = chunks[start:end]

    combined_text = ""

    for _, document, _ in selected_chunks:

        document = document.strip()

        if not combined_text:
            combined_text = document
            continue

        max_overlap = min(
            len(combined_text),
            len(document),
            1000
        )

        overlap = 0

        for size in range(max_overlap, 0, -1):
            if combined_text[-size:] == document[:size]:
                overlap = size
                break

        combined_text += document[overlap:]

    return combined_text.strip()



# ==================================================
# DOCUMENT-LEVEL RERANKING
# ==================================================

def best_answer_chunk(chunks, intents, matched_id):
    """Pick the chunk of an article that best answers the question."""

    return max(
        chunks,
        key=lambda chunk: (
            calculate_intent_score(chunk[1], intents),
            chunk[0] == matched_id
        )
    )


def intent_aware_reranking(results, intents, query):

    candidates = {}

    for result in results:
        key = document_key(result["metadata"], result["id"])
        candidates.setdefault(key, result)

    # Include articles whose titles exactly match the query.
    for key, chunks in document_chunks.items():

        chunk_id, document, metadata = chunks[0]

        if key not in candidates and calculate_topic_relevance(
            query, metadata.get("title", "")
        ) == 1.0:

            candidates[key] = {
                "id": chunk_id,
                "document": document,
                "metadata": metadata,
                "rrf_score": 0.0
            }

    max_rrf = max(
        (result["rrf_score"] for result in results),
        default=0.0
    ) or 1.0

    reranked = []

    for key, result in candidates.items():

        title = result["metadata"].get("title", "")
        chunks = document_chunks[key]

        chunk_id, document, metadata = best_answer_chunk(
            chunks,
            intents,
            result["id"]
        )

        topic = calculate_topic_relevance(
            query, title, document
        )

        intent = calculate_intent_score(
            document, intents
        )

        final_score = (
            RETRIEVAL_WEIGHT * result["rrf_score"] / max_rrf
            + TOPIC_WEIGHT * topic
            + INTENT_WEIGHT * (
                intent if topic >= 0.25 else 0.0
            )
        )

        if title_mismatch(title, intents):
            final_score *= TITLE_MISMATCH_PENALTY

        updated_result = result.copy()

        # Reconstruct the selected chunk with neighboring context.
        reconstructed_text = reconstruct_document_context(
            chunks, chunk_id
        )

        if chunk_id != result["id"]:
            for name in (
                "similarity",
                "bm25_score",
                "title_bm25_score",
                "content_bm25_score"
            ):
                updated_result.pop(name, None)

        updated_result.update({
            "id": chunk_id,
            "document": reconstructed_text,
            "metadata": metadata,
            "topic_relevance": topic,
            "intent_score": intent,
            "final_score": final_score
        })

        reranked.append(updated_result)

    # Keep the existing topic relevance filter.
    if any(
        result["topic_relevance"] >= 0.5
        for result in reranked
    ):
        reranked = [
            result for result in reranked
            if result["topic_relevance"] > 0
        ]

    reranked.sort(
        key=lambda result: result["final_score"],
        reverse=True
    )

    return reranked[:TOP_K_FINAL]



# ==================================================
# HYBRID RETRIEVAL
# ==================================================

def hybrid_search(query):

    expanded_query = expand_medical_query(query)

    intents = detect_question_intent(query)

    print("\nOriginal Query:", query)
    print("Expanded Query:", expanded_query)
    print("Detected intents:", intents)

    semantic_results = semantic_search(expanded_query)

    # BM25 gets the disease words only. Generic expansion words such as
    # "warning signs" or "lifestyle changes" pull in unrelated articles.
    keyword_results = keyword_search(
        " ".join(sorted(topic_terms(query))) + " " + query
    )

    fused_results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results
    )

    final_results = intent_aware_reranking(
        fused_results,
        intents,
        query
    )

    return (
        semantic_results,
        keyword_results,
        fused_results[:TOP_K_FINAL],
        final_results
    )


# ==================================================
# DISPLAY RESULTS
# ==================================================

def display_results(title, results):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    if not results:
        print("No results found.")
        return

    for rank, result in enumerate(results, start=1):

        metadata = result["metadata"]

        print(f"\nResult #{rank}")
        print("-" * 75)

        print("Chunk ID:", result["id"])
        print("Title:", metadata.get("title"))
        print("Source:", metadata.get("source"))
        print("URL:", metadata.get("source_url"))

        if "similarity" in result:
            print(
                "Semantic similarity:",
                round(result["similarity"], 4)
            )

        if "bm25_score" in result:
            print(
                "BM25 score:",
                round(result["bm25_score"], 4)
            )

        if "title_bm25_score" in result:
            print(
                "Title BM25 score:",
                round(result["title_bm25_score"], 4)
            )

        if "content_bm25_score" in result:
            print(
                "Content BM25 score:",
                round(result["content_bm25_score"], 4)
            )

        if "rrf_score" in result:
            print(
                "RRF score:",
                round(result["rrf_score"], 5)
            )

        if "final_score" in result:
            print("Topic relevance:", round(result["topic_relevance"], 4))
            print("Intent score:", round(result["intent_score"], 4))
            print("Final score:", round(result["final_score"], 5))

        if metadata.get("page_number") is not None:
            print("Page:", metadata["page_number"])

        print("\nContent:")
        print(result["document"][:700])


# ==================================================
# MAIN LOOP
# ==================================================

def main():

    print("\nHYBRID MEDICAL RETRIEVAL READY")
    print("Enter 'exit' to stop.")

    while True:

        query = input(
            "\nEnter a medical question: "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        semantic, keyword, fused, final = hybrid_search(query)

        display_results(
            "SEMANTIC SEARCH",
            semantic
        )

        display_results(
            "KEYWORD SEARCH (TITLE-AWARE BM25)",
            keyword
        )

        display_results(
            "RRF RESULTS BEFORE INTENT RERANKING",
            fused
        )

        display_results(
            "FINAL RESULTS AFTER INTENT-AWARE RERANKING",
            final
        )


if __name__ == "__main__":
    main()
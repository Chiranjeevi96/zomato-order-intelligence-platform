"""Part D task 2 - build the help-centre retrieval index in chroma_store/ (gitignored; rerun to rebuild).

Run from the project root:
    python scripts/partD_build_index.py
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval import (CHROMA_DIR, CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION_NAME, EMBED_MODEL,  # noqa: E402
                           build_index, dense_search)

DEMO_QUERY = "My order arrived very late, will I get any compensation?"


def main() -> None:
    print("=== Task 2: retrieval index ===")
    built = build_index()
    docs, chunks = built["docs"], built["chunks"]

    longest_text = max(docs, key=lambda d: len(d["text"]))
    longest_indexed = max(chunks, key=lambda c: len(c["indexed"]))
    print(f"Documents: {len(docs)} | chunks: {len(chunks)} (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    print(f"Longest policy text: {len(longest_text['text'])} characters ({longest_text['doc_id']})")
    print(f"Longest indexed string '<doc_id>: <text>': {len(longest_indexed['indexed'])} characters "
          f"({longest_indexed['doc_id']})")
    assert len(chunks) == len(docs) == 18, "every document must be one chunk"
    assert sorted(c["doc_id"] for c in chunks) == sorted(d["doc_id"] for d in docs)
    assert len(longest_indexed["indexed"]) < CHUNK_SIZE
    print("All 18 documents are single chunks: the longest indexed string is shorter than chunk_size (assert passed)")

    print(f"\nEmbedding model: {EMBED_MODEL} | dimension {built['dimension']} | "
          "all vectors unit length within 1e-6 (asserts passed)")
    collection = built["collection"]
    print(f"Chroma collection '{COLLECTION_NAME}' in {CHROMA_DIR.name}/ | count {collection.count()} | "
          f"distance: {collection.metadata['hnsw:space']}")
    categories = sorted({c["category"] for c in chunks})
    print(f"Metadata categories (letters after ZPOL-): {', '.join(categories)}")

    print(f'\nDemo query: "{DEMO_QUERY}"')
    for doc_id, similarity in dense_search(DEMO_QUERY, n=3):
        text = next(c["text"] for c in chunks if c["doc_id"] == doc_id)
        print(f"  {doc_id}  distance {1 - similarity:.4f}  similarity {similarity:.4f}  {text}")

    print('\nMetadata-filtered query (category = "RF" only), same question:')
    for doc_id, similarity in dense_search(DEMO_QUERY, n=3, where={"category": "RF"}):
        print(f"  {doc_id}  distance {1 - similarity:.4f}")


if __name__ == "__main__":
    main()

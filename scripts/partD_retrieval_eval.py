"""Part D task 3 - compare four retrievers on the 16 golden questions (Hit Rate@3 and MRR).

Run from the project root, after scripts/partD_build_index.py:
    python scripts/partD_retrieval_eval.py
"""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval import RERANK_MODEL, RETRIEVERS, RRF_K, TOP_N, tokenize  # noqa: E402

GOLDEN_PATH = PROJECT_ROOT / "data" / "golden_set.json"


def rank_of(expected: str, results: list[tuple[str, float]]) -> int | None:
    """1-based rank of the expected document in the top 10, or None if it is missing."""
    ids = [doc_id for doc_id, _ in results]
    return ids.index(expected) + 1 if expected in ids else None


def main() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    print("=== Task 3: four retrievers on the 16 golden questions ===")
    print(f"dense = cosine similarity in Chroma | bm25 = BM25Okapi on re.findall(r'[a-z0-9]+'), stopwords removed | "
          f"hybrid = RRF k={RRF_K} over each top {TOP_N} | rerank = hybrid top {TOP_N} re-scored by {RERANK_MODEL}")

    rows, top3 = [], []
    for i, item in enumerate(golden, start=1):
        results = {name: search(item["question"]) for name, search in RETRIEVERS.items()}
        ranks = {name: rank_of(item["expected_doc_id"], res) for name, res in results.items()}
        rows.append((i, item, ranks))
        top3.append({name: [d for d, _ in res[:3]] for name, res in results.items()})

    names = list(RETRIEVERS)
    print("\nRank of the expected document in each retriever's top 10 ('-' = not in top 10):\n")
    print("| # | Question | Expected | " + " | ".join(names) + " |")
    print("| --- | --- | --- | " + " | ".join("---" for _ in names) + " |")
    for i, item, ranks in rows:
        cells = [str(ranks[n]) if ranks[n] else "-" for n in names]
        print(f"| {i} | {item['question']} | {item['expected_doc_id']} | " + " | ".join(cells) + " |")

    print("\nMean metrics over the 16 questions (Hit@3 = expected in top 3; MRR = mean of 1/rank, 0 for a miss):\n")
    print("| Retriever | Hit Rate@3 | MRR | Hits@3 (of 16) | Not in top 10 |")
    print("| --- | --- | --- | --- | --- |")
    for n in names:
        ranks = [r[2][n] for r in rows]
        hits = sum(1 for r in ranks if r and r <= 3)
        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        misses = sum(1 for r in ranks if r is None)
        assert 0 <= mrr <= 1 and hits <= len(ranks)
        print(f"| {n} | {hits / len(ranks):.4f} | {mrr:.4f} | {hits} | {misses} |")

    print("\nQuestions where any retriever ranks the expected document below 3 (for failure analysis):")
    for (i, item, ranks), tops in zip(rows, top3):
        if any(r is None or r > 3 for r in ranks.values()):
            print(f"\n  Q{i}: {item['question']}  (expected {item['expected_doc_id']})")
            print(f"    query tokens after stopwords: {tokenize(item['question'])}")
            for n in names:
                shown = ranks[n] if ranks[n] else "not in top 10"
                print(f"    {n:7s} rank {shown!s:14s} top 3: {', '.join(tops[n])}")


if __name__ == "__main__":
    main()

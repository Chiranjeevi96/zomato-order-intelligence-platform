"""Part D task 4 - grounded answers and the similarity-threshold guardrail.

Run from the project root, after scripts/partD_build_index.py:
    python scripts/partD_rag_answers.py
"""

import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.llm import model_status  # noqa: E402
from app.rag import REFUSAL, THRESHOLD, THRESHOLDS, answer, says_unknown, top_similarity  # noqa: E402

GOLDEN_PATH = PROJECT_ROOT / "data" / "golden_set.json"
OOS_PATH = PROJECT_ROOT / "data" / "oos_questions.json"


def load_questions() -> tuple[list[dict], list[dict], list[dict]]:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    oos = json.loads(OOS_PATH.read_text(encoding="utf-8"))
    near = [q for q in oos if q["type"] == "near"]
    far = [q for q in oos if q["type"] == "far"]
    assert len(golden) == 16 and len(near) == 8 and len(far) >= 3 and len(near) + len(far) == len(oos)
    assert not {q["question"] for q in golden} & {q["question"] for q in oos}, "out-of-scope overlaps golden set"
    return golden, near, far


def sweep(golden_sims: list[float], near_sims: list[float], far_sims: list[float]) -> float:
    """Print the six-row sweep table and return the threshold with the highest combined rate."""
    print("| Threshold | Golden answered (of 16) | Out-of-scope refused (of 8) | Combined rate (of 24) "
          "| Far-domain refused | Errors |")
    print("| --- | --- | --- | --- | --- | --- |")
    best, best_rate = None, -1.0
    for t in THRESHOLDS:
        answered = sum(s >= t for s in golden_sims)
        refused = sum(s < t for s in near_sims)
        far_refused = sum(s < t for s in far_sims)
        rate = (answered + refused) / 24
        errors = f"{16 - answered} golden refused, {8 - refused} out-of-scope answered"
        print(f"| {t:.2f} | {answered} ({answered / 16:.3f}) | {refused} ({refused / 8:.3f}) | {rate:.3f} "
              f"| {far_refused} of {len(far_sims)} | {errors} |")
        if rate >= best_rate:         # '>=' keeps the highest threshold among ties (the safer side)
            best, best_rate = t, rate
    print(f"\nSelected threshold: {best:.2f} (highest combined rate {best_rate:.3f}; ties go to the higher threshold)")
    return best


def one_line(text: str) -> str:
    """Join a multi-line answer into one line so it fits a table row."""
    return " ".join(text.split())


def main() -> None:
    golden, near, far = load_questions()
    print("=== Task 4: grounded answers and similarity-threshold guardrail ===")
    print(f"Language model: {model_status()}")
    print(f"Questions: {len(golden)} golden, {len(near)} near-domain out-of-scope, {len(far)} far-domain")

    sims = {name: [top_similarity(q["question"]) for q in group]
            for name, group in [("golden", golden), ("near", near), ("far", far)]}
    print("\nTop dense cosine similarity per question:\n")
    print("| Set | # | Question | Top dense document | Similarity |")
    print("| --- | --- | --- | --- | --- |")
    for name, group in [("golden", golden), ("near", near), ("far", far)]:
        for i, (q, (doc_id, s)) in enumerate(zip(group, sims[name]), start=1):
            print(f"| {name} | {i} | {q['question']} | {doc_id} | {s:.4f} |")
    values = {name: [s for _, s in pairs] for name, pairs in sims.items()}
    print(f"\nGolden similarity: min {min(values['golden']):.4f}, max {max(values['golden']):.4f} | "
          f"near-domain: min {min(values['near']):.4f}, max {max(values['near']):.4f} | "
          f"far-domain: max {max(values['far']):.4f}")

    print("\nThreshold sweep:\n")
    chosen = sweep(values["golden"], values["near"], values["far"])
    if abs(chosen - THRESHOLD) > 1e-9:
        print(f"NOTE: app/rag.py THRESHOLD is {THRESHOLD:.2f}; set it to {chosen:.2f} and run again.")

    print(f"\nAnswers to the 16 golden questions at threshold {chosen:.2f}:\n")
    print("| # | Question | Expected | Answered from | Similarity | Answer |")
    print("| --- | --- | --- | --- | --- | --- |")
    start, produced_by = time.perf_counter(), set()
    for i, q in enumerate(golden, start=1):
        r = answer(q["question"], threshold=chosen)
        produced_by.add(r["produced_by"])
        source = "refused" if r["refused"] else r["sources"][0]
        note = " (model says it does not know)" if not r["refused"] and says_unknown(r["answer"]) else ""
        print(f"| {i} | {q['question']} | {q['expected_doc_id']} | {source} | {r['similarity']:.4f} "
              f"| {one_line(r['answer'])}{note} |")

    print(f"\nOut-of-scope questions at threshold {chosen:.2f}:\n")
    print("| Type | Question | Similarity | Outcome | Answer |")
    print("| --- | --- | --- | --- | --- |")
    for q in near + far:
        r = answer(q["question"], threshold=chosen)
        produced_by.add(r["produced_by"])
        outcome = "refused (threshold)" if r["refused"] else f"answered from {r['sources'][0]}"
        if not r["refused"] and says_unknown(r["answer"]):
            outcome += ", model says it does not know"
        print(f"| {q['type']} | {q['question']} | {r['similarity']:.4f} | {outcome} | {one_line(r['answer'])} |")
    print(f"\nAnswer time for {len(golden) + len(near) + len(far)} questions: {time.perf_counter() - start:.1f} s "
          f"| produced by: {', '.join(sorted(produced_by))}")
    print(f"Refusal text: {REFUSAL}")


if __name__ == "__main__":
    main()

"""Part D task 6 - judge the assistant's answers, trace failures by stage, compare with human grades.

Run from the project root, after scripts/partD_build_index.py:
    python scripts/partD_judge_eval.py
Human grades are read from data/human_accuracy_grades.json (questions 1, 3, 5, ..., 15).
"""

import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.judge import DIMENSIONS, judge  # noqa: E402
from app.llm import model_status  # noqa: E402
from app.rag import THRESHOLD, answer, policy_text  # noqa: E402
from app.retrieval import rerank_search  # noqa: E402

GOLDEN_PATH = PROJECT_ROOT / "data" / "golden_set.json"
HUMAN_PATH = PROJECT_ROOT / "data" / "human_accuracy_grades.json"
HUMAN_QUESTIONS = [1, 3, 5, 7, 9, 11, 13, 15]     # every second golden question


def failed_stage(row: dict) -> str:
    """The first stage in the chain that went wrong for one golden question."""
    if row["refused"]:
        return "threshold guard (refused an answerable question)"
    if not row["hit3"]:
        return "retrieval (expected policy not in top 3)"
    if row["top"] != row["expected"]:
        return "retrieval (wrong policy ranked first)"
    if row["scores"]["accuracy"] <= 2:
        return "generation (right policy, poor answer)"
    return "none"


def human_comparison(rows: list[dict]) -> None:
    if not HUMAN_PATH.exists():
        print(f"\n{HUMAN_PATH.name} not found: grade the accuracy (1-5) of answers {HUMAN_QUESTIONS} above, "
              "save them in that file and run again.")
        return
    grades = {int(k): v for k, v in json.loads(HUMAN_PATH.read_text(encoding="utf-8")).items()}
    assert sorted(grades) == HUMAN_QUESTIONS and all(v in (1, 2, 3, 4, 5) for v in grades.values()), \
        f"{HUMAN_PATH.name} needs a 1-5 score for each of questions {HUMAN_QUESTIONS}"
    print("\nHuman vs judge accuracy (8 answers):\n")
    print("| # | Human | Judge | Absolute difference |")
    print("| --- | --- | --- | --- |")
    diffs = []
    for i in HUMAN_QUESTIONS:
        judge_score = rows[i - 1]["scores"]["accuracy"]
        diffs.append(abs(grades[i] - judge_score))
        print(f"| {i} | {grades[i]} | {judge_score} | {diffs[-1]} |")
    within = sum(d <= 1 for d in diffs)
    print(f"\nMean absolute difference: {sum(diffs) / len(diffs):.3f} | within one point: {within} of 8 "
          f"({within / 8:.3f})")


def main() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    print("=== Task 6: evaluation of the assistant ===")
    print(f"Language model (answers and judge): {model_status()} | threshold {THRESHOLD:.2f}")

    rows, start = [], time.perf_counter()
    for i, q in enumerate(golden, start=1):
        r = answer(q["question"])
        top3 = [doc_id for doc_id, _ in rerank_search(q["question"])[:3]]
        context = "" if r["refused"] else policy_text(r["sources"][0])
        j = judge(q["question"], r["answer"], context, policy_text(q["expected_doc_id"]), r["refused"])
        rows.append({"i": i, "question": q["question"], "expected": q["expected_doc_id"], "answer": r["answer"],
                     "refused": r["refused"], "similarity": r["similarity"], "top": top3[0],
                     "hit3": q["expected_doc_id"] in top3, **j})
    print(f"Answered and judged 16 questions in {time.perf_counter() - start:.1f} s")

    print("\nJudge scores per answer:\n")
    print("| # | Answer | " + " | ".join(d.capitalize() for d in DIMENSIONS) + " | Judge | Accuracy reason |")
    print("| --- | --- | " + " | ".join("---" for _ in DIMENSIONS) + " | --- | --- |")
    for row in rows:
        scores = " | ".join(str(row["scores"][d]) for d in DIMENSIONS)
        print(f"| {row['i']} | {' '.join(row['answer'].split())} | {scores} | {row['judge']} | {row['reasons']['accuracy']} |")

    print("\nMean score per dimension (16 answers):\n")
    print("| " + " | ".join(d.capitalize() for d in DIMENSIONS) + " |")
    print("| " + " | ".join("---" for _ in DIMENSIONS) + " |")
    print("| " + " | ".join(f"{sum(r['scores'][d] for r in rows) / 16:.2f}" for d in DIMENSIONS) + " |")
    fallback = sum(r["judge"].startswith("overlap") for r in rows)
    print(f"Judged by the language model: {16 - fallback} | by the overlap fallback: {fallback}")

    print("\nComponent-wise failure table:\n")
    print("| # | Expected | Hit@3 (rerank) | Ranked first | Threshold guard | Judge accuracy | Stage that failed |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for row in rows:
        guard = f"{'refused' if row['refused'] else 'answered'} ({row['similarity']:.4f})"
        print(f"| {row['i']} | {row['expected']} | {'yes' if row['hit3'] else 'no'} | {row['top']} | {guard} "
              f"| {row['scores']['accuracy']} | {failed_stage(row)} |")
    stages = [failed_stage(r).split(" (")[0] for r in rows]
    print("Failures by stage: " + ", ".join(f"{s} {stages.count(s)}" for s in sorted(set(stages))))

    human_comparison(rows)


if __name__ == "__main__":
    main()

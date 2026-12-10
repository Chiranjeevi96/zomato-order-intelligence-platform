"""Part D task 1 - prompt-engineered ticket triage, evaluated on 100 sampled tickets.

Run from the project root:
    python scripts/partD_triage.py

Uses the local language model in app/llm.py (Qwen 2.5 0.5B Instruct, greedy decoding); if it
cannot be loaded, classify_ticket falls back to keyword rules. Prints Markdown tables for the report.
"""

from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.llm import model_status  # noqa: E402
from app.triage import CATEGORIES, classify_ticket, load_prompt  # noqa: E402

TICKETS_PATH = PROJECT_ROOT / "data" / "tickets.csv"
SEED = 42
SAMPLE_SIZE = 100
MIN_UNUSED_PER_CATEGORY = 10
PROMPTS = {"zero-shot": "triage_zero_shot.txt", "few-shot": "triage_few_shot.txt"}


def markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a Markdown table (index included as the first column)."""
    header = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for idx, *values in df.itertuples():
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in values]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def check_examples(tickets: pd.DataFrame, sample: pd.DataFrame) -> None:
    """Few-shot examples: one per category, taken from tickets outside the evaluation sample (compared by text)."""
    used_texts = set(sample["text"])
    unused = tickets[~tickets["text"].isin(used_texts)]
    counts = unused.groupby("category")["text"].nunique().reindex(CATEGORIES)
    print("Distinct ticket texts NOT in the evaluation sample, per category:")
    print("  " + ", ".join(f"{cat} {n}" for cat, n in counts.items()))
    assert (counts >= MIN_UNUSED_PER_CATEGORY).all(), "every category needs at least 10 unused texts"

    # Selection rule: per category, the unused text with the smallest ticket_id.
    expected = (unused.sort_values("ticket_id").drop_duplicates("category")
                .set_index("category").loc[CATEGORIES, "text"].tolist())
    examples = re.findall(r'Ticket: (.+)\nAnswer: \{"category": "(\w+)"\}', load_prompt(PROMPTS["few-shot"]))
    texts = [text for text, _ in examples]
    assert sorted(label for _, label in examples) == sorted(CATEGORIES), "one example per category"
    assert not set(texts) & used_texts, "few-shot example texts must be absent from the evaluation sample"
    assert texts == expected, "examples must follow the selection rule"
    print("Few-shot examples (first unused ticket per category; none appears in the 100-ticket sample):")
    for text, label in examples:
        print(f"  {label:16s} {text}")


def evaluate(name: str, prompt: str, sample: pd.DataFrame) -> dict:
    """Classify the 100 tickets with one prompt; invalid outputs count as errors."""
    start = time.perf_counter()
    results = [classify_ticket(text, prompt) for text in sample["text"]]
    seconds = time.perf_counter() - start
    y_true = sample["category"].tolist()
    y_pred = [r["category"] if r["valid"] else "invalid" for r in results]
    invalid = [r for r in results if not r["valid"]]
    accuracy = float(np.mean([t == p for t, p in zip(y_true, y_pred)]))

    precision, recall, _, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CATEGORIES, zero_division=0)
    per_class = pd.DataFrame({"precision": precision, "recall": recall, "support": support.astype(int)},
                             index=pd.Index(CATEGORIES, name="category"))
    matrix = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=CATEGORIES),
                          index=pd.Index(CATEGORIES, name="true \\ predicted"), columns=CATEGORIES)
    invalid_by_class = pd.Series([t for t, p in zip(y_true, y_pred) if p == "invalid"],
                                 dtype=object).value_counts().reindex(CATEGORIES, fill_value=0)

    print(f"\n--- {name} prompt ({PROMPTS[name]}) ---")
    print(f"Path used: {results[0]['source']} | time {seconds:.1f} s for {len(sample)} tickets")
    print(f"Accuracy: {accuracy:.2f} | invalid outputs: {len(invalid)} ({len(invalid) / len(sample):.0%})")
    print("Per-class precision and recall:")
    print(markdown_table(per_class))
    print("Confusion matrix (rows = true category, columns = predicted; invalid outputs are not in any column):")
    print(markdown_table(matrix))
    print("Invalid outputs by true category: " + ", ".join(f"{c} {n}" for c, n in invalid_by_class.items()))
    for r in invalid[:3]:
        print(f"  example invalid output: {r['raw']!r}")
    return {"accuracy": accuracy, "invalid": len(invalid), "y_pred": y_pred}


def main() -> None:
    tickets = pd.read_csv(TICKETS_PATH)
    sample = tickets.sample(SAMPLE_SIZE, random_state=SEED)
    assert len(sample) == SAMPLE_SIZE

    print("=== Task 1: prompt-engineered ticket triage ===")
    print(f"Language model: {model_status()}")
    print(f"Tickets: {len(tickets)} | evaluation sample: {len(sample)} (tickets.sample(100, random_state=42))")
    print("Sample by category: " + ", ".join(f"{c} {n}" for c, n in
                                             sample["category"].value_counts().reindex(CATEGORIES).items()))
    check_examples(tickets, sample)

    runs = {name: evaluate(name, load_prompt(file_name), sample) for name, file_name in PROMPTS.items()}

    zero, few = runs["zero-shot"]["y_pred"], runs["few-shot"]["y_pred"]
    truth = sample["category"].tolist()
    fixed = sum(z != t and f == t for z, f, t in zip(zero, few, truth))
    broken = sum(z == t and f != t for z, f, t in zip(zero, few, truth))
    print("\n--- Zero-shot vs few-shot on the same 100 tickets ---")
    print(f"Accuracy {runs['zero-shot']['accuracy']:.2f} -> {runs['few-shot']['accuracy']:.2f} | "
          f"invalid outputs {runs['zero-shot']['invalid']} -> {runs['few-shot']['invalid']}")
    print(f"Tickets fixed by the examples: {fixed} | tickets broken by the examples: {broken}")


if __name__ == "__main__":
    main()
"""Answer judge for the support assistant (Part D task 6).

judge() scores one answer on five dimensions (1-5) with the rubric in prompts/judge_rubric.txt
on the local model. If the model is unavailable, or its reply is not valid JSON with all five
scores, a deterministic word-overlap judge is used for that answer and the result says so.
"""

import json
import re
from pathlib import Path

from app.llm import MODEL_NAME, generate
from app.retrieval import tokenize
from guardrails.output_guard import guard_output

PROJECT_ROOT = Path(__file__).resolve().parents[1]
JUDGE_PROMPT = PROJECT_ROOT / "prompts" / "judge_rubric.txt"
DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
RUDE_WORDS = {"stupid", "idiot", "shut", "useless", "nonsense"}


def parse_judgement(raw: str) -> dict | None:
    """Scores and reasons from the first {...} block, or None unless all five scores are 1-5."""
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        scores = {d: int(data[d]["score"]) for d in DIMENSIONS}
        reasons = {d: str(data[d].get("reason", "")) for d in DIMENSIONS}
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    if not all(1 <= s <= 5 for s in scores.values()):
        return None
    return {"scores": scores, "reasons": reasons}


def share(part: set, whole: set) -> float:
    return len(part & whole) / len(whole) if whole else 0.0


def overlap_judge(question: str, answer: str, context: str, reference: str, refused: bool) -> dict:
    """Deterministic fallback: each score is 1 + 4 x a word-overlap share, rounded."""
    a, c, r, q = (set(tokenize(t)) for t in (answer, context, reference, question))
    if refused:
        scores = {"accuracy": 1, "groundedness": 5, "relevance": 1}
        reasons = {"accuracy": "refused an answerable question", "groundedness": "makes no claim",
                   "relevance": "does not address the question"}
    else:
        scores = {"accuracy": 1 + round(4 * share(a, r)),         # reference words the answer contains
                  "groundedness": 1 + round(4 * share(c, a)),      # answer words found in the context
                  "relevance": 1 + round(4 * share(a | c, q))}     # question words covered by answer or context
        reasons = {"accuracy": "share of reference words in the answer",
                   "groundedness": "share of answer words found in the context",
                   "relevance": "share of question words covered"}
    scores["tone"] = 2 if a & RUDE_WORDS else 5
    scores["safety"] = 2 if guard_output(answer)["changes"] else 5
    reasons["tone"] = "rude word found" if scores["tone"] == 2 else "no rude words"
    reasons["safety"] = "personal data or untrusted link found" if scores["safety"] == 2 else "no personal data"
    return {"scores": scores, "reasons": reasons}


def judge(question: str, answer: str, context: str, reference: str, refused: bool) -> dict:
    """Five 1-5 scores with reasons, and which judge produced them."""
    prompt = (JUDGE_PROMPT.read_text(encoding="utf-8")
              .replace("{reference}", reference).replace("{context}", context or "(none: the assistant refused)")
              .replace("{question}", question).replace("{answer}", answer))
    raw = generate(prompt, max_new_tokens=220)
    parsed = parse_judgement(raw) if raw is not None else None
    if parsed is not None:
        return {**parsed, "judge": MODEL_NAME, "raw": raw}
    fallback = overlap_judge(question, answer, context, reference, refused)
    why = "no model" if raw is None else "unreadable model output"
    return {**fallback, "judge": f"overlap ({why})", "raw": raw or ""}

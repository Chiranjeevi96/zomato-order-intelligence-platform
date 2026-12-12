"""Grounded policy answers with a similarity-threshold guardrail (Part D task 4).

answer(question) works in three steps:
    1. dense search gives the top cosine similarity (1 - Chroma distance); below the threshold
       the assistant refuses instead of answering,
    2. otherwise the best retriever from task 3 (rerank) picks the top policy,
    3. that policy goes into prompts/rag_answer.txt and the local model answers from it.
Without a model, the answer is the retrieved policy text verbatim, as the brief allows.
"""

import re
from pathlib import Path

from app.llm import MODEL_NAME, generate
from app.retrieval import dense_search, load_corpus, rerank_search

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAG_PROMPT = PROJECT_ROOT / "prompts" / "rag_answer.txt"

REFUSAL = "I don't have information about that. Please contact support."
THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
THRESHOLD = 0.45   # highest combined rate in the sweep (scripts/partD_rag_answers.py)

_policies = {}


def policy_text(doc_id: str) -> str:
    if not _policies:
        _policies.update({d["doc_id"]: d["text"] for d in load_corpus()})
    return _policies[doc_id]


def top_similarity(question: str) -> tuple[str, float]:
    """The dense retriever's best document and its cosine similarity."""
    return dense_search(question, n=1)[0]


def says_unknown(text: str) -> bool:
    """True if a generated answer says it does not know (a refusal by the model itself)."""
    return bool(re.search(r"\b(do not know|don't know|not sure|no information)\b", text, flags=re.IGNORECASE))


def generate_answer(question: str, doc_id: str) -> tuple[str, str]:
    """Answer from one policy; returns (answer, how it was produced)."""
    context = policy_text(doc_id)
    prompt = (RAG_PROMPT.read_text(encoding="utf-8")
              .replace("{doc_id}", doc_id).replace("{context}", context).replace("{question}", question))
    raw = generate(prompt, max_new_tokens=80)
    if raw is None:
        return context, "retrieved text (fallback)"
    return raw, MODEL_NAME


def answer(question: str, threshold: float = THRESHOLD) -> dict:
    """Answer, refusal flag, sources and the threshold decision for one question."""
    dense_doc, similarity = top_similarity(question)
    if similarity < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "similarity": similarity,
                "dense_top": dense_doc, "produced_by": "threshold guard"}
    doc_id = rerank_search(question)[0][0]
    text, produced_by = generate_answer(question, doc_id)
    return {"answer": text, "refused": False, "sources": [doc_id], "similarity": similarity,
            "dense_top": dense_doc, "produced_by": produced_by}

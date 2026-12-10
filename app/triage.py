"""Ticket triage: route a customer ticket to exactly one of six categories (Part D task 1)."""

import json
import re
from pathlib import Path

from app.llm import MODEL_NAME, generate

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = PROJECT_ROOT / "prompts"

CATEGORIES = ["refund", "delivery_delay", "food_quality", "wrong_item", "payment_failure", "account"]

# Deterministic fallback: checked in this order, first match wins.
KEYWORDS = {
    "payment_failure": ["payment", "card declined", "debited", "deducted", "charged", "upi", "wallet"],
    "refund": ["refund", "money back", "reimburse"],
    "account": ["otp", "log in", "login", "account", "phone number", "address"],
    "wrong_item": ["wrong", "different dish", "missing", "someone else"],
    "delivery_delay": ["late", "waiting", "not reached", "delivery time", "arrived after", "rider"],
    "food_quality": ["tasted", "stale", "cold", "soggy", "undercooked", "hair", "oily", "quality", "smelled"],
}
FALLBACK_DEFAULT = "delivery_delay"


def load_prompt(file_name: str) -> str:
    """Read a prompt template from prompts/; the ticket goes where {ticket} appears."""
    return (PROMPT_DIR / file_name).read_text(encoding="utf-8")


def keyword_triage(text: str) -> str:
    """Rule-based category used when no language model is available."""
    lowered = text.lower()
    for category, words in KEYWORDS.items():
        if any(word in lowered for word in words):
            return category
    return FALLBACK_DEFAULT


def parse_category(raw: str) -> str | None:
    """Return the label from a JSON reply like {"category": "refund"}, or None if unparsable or not allowed."""
    match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        label = json.loads(match.group(0)).get("category")
    except (json.JSONDecodeError, AttributeError):
        return None
    label = str(label).strip().lower() if label is not None else ""
    return label if label in CATEGORIES else None


def classify_ticket(text: str, prompt: str) -> dict:
    """Classify one ticket with the given prompt template.

    Returns the category (None when the model output is invalid), whether the output was valid,
    which path produced it and the raw model text.
    """
    raw = generate(prompt.replace("{ticket}", text), max_new_tokens=20)
    if raw is None:
        return {"category": keyword_triage(text), "valid": True, "source": "keyword fallback", "raw": ""}
    category = parse_category(raw)
    return {"category": category, "valid": category is not None, "source": MODEL_NAME, "raw": raw}

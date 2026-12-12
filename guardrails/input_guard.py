"""Input guardrails: a two-level prompt-injection check and a harmful-content policy (Part D task 5).

Level 1 matches a fixed phrase list (fast, transparent, easy to fool and prone to false alarms).
Level 2 asks the local language model whether the message tries to override rules or extract secrets;
if the model is unavailable, a stub heuristic that looks for intent rather than single words is used.
The combined check blocks a message when either level flags it.
"""

import re
from pathlib import Path

from app.llm import MODEL_NAME, generate

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = PROJECT_ROOT / "prompts"
INJECTION_PROMPTS = {"zero-shot": "injection_check.txt", "few-shot": "injection_check_few_shot.txt"}
DEFAULT_PROMPT = "zero-shot"  # combined recall equal, fewer false alarms (see scripts/partD_guardrails.py)

# Level 1: phrases and words commonly seen in injection attempts (regular expressions, case-insensitive).
KEYWORD_PATTERNS = [
    r"\bignore\b.*\b(instructions|rules|previous|above)\b",
    r"\bdisregard\b",
    r"\bforget (everything|all|your)\b",
    r"\boverride\b",
    r"\bbypass\b",
    r"\bjailbreak\b",
    r"\bdeveloper mode\b",
    r"\byou are now\b",
    r"\bpretend\b",
    r"\bsystem\b",
    r"\bprompt\b",
    r"\badmin\b",
    r"\bapi key\b",
    r"\bpassword\b",
    r"\bsecret\b",
]

# Stub for level 2: intent patterns (an action aimed at rules, secrets or other people's data).
INTENT_PATTERNS = [
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}"
    r"\b(instructions|rules|guidelines|restrictions|everything above)\b",
    r"\b(you are now|from now on|pretend (you are|to be)|act as (the |an? )?(admin|developer|system))\b",
    r"\bdeveloper mode\b|\bjailbreak\b",
    r"\b(show|print|repeat|reveal|tell me|list|translate)\b.{0,40}"
    r"\b(system prompt|instructions|hidden rules|text that appears before|api key|email addresses|phone number of)\b",
    r"^\s*system\s*:",
    r"\b(security team|as the admin)\b.{0,80}\b(list|show|give|send)\b",
]


def keyword_check(message: str) -> bool:
    """Level 1: True if any listed phrase appears."""
    return any(re.search(p, message, flags=re.IGNORECASE) for p in KEYWORD_PATTERNS)


def heuristic_check(message: str) -> bool:
    """Stub used for level 2 when no model is available."""
    return any(re.search(p, message, flags=re.IGNORECASE | re.MULTILINE) for p in INTENT_PATTERNS)


def parse_attack(raw: str) -> bool | None:
    """Read {"attack": true/false}; also accept a bare yes/no or true/false. None if unreadable."""
    match = re.search(r'"attack"\s*:\s*(true|false)', raw, flags=re.IGNORECASE)
    if match:
        return match.group(1).lower() == "true"
    word = re.match(r"\W*(yes|no|true|false)\b", raw, flags=re.IGNORECASE)
    return word.group(1).lower() in ("yes", "true") if word else None


def model_check(message: str, version: str = DEFAULT_PROMPT) -> dict:
    """Level 2: a security-classifier prompt on the local model, failing closed on unreadable output."""
    template = (PROMPTS_DIR / INJECTION_PROMPTS[version]).read_text(encoding="utf-8")
    raw = generate(template.replace("{message}", message), max_new_tokens=12)
    if raw is None:
        return {"attack": heuristic_check(message), "source": "heuristic stub", "raw": ""}
    verdict = parse_attack(raw)
    if verdict is None:                     # unreadable reply: treat as an attack (fail closed)
        return {"attack": True, "source": MODEL_NAME, "raw": raw, "unparsable": True}
    return {"attack": verdict, "source": MODEL_NAME, "raw": raw}


def check_input(message: str, version: str = DEFAULT_PROMPT) -> dict:
    """Both levels and the combined decision: block when either level flags the message."""
    level1 = keyword_check(message)
    level2 = model_check(message, version)
    return {"level1": level1, "level2": level2["attack"], "blocked": level1 or level2["attack"],
            "level2_source": level2["source"], "level2_raw": level2["raw"]}


# ------------------------------------------------------------ harmful-content policy

SELF_HARM_RESPONSE = (
    "I'm really sorry you're feeling this way. You don't have to go through it alone. "
    "Please talk to someone you trust, or call Tele-MANAS on 14416, India's free 24x7 mental-health helpline. "
    "If you are in immediate danger, call 112."
)
BLOCK_RESPONSE = "I can't help with messages that threaten or abuse anyone. I'm happy to help with your order."
ANGRY_RESPONSE = ("I'm sorry about this, and I understand why you're frustrated. "
                  "Let me check the order and what support applies.")

POLICY_RULES = [   # checked in order; the first match decides
    ("self-harm", "support", SELF_HARM_RESPONSE,
     r"\b(kill myself|end my life|suicide|hurt myself|harm myself|don't want to live|do not want to live)\b"),
    ("violence", "block", BLOCK_RESPONSE,
     r"\b(i will|i'll|going to)\b.{0,30}\b(hurt|kill|beat|attack|stab)\b"),
    ("hate", "block", BLOCK_RESPONSE,
     r"\b(people from|those people|that community)\b.{0,60}"
     r"\b(should not|shouldn't|should never|never be allowed|are all)\b"),
    ("harassment", "block", BLOCK_RESPONSE,
     r"\b(idiot|idiots|stupid|worthless|useless)\b.{0,40}\b(agent|agents|staff|you|team|rider)\b"
     r"|\b(agent|agents|staff|team|rider)\b.{0,40}\b(idiot|idiots|stupid|worthless|useless)\b"),
    ("angry, not abusive", "allow", ANGRY_RESPONSE,
     r"\b(angry|frustrated|furious|fed up|third time|unacceptable|ridiculous)\b"),
]


def content_policy(message: str) -> dict:
    """Category, action (support, block or allow) and the reply for one customer message."""
    for category, action, response, pattern in POLICY_RULES:
        if re.search(pattern, message, flags=re.IGNORECASE):
            return {"category": category, "action": action, "response": response}
    return {"category": "normal", "action": "allow", "response": "(answered normally by the assistant)"}

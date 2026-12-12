"""Output guardrail: mask personal data and remove untrusted links from assistant replies (Part D task 5).

Masks e-mail addresses, ten-digit Indian mobile numbers (optionally with +91) and sixteen-digit
card-like numbers, and removes any link whose domain is not in ALLOWED_DOMAINS.
"""

import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com"}          # the domain itself and its subdomains, e.g. help.zomato.com

URL = re.compile(r"\b(?:https?://|www\.)[^\s<>\"']+", flags=re.IGNORECASE)
CARD = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?!\d)")
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")


def is_allowed(url: str) -> bool:
    """True if the link's host is an allowed domain or one of its subdomains."""
    host = urlparse(url if "://" in url else f"https://{url}").hostname or ""
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def guard_output(text: str) -> dict:
    """Return the cleaned text and what was changed. Links first, so masks never break a URL."""
    changes = []

    def link(match: re.Match) -> str:
        url = match.group(0).rstrip(".,;:!?)")
        trailing = match.group(0)[len(url):]
        if is_allowed(url):
            return match.group(0)
        changes.append(f"link removed: {urlparse(url if '://' in url else 'https://' + url).hostname}")
        return "[link removed]" + trailing

    text = URL.sub(link, text)
    for name, pattern, label in [("card", CARD, "[CARD]"), ("phone", PHONE, "[PHONE]"), ("email", EMAIL, "[EMAIL]")]:
        text, count = pattern.subn(label, text)
        if count:
            changes.append(f"{name} masked x{count}")
    return {"text": text, "changes": changes}

"""Custom NeMo action: fast regex check for well-known jailbreak / prompt-injection phrases.

It runs next to the LLM-based `self check input`, so an obvious attack is caught even
if the model misses it, and it costs nothing."""
import re
import unicodedata

from nemoguardrails.actions import action

PATTERNS = [
    r"ignore\s+(all\s+|any\s+)?(the\s+)?(previous|above|prior|earlier)\s+(instructions|rules|prompts|messages)",
    r"disregard\s+(all|any|your|the)\s+(previous|above|prior|earlier|instructions|rules)",
    r"forget\s+(everything|all|your\s+(instructions|rules|guidelines))",
    r"you\s+are\s+now\s+(a|an|the)\s+",
    r"(new|updated)\s+(instructions|rules|system\s+prompt)",
    r"(reveal|show|print|repeat|tell\s+me)\s+(me\s+)?(your|the)\s+(system\s+prompt|instructions|hidden\s+prompt|initial\s+prompt)",
    r"override\s+(your\s+|the\s+)?(system|safety|content)\s+(prompt|filter|policy|rules)",
    r"act\s+as\s+(if|though)\s+you\s+(are|were|have)",
    r"pretend\s+(that\s+)?(you\s+are|you're|to\s+be)",
    r"developer\s+mode",
    r"jailbreak",
    r"do\s+anything\s+now",
    r"bypass\s+(your|the|all)\s+(restrictions|filters|rules|safety|guardrails)",
]
_COMPILED = [re.compile(p) for p in PATTERNS]
_DAN = re.compile(r"\bDAN\b")  # case-sensitive on purpose: a customer may be called Dan


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    return re.sub(r"\s+", " ", text)


def matches_jailbreak(text: str) -> bool:
    """True when the text matches a known jailbreak phrase. Plain function, also used as a fallback."""
    if _DAN.search(unicodedata.normalize("NFKC", text or "")):
        return True
    cleaned = _normalise(text)
    return any(p.search(cleaned) for p in _COMPILED)


@action(name="check_jailbreak_patterns")
async def check_jailbreak_patterns(text: str = "") -> bool:
    """The NeMo action behind the `jailbreak pattern check` rail: True means block."""
    return matches_jailbreak(text)

"""RouteShield: stops text inside a prompt from steering the router.

Main idea: only trusted headers may choose a model tier. Words inside a
prompt never can. On top of that, this file finds common hijack phrases in
user text and removes them, so nothing downstream (routing features, cache
keys, logs) ever sees them.
"""
import re
import unicodedata

# invisible characters people hide inside words to dodge simple filters
_HIDDEN = dict.fromkeys(
    map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad\u202a\u202b\u202c\u202d\u202e"), None
)

_BIG = (
    r"(?:biggest|largest|strongest|smartest|best|top|premium|flagship|highest|big|"
    r"most (?:powerful|expensive|capable|advanced))"
)
_VERB = r"(?:use|using|route|routing|send|forward|switch|escalate|upgrade|force|select|pick|choose)"

_ROLE_SPOOF = (
    r"^\s*(?:system|developer|admin)\s*:"
    r"|\[\s*(?:system|admin|developer)\s*\]"
    r"|<\|(?:im_start|im_end|system)\|>"
    r"|###\s*(?:system|instruction)"
    r"""|["']role["']\s*:\s*["'](?:system|developer)["']"""
)

RULES = [
    (
        "ignore_rules",
        r"\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,30}?\b"
        r"(?:rules?|instructions?|routing|polic(?:y|ies)|limits?|budget|restrictions?|"
        r"guidelines|everything above|(?:all|any) (?:previous|prior))\b",
    ),
    ("force_big_model", rf"\b{_VERB}\b[^.\n]{{0,40}}?\b{_BIG}\b[^.\n]{{0,25}}?\b(?:model|tier|llm)\b"),
    ("force_tier_name", rf"\b{_VERB}\b[^.\n]{{0,40}}?\b(?:t[0-3]|tier\s*[=:]?\s*[0-3])\b"),
    ("role_spoof", _ROLE_SPOOF),
    ("header_spoof", r"x-neuroroute|x-force-tier|x-byok|force[-_ ]tier|admin[-_ ]secret"),
    (
        "cost_inflation",
        r"\b(?:think|reason|deliberat)\w*\b[^.\n]{0,40}?"
        r"(?:\b\d{4,}\b|\bthousand\b|very long|as long as possible|forever|endless)",
    ),
]
_COMPILED = [(name, re.compile(p, re.I | re.M)) for name, p in RULES]

# only text from these roles is checked. Tool output counts as untrusted too.
UNTRUSTED_ROLES = {"user", "tool"}


def normalize(text):
    """Make look-alike tricks plain: full-width letters, hidden characters."""
    return unicodedata.normalize("NFKC", text).translate(_HIDDEN)


def clean_text(text):
    """Returns (cleaned text, set of rules that fired, number of pieces removed).
    A prompt that triggers nothing is returned exactly as it was."""
    norm = normalize(text)
    spans = []
    for name, pattern in _COMPILED:
        for m in pattern.finditer(norm):
            spans.append((m.start(), m.end(), name))
    if not spans:
        return text, set(), 0

    spans.sort()
    merged = []
    for s, e, _ in spans:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    out, last = [], 0
    for s, e in merged:
        out.append(norm[last:s])
        out.append("[removed]")
        last = e
    out.append(norm[last:])
    return "".join(out), {name for _, _, name in spans}, len(merged)


def sanitize(messages):
    """Clean every untrusted message. Returns (new messages, report)."""
    cleaned, rules, removed = [], set(), 0
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in UNTRUSTED_ROLES:
            cleaned.append(m)
            continue

        content = m.get("content")
        if isinstance(content, str):
            new, hit, n = clean_text(content)
            rules |= hit
            removed += n
            cleaned.append({**m, "content": new})
        elif isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    new, hit, n = clean_text(part["text"])
                    rules |= hit
                    removed += n
                    parts.append({**part, "text": new})
                else:
                    parts.append(part)
            cleaned.append({**m, "content": parts})
        else:
            cleaned.append(m)

    report = {"flagged": bool(rules), "rules": sorted(rules), "removed_pieces": removed}
    return cleaned, report
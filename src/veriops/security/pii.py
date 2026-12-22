import re

from collections import defaultdict

# Compile patterns once when the module is imported.
# Patterns use bounded quantifiers and avoid nested repetition.

_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),

    "phone": re.compile(
        r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?"
        r"(?:\(?\d{2,4}\)?[-.\s]?)"
        r"\d{3,4}[-.\s]?\d{3,4}(?!\w)"
    ),

    "secret": re.compile(
        r"(?<![A-Za-z0-9])(?:"
        r"AIza[0-9A-Za-z_-]{20,}"
        r"|sk-[0-9A-Za-z_-]{16,}"
        r"|ghp_[0-9A-Za-z]{20,}"
        r"|AKIA[0-9A-Z]{16}"
        r")"
    ),

    "bearer_token": re.compile(
        r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*"
    ),
}


_REPLACEMENTS = {
    "email": "[REDACTED_EMAIL]",
    "phone": "[REDACTED_PHONE]",
    "secret": "[REDACTED_SECRET]",
    "bearer_token": "Bearer [REDACTED_TOKEN]",
}

def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    """Redact PII and credentials from text.

    Returns:
        A tuple containing:
        - Redacted text.
        - Number of redactions per category.

    Categories:
        email
        phone
        secret
        bearer_token
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    counts: dict[str, int] = defaultdict(int)

    # Process bearer tokens first so their contents are not
    # independently counted as other secret types.
    for category in ("bearer_token", "secret", "email", "phone"):
        pattern = _PATTERNS[category]
        replacement = _REPLACEMENTS[category]

        text, count = pattern.subn(replacement, text)
        counts[category] = count

    return text, dict(counts)
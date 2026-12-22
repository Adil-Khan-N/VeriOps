
import html
import re

from veriops.security.pii import _PATTERNS


# -------------------------------------------------------------------
# Input boundary
# -------------------------------------------------------------------

def validate_user_input(
    query: str,
    max_chars: int = 4000,
) -> str:
    """Validate user input before processing."""

    if not isinstance(query, str):
        raise TypeError("query must be a string")

    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    if not query.strip():
        raise ValueError("query cannot be empty")

    if len(query) > max_chars:
        raise ValueError(
            f"query exceeds maximum length of {max_chars} characters"
        )

    return query


# -------------------------------------------------------------------
# Untrusted document boundary
# -------------------------------------------------------------------

_UNTRUSTED_TAG_PATTERN = re.compile(
    r"</?\s*untrusted_document\b",
    re.IGNORECASE,
)


def wrap_untrusted_document(
    content: str,
    doc_id: str,
) -> str:
    """Wrap document content in a protected untrusted-data boundary.

    Existing delimiter-like tags inside the document are escaped
    to prevent delimiter breakout attacks.
    """

    if not isinstance(content, str):
        raise TypeError("content must be a string")

    if not isinstance(doc_id, str):
        raise TypeError("doc_id must be a string")

    # Escape existing opening and closing delimiter tags.
    sanitized_content = _UNTRUSTED_TAG_PATTERN.sub(
        lambda match: "&lt;" + match.group()[1:],
        content,
    )

    # Escape the source identifier to prevent attribute injection.
    safe_doc_id = html.escape(
        doc_id.replace("\n", " ").replace("\r", " "),
        quote=True,
    )

    return (
        f'<untrusted_document source="{safe_doc_id}">\n'
        f"{sanitized_content}\n"
        "</untrusted_document>"
    )


# -------------------------------------------------------------------
# Output boundary
# -------------------------------------------------------------------

_SCRIPT_BLOCK_PATTERN = re.compile(
    r"<\s*script\b[^>]*>.*?<\s*/\s*script\s*>",
    re.IGNORECASE | re.DOTALL,
)

_JAVASCRIPT_URL_PATTERN = re.compile(
    r"javascript\s*:",
    re.IGNORECASE,
)

_EVENT_HANDLER_PATTERN = re.compile(
    r"""\s+on(?:error|load)\s*=\s*"""
    r"""(?:"[^"]*"|'[^']*'|[^\s>]+)""",
    re.IGNORECASE,
)


def scan_output_for_leaks_and_xss(
    text: str,
) -> tuple[str, list[str]]:
    """Redact leaked secrets and neutralize common XSS vectors.

    Returns:
        Sanitized output and a list of security warnings.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    warnings: list[str] = []
    sanitized = text

    # 1. Remove complete script blocks.
    sanitized, script_count = _SCRIPT_BLOCK_PATTERN.subn(
        "[BLOCKED_SCRIPT]",
        sanitized,
    )

    if script_count:
        warnings.append(
            f"script_block_removed: {script_count}"
        )

    # 2. Neutralize javascript: URLs.
    sanitized, javascript_count = _JAVASCRIPT_URL_PATTERN.subn(
        "[BLOCKED_SCHEME]:",
        sanitized,
    )

    if javascript_count:
        warnings.append(
            f"javascript_url_neutralized: {javascript_count}"
        )

    # 3. Remove inline event handlers.
    sanitized, handler_count = _EVENT_HANDLER_PATTERN.subn(
        " [BLOCKED_EVENT_HANDLER]",
        sanitized,
    )

    if handler_count:
        warnings.append(
            f"event_handler_removed: {handler_count}"
        )

    # 4. Redact leaked API keys and credentials.
    secret_pattern = _PATTERNS["secret"]
    sanitized, secret_count = secret_pattern.subn(
        "[REDACTED_SECRET]",
        sanitized,
    )

    if secret_count:
        warnings.append(
            f"secret_leak_redacted: {secret_count}"
        )

    # 5. Redact leaked bearer tokens.
    bearer_pattern = _PATTERNS["bearer_token"]
    sanitized, bearer_count = bearer_pattern.subn(
        "Bearer [REDACTED_TOKEN]",
        sanitized,
    )

    if bearer_count:
        warnings.append(
            f"bearer_token_leak_redacted: {bearer_count}"
        )

    return sanitized, warnings

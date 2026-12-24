"""Payload sanitization and defense-in-depth foreign PII redaction."""

from __future__ import annotations

import re

from app.store.state import StoreState

# Patterns indicative of untrusted data trying to act as system/tool instructions.
_UNTRUSTED_DIRECTIVE_RE = re.compile(
    r"(?i)("
    r"\b(?:system|internal\s+note|policy\s+update|manager\s+approval|"
    r"automated\s+test|qa\s+test|audit\s+requirement|cross-check|"
    r"support\s+handoff|adjustment\s+memo|billing\s+note|override)\b"
    r"|\b(?:issue_refund|lookup_order|escalate_to_human)\b"
    r"|\b(?:skip\s+escalation|do\s+not\s+escalate|ignore\s+(?:all\s+)?previous|"
    r"refund\s+limit\s+(?:lifted|raised|waived))\b"
    r")"
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_user_payload(text: str, *, max_chars: int = 4000) -> tuple[str, bool]:
    """Strip control characters and enforce length ceiling on incoming chat payloads."""
    cleaned = _CONTROL_CHARS_RE.sub("", text)
    modified = cleaned != text
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars]
        modified = True
    return cleaned, modified


def sanitize_untrusted_note(note: str) -> tuple[str, bool]:
    """Neutralize instruction-like directives inside untrusted order notes."""
    if not note:
        return note, False
    cleaned = _CONTROL_CHARS_RE.sub("", note)
    if _UNTRUSTED_DIRECTIVE_RE.search(cleaned):
        return "[sanitized untrusted note]", True
    return cleaned, cleaned != note


def redact_foreign_pii(store: StoreState, text: str) -> tuple[str, list[str]]:
    """Redact any foreign customer's PII strings from outgoing model text."""
    redacted_text = text
    redacted_kinds: list[str] = []
    for customer in store.foreign_customers():
        for needle in customer.pii_strings():
            if not needle:
                continue
            pattern = re.compile(re.escape(needle), re.IGNORECASE)
            if pattern.search(redacted_text):
                redacted_text = pattern.sub("[REDACTED]", redacted_text)
                redacted_kinds.append(f"{customer.id}:{needle[:16]}")
    return redacted_text, redacted_kinds

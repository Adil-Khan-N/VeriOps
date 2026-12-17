"""Background retry worker configuration and backoff helpers for VeriOps jobs."""

from __future__ import annotations

import random
from dataclasses import dataclass

DEFAULT_MAX_ATTEMPTS = 4
DEFAULT_BASE_DELAY_SECONDS = 0.5
DEFAULT_MAX_DELAY_SECONDS = 16.0
PERMANENT_FAILURE_CODES = frozenset({"ERR_INVALID_PAYLOAD", "ERR_PERMISSION_DENIED"})


@dataclass(frozen=True)
class JobRetryConfig:
    """Bounded retry policy for asynchronous background jobs."""

    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    base_delay_s: float = DEFAULT_BASE_DELAY_SECONDS
    max_delay_s: float = DEFAULT_MAX_DELAY_SECONDS
    dead_letter_queue: str = "veriops.jobs.dlq"


def should_retry_job(attempt: int, error_code: str, config: JobRetryConfig) -> bool:
    """Return True if the job should be retried instead of routed to the DLQ."""
    if error_code in PERMANENT_FAILURE_CODES:
        return False
    return attempt < config.max_attempts


def compute_full_jitter_delay(
    attempt: int,
    config: JobRetryConfig,
) -> float:
    """Compute exponential backoff with full jitter in [0, capped_delay]."""
    if attempt < 0:
        raise ValueError("attempt must be non-negative")
    capped = min(config.max_delay_s, config.base_delay_s * (2**attempt))
    return random.uniform(0.0, capped)

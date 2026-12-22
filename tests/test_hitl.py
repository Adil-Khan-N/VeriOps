
"""Offline tests for Human-in-the-Loop action execution."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from veriops.workflows.hitl import (
    AuditEntry,
    HITLActionExecutor,
    JSONLAuditLogger,
)

# ---------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------


@pytest.fixture
def audit_logger(tmp_path: Path) -> JSONLAuditLogger:
    return JSONLAuditLogger(tmp_path / "audit.jsonl")


def make_action(
    tool_name: str = "create_ticket",
    idempotency_key: str = "ticket-123",
    args: dict | None = None,
) -> SimpleNamespace:
    """Create a lightweight ProposedAction-like object."""

    return SimpleNamespace(
        tool_name=tool_name,
        args=args if args is not None else {"title": "BM25 bug"},
        reason="Investigate BM25 retrieval failure",
        idempotency_key=idempotency_key,
    )


# ---------------------------------------------------------
# 1. Rejected actions
# ---------------------------------------------------------


def test_rejected_action_never_calls_handler(
    audit_logger: JSONLAuditLogger,
) -> None:
    """Explicit rejection must prevent handler execution."""

    calls = 0

    def handler(args: dict) -> str:
        nonlocal calls
        calls += 1
        return "Ticket created"

    executor = HITLActionExecutor(
        handlers={"create_ticket": handler},
        audit_logger=audit_logger,
    )

    action = make_action()

    entry = asyncio.run(
        executor.execute(
            action=action,
            approved=False,
            user_id="test-user",
        )
    )

    assert calls == 0
    assert entry.decision == "rejected"

    audit_entries = audit_logger.load_all()

    assert len(audit_entries) == 1
    assert audit_entries[0].decision == "rejected"
    assert audit_entries[0].tool_name == "create_ticket"


# ---------------------------------------------------------
# 2. Approved actions
# ---------------------------------------------------------


def test_approved_action_executes_once(
    audit_logger: JSONLAuditLogger,
) -> None:
    """An approved allow-listed action executes successfully."""

    calls = 0

    def handler(args: dict) -> str:
        nonlocal calls
        calls += 1

        assert args["title"] == "BM25 bug"

        return "Ticket created successfully"

    executor = HITLActionExecutor(
        handlers={"create_ticket": handler},
        audit_logger=audit_logger,
    )

    entry = asyncio.run(
        executor.execute(
            action=make_action(),
            approved=True,
            user_id="test-user",
        )
    )

    assert calls == 1
    assert entry.decision == "executed"
    assert entry.result_summary == "Ticket created successfully"

    audit_entries = audit_logger.load_all()

    assert len(audit_entries) == 1
    assert audit_entries[0].decision == "executed"


# ---------------------------------------------------------
# 3. Idempotency
# ---------------------------------------------------------


def test_duplicate_idempotency_key_skips_handler(
    audit_logger: JSONLAuditLogger,
) -> None:
    """Executing the same idempotency key twice must not duplicate work."""

    calls = 0

    def handler(args: dict) -> str:
        nonlocal calls
        calls += 1
        return "Ticket created"

    executor = HITLActionExecutor(
        handlers={"create_ticket": handler},
        audit_logger=audit_logger,
    )

    action = make_action(
        idempotency_key="unique-ticket-123"
    )

    first_entry = asyncio.run(
        executor.execute(
            action=action,
            approved=True,
            user_id="test-user",
        )
    )

    second_entry = asyncio.run(
        executor.execute(
            action=action,
            approved=True,
            user_id="test-user",
        )
    )

    assert calls == 1

    assert first_entry.decision == "executed"
    assert second_entry.decision == "duplicate_skipped"

    audit_entries = audit_logger.load_all()

    assert len(audit_entries) == 2
    assert audit_entries[0].decision == "executed"
    assert audit_entries[1].decision == "duplicate_skipped"


# ---------------------------------------------------------
# 4. Allow-list enforcement
# ---------------------------------------------------------


def test_unknown_tool_name_raises_value_error(
    audit_logger: JSONLAuditLogger,
) -> None:
    """An unknown tool must never execute."""

    calls = 0

    def handler(args: dict) -> str:
        nonlocal calls
        calls += 1
        return "Executed"

    executor = HITLActionExecutor(
        handlers={"create_ticket": handler},
        audit_logger=audit_logger,
    )

    action = make_action(
        tool_name="delete_repository"
    )

    with pytest.raises(ValueError, match="Unknown"):
        asyncio.run(
            executor.execute(
                action=action,
                approved=True,
                user_id="test-user",
            )
        )

    assert calls == 0
    assert audit_logger.load_all() == []


# ---------------------------------------------------------
# 5. Audit logger
# ---------------------------------------------------------


def test_audit_logger_loads_entries(
    audit_logger: JSONLAuditLogger,
) -> None:
    """JSONL records should be persisted and loaded correctly."""

    entry = AuditEntry(
        timestamp=__import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ),
        user_id="test-user",
        tool_name="create_ticket",
        args={"title": "Test ticket"},
        idempotency_key="ticket-456",
        decision="executed",
        result_summary="Ticket created",
    )

    audit_logger.record(entry)

    loaded = audit_logger.load_all()

    assert len(loaded) == 1
    assert loaded[0].tool_name == "create_ticket"
    assert loaded[0].decision == "executed"
    assert loaded[0].idempotency_key == "ticket-456"


def test_audit_logger_returns_empty_list_when_missing(
    audit_logger: JSONLAuditLogger,
) -> None:
    assert audit_logger.load_all() == []


def test_audit_entry_is_frozen(
    audit_logger: JSONLAuditLogger,
) -> None:
    entry = AuditEntry(
        timestamp=__import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ),
        user_id="test-user",
        tool_name="create_ticket",
        args={},
        idempotency_key="ticket-789",
        decision="executed",
        result_summary="Done",
    )

    with pytest.raises(ValidationError):
        entry.decision = "rejected"


# ---------------------------------------------------------
# 6. Async handlers
# ---------------------------------------------------------


def test_async_handler_is_awaited(
    audit_logger: JSONLAuditLogger,
) -> None:
    """The executor should support asynchronous handlers."""

    calls = 0

    async def handler(args: dict) -> str:
        nonlocal calls
        calls += 1
        return "Async ticket created"

    executor = HITLActionExecutor(
        handlers={"create_ticket": handler},
        audit_logger=audit_logger,
    )

    entry = asyncio.run(
        executor.execute(
            action=make_action(),
            approved=True,
            user_id="test-user",
        )
    )

    assert calls == 1
    assert entry.decision == "executed"
    assert entry.result_summary == "Async ticket created"

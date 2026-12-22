import asyncio
import json
from collections.abc import Callable, Mapping
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict


class ProposedAction(Protocol):
    """Interface expected from VeriOps ProposedAction models."""
    tool_name: str
    args: dict[str, Any]
    reason: str
    idempotency_key: str

class AuditEntry(BaseModel):
    """Immutable record of a proposed or executed agent action."""
    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    user_id: str
    tool_name: str
    args: dict[str, Any]
    idempotency_key: str
    decision: Literal[
        "executed",
        "rejected",
        "duplicate_skipped",
    ]
    result_summary: str

class JSONLAuditLogger:
    """Append and load structured action records in JSONL format."""

    def __init__(self, path: Path = Path("audit.jsonl")) -> None:
        self.path = Path(path)

    def record(self, entry: AuditEntry) -> None:
        """Append one audit entry as a JSON object on a new line."""

        self.path.parent.mkdir(parents=True, exist_ok=True)

        with self.path.open("a", encoding="utf-8") as file:
            file.write(entry.model_dump_json() + "\n")

    def load_all(self) -> list[AuditEntry]:
        """Load all audit entries from the JSONL file."""

        if not self.path.exists():
            return []

        entries: list[AuditEntry] = []

        with self.path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    data = json.loads(line)
                    entries.append(AuditEntry.model_validate(data))
                except (json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid audit entry at line {line_number}"
                    ) from exc

        return entries


class HITLActionExecutor:
    """Execute allow-listed actions only after explicit human approval."""

    def __init__(
        self,
        handlers: Mapping[str, Callable[[dict[str, Any]], Any]],
        audit_logger: JSONLAuditLogger,
        executed_keys: set[str] | None = None,
    ) -> None:
        self.handlers = dict(handlers)
        self.audit_logger = audit_logger
        self.executed_keys = (
            executed_keys if executed_keys is not None else set()
        )
        self._lock = asyncio.Lock()

    @staticmethod
    def _summarize_result(result: Any) -> str:
        """Convert a handler result into a bounded audit summary."""

        if result is None:
            summary = "Action completed successfully"
        elif isinstance(result, str):
            summary = result
        else:
            summary = json.dumps(result, default=str)

        return summary[:500]

    def _create_entry(
        self,
        action: ProposedAction,
        approved: bool,
        user_id: str,
        decision: Literal[
            "executed",
            "rejected",
            "duplicate_skipped",
        ],
        result_summary: str,
    ) -> AuditEntry:
        """Build an immutable audit record."""

        return AuditEntry(
            timestamp=datetime.now(UTC),
            user_id=user_id,
            tool_name=action.tool_name,
            args=deepcopy(action.args),
            idempotency_key=action.idempotency_key,
            decision=decision,
            result_summary=result_summary,
        )

    async def execute(
        self,
        action: ProposedAction,
        approved: bool,
        user_id: str,
    ) -> AuditEntry:
        """Execute an approved action with allow-list and deduplication checks."""

        async with self._lock:
            # 1. Human approval check.
            if not approved:
                entry = self._create_entry(
                    action=action,
                    approved=False,
                    user_id=user_id,
                    decision="rejected",
                    result_summary="Human approval rejected the action",
                )
                self.audit_logger.record(entry)
                return entry

            # 2. Allow-list check.
            handler = self.handlers.get(action.tool_name)

            if handler is None:
                raise ValueError(
                    f"Unknown or disallowed tool: {action.tool_name}"
                )

            # 3. Idempotency check.
            if action.idempotency_key in self.executed_keys:
                entry = self._create_entry(
                    action=action,
                    approved=True,
                    user_id=user_id,
                    decision="duplicate_skipped",
                    result_summary=(
                        "Action skipped: idempotency key already executed"
                    ),
                )
                self.audit_logger.record(entry)
                return entry

            # 4. Execute the registered handler.
            try:
                result = handler(deepcopy(action.args))

                if asyncio.iscoroutine(result) or isinstance(
                    result, asyncio.Future
                ):
                    result = await result

            except Exception as exc:
                # The action was authorized and attempted, but failed.
                # Do not mark its key as successfully executed.
                entry = self._create_entry(
                    action=action,
                    approved=True,
                    user_id=user_id,
                    decision="executed",
                    result_summary=(
                        f"Handler execution failed: {type(exc).__name__}: {exc}"
                    ),
                )
                self.audit_logger.record(entry)
                raise

            # Mark the key only after successful handler completion.
            self.executed_keys.add(action.idempotency_key)

            entry = self._create_entry(
                action=action,
                approved=True,
                user_id=user_id,
                decision="executed",
                result_summary=self._summarize_result(result),
            )

            self.audit_logger.record(entry)

            return entry
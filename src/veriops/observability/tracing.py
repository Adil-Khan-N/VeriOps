import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class SpanEvent(BaseModel):
    """Represents one recorded execution span."""

    model_config = ConfigDict(frozen=True)

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    name: str
    prompt_version: str = "v1"
    started_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    duration_ms: float = Field(ge=0.0)
    status: Literal["ok", "error"] = "ok"
    attributes: dict[str, Any] = Field(default_factory=dict)

class JSONLTraceRecorder:
    """Records execution spans in JSON Lines format."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, span: SpanEvent) -> None:
        """Append one span event to the JSONL file."""

        with self.path.open("a", encoding="utf-8") as file:
            file.write(span.model_dump_json() + "\n")

    @contextmanager
    def span(
        self,
        name: str,
        trace_id: str,
        parent_span_id: str | None = None,
        prompt_version: str = "v1",
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Record a span while measuring the execution duration."""
        span_id = str(uuid.uuid4())
        started_at = datetime.now(UTC).isoformat()
        start_time = time.perf_counter()

        attrs: dict[str, Any] = dict(attributes) if attributes else {}
        status: Literal["ok", "error"] = "ok"

        try:
            yield attrs

        except Exception as exc:
            status = "error"
            attrs["error_type"] = type(exc).__name__
            raise

        finally:
            duration_ms = (time.perf_counter() - start_time) * 1_000

            event = SpanEvent(
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                name=name,
                prompt_version=prompt_version,
                started_at=started_at,
                duration_ms=duration_ms,
                status=status,
                attributes=attrs,
            )

            self.record(event)

def load_spans(path: Path | str) -> list[SpanEvent]:
    """Load recorded spans from a JSONL file."""

    path = Path(path)

    if not path.exists():
        return []

    spans: list[SpanEvent] = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            spans.append(SpanEvent.model_validate_json(line))

    return spans
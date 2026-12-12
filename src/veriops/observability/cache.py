
import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from veriops.adapters.base import (
    LLMClient,
    LLMOutputValidationError,
    LLMRequest,
    LLMResponse,
)


def compute_cache_key(
    request: LLMRequest,
    provider: str,
    default_model: str | None = None,
) -> str:
    """
    Generate a deterministic SHA-256 cache key for an LLM request.
    """

    # Resolve the effective model.
    effective_model = request.model or default_model

    # Include response schema if provided.
    response_schema = None

    if request.response_schema is not None:
        response_schema = {
            "name": request.response_schema.__name__,
            "schema": request.response_schema.model_json_schema(),
        }

    # Build canonical payload.
    payload = {
        "provider": provider,
        "model": effective_model,
        "system_instruction": request.system_instruction,
        "messages": [
            {
                "role": message.role,
                "content": message.content,
            }
            for message in request.messages
        ],
        "temperature": request.temperature,
        "max_output_tokens": request.max_output_tokens,
        "response_schema": response_schema,
    }

    # Serialize with sorted dictionary keys.
    serialized = json.dumps(payload, sort_keys=True)

    # Generate SHA-256 hash.
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class SQLiteResponseCache:
    def __init__(
            self,
            db_path: Path | str,
    ):
        self.db_path = str(db_path)

        # Create parent directories if necessary.
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(
                parents=True,
                exist_ok=True
            )

        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row

        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_cache(
                cache_key TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

        self._conn.commit()

    def get(self, cache_key: str)->LLMResponse | None:
        cursor = self._conn.execute(
            """
                SELECT response_json
                FROM llm_cache
                WHERE cache_key = ?   
            """, 
            (cache_key, ),
        )

        row = cursor.fetchone()
        if row is None:
            return None

        return LLMResponse.model_validate_json(
            row["response_json"]
        )

    def set(
            self,
            cache_key: str,
            response: LLMResponse
    )->None:
        """Store or replace a cached LLM response."""
        response_json = response.model_dump_json()
        created_at = datetime.now(UTC).isoformat()

        self._conn.execute(
            """
            INSERT INTO llm_cache (
                cache_key,
                provider,
                model,
                response_json,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                provider = excluded.provider,
                model = excluded.model,
                response_json = excluded.response_json,
                created_at = excluded.created_at
            """,
            (
                cache_key,
                response.provider,
                response.model,
                response_json,
                created_at,
            ),
        )

        self._conn.commit()


    def clear(self) -> int:
        """Delete all cached responses and return deleted count."""

        cursor = self._conn.execute(
            "DELETE FROM llm_cache"
        )

        deleted_count = cursor.rowcount

        self._conn.commit()

        return deleted_count

    def close(self) -> None:
        """Close the SQLite connection."""

        self._conn.close()

class CachedLLMClient:    
    def __init__(
        self,
        client: LLMClient,
        cache: SQLiteResponseCache,
        default_model: str | None = None,
        cache_only_deterministic: bool = True
    ):
        self._client = client
        self._cache = cache
        self._default_model = default_model
        self._cache_only_deterministic = cache_only_deterministic

    @property
    def provider_name(self)->str:
        return self._client.provider_name

    
    async def generate(self, request: LLMRequest)->LLMResponse:
        if(
            self._cache_only_deterministic
            and request.temperature > 0.0
        ):
            return await self._client.generate(request)
        key = compute_cache_key(
            request=request,
            provider=self.provider_name,
            default_model=self._default_model
        )
        cached_response = self._cache.get(key)
        
        if cached_response is not None:
            parsed = None
            if request.response_schema is not None: 
                try:
                    parsed = request.response_schema.model_validate_json(
                        cached_response.text
                    )
                except ValidationError as exc:
                    raise LLMOutputValidationError(
                        message=f"Cached response failed schema validation: {exc}",
                        provider=self.provider_name,
                    ) from exc
            # Return a copy marked as cached.
            return cached_response.model_copy(
                update={
                    "cached": True,
                    "latency_ms": 0.0,
                    "parsed": parsed,
                }
            )
        #cache_miss
        response = await self._client.generate(request)
        cache_response = response.model_copy(
            update={"parsed": None}
        )
        self._cache.set(key, cache_response)
        return response
    
    async def count_tokens(self, request: LLMRequest) -> int:
        return await self._client.count_tokens(request)
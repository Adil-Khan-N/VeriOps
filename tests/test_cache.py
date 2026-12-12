import pytest
from pydantic import BaseModel

from veriops.adapters.base import LLMMessage, LLMRequest, LLMResponse, TokenUsage
from veriops.observability.cache import (
    CachedLLMClient,
    SQLiteResponseCache,
)


# --------------------------------------------------
# 1. Fake LLM Client
# --------------------------------------------------
class FakeLLMClient:
    provider_name = "fake-provider"

    def __init__(self):
        self.calls = 0

    async def generate(self, request: LLMRequest)->LLMResponse:
        self.calls += 1

        # Return valid JSON if structured output is requested.
        if request.response_schema is not None:
            text = '{"name": "Adil", "age": 21}'
        else:
            text = "Hello from Fake LLM"

        return LLMResponse(
            text=text,
            model=request.model or "fake-model",
            provider=self.provider_name,
            usage=TokenUsage(
                input_tokens=10,
                output_tokens=5,
            ),
            latency_ms=100.0,
            cached=False,
        )

    async def count_tokens(self, request: LLMRequest) -> int:
        return 15

# --------------------------------------------------
# 2. Structured Output Schema
# --------------------------------------------------
class MySchema(BaseModel):
    name: str
    age: int


class ModifiedSchema(BaseModel):
    name: str
    age: int
    city: str

# --------------------------------------------------
# 3. Helper function to create requests
# --------------------------------------------------

def make_request(
    system_instruction=None,
    messages=None,
    response_schema=None,
    temperature=0.0,
):

    if messages is None:
        messages = [
            LLMMessage(
                role="user",
                content="Tell me about Python",
            )
        ]

    return LLMRequest(
        messages=messages,
        system_instruction=system_instruction,
        model="fake-model",
        temperature=temperature,
        max_output_tokens=1024,
        response_schema=response_schema,
    )


# --------------------------------------------------
# TEST 1: Cache Miss followed by Cache Hit
# --------------------------------------------------

@pytest.mark.asyncio
async def test_cache_miss_then_hit(tmp_path):
    db_path = tmp_path / "cache.db"
    cache = SQLiteResponseCache(db_path)
    fake_client = FakeLLMClient()

    cached_client = CachedLLMClient(
        client = fake_client,
        cache = cache
    )

    request = make_request()
    response1 = await cached_client.generate(request)
    assert fake_client.calls == 1
    assert response1.cached is False

    # Second identical request: Cache HIT
    response2 = await cached_client.generate(request)

    assert fake_client.calls == 1
    assert response2.cached is True
    assert response2.latency_ms == 0.0

    cache.close()

# --------------------------------------------------
# TEST 2: Cache Key Sensitivity
# --------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "modified_request",
    [
        # Change system instruction.
        make_request(
            system_instruction="You are a Python expert."
        ),
        # Change messages.
        make_request(
            messages=[
                LLMMessage(
                    role="user",
                    content="Explain Java",
                )
            ]
        ),
        # Change response schema.
        make_request(
            response_schema=ModifiedSchema
        ),
    ]
)
async def test_cache_key_sensitivity(tmp_path, modified_request):
    db_path = tmp_path / "cache.db"
    cache = SQLiteResponseCache(db_path)
    fake_client = FakeLLMClient()

    cached_client = CachedLLMClient(
        client=fake_client,
        cache=cache,
    )

    original_request = make_request()
    # First request stores the original response.
    await cached_client.generate(original_request)

    assert fake_client.calls == 1

    # Modified request should produce a different cache key.
    await cached_client.generate(modified_request)

    assert fake_client.calls == 2

    cache.close()

# --------------------------------------------------
# TEST 3: Structured Output Re-hydration
# --------------------------------------------------

@pytest.mark.asyncio
async def test_structured_output_rehydration(tmp_path):

    db_path = tmp_path / "cache.db"

    cache = SQLiteResponseCache(db_path)

    fake_client = FakeLLMClient()

    cached_client = CachedLLMClient(
        client=fake_client,
        cache=cache,
    )

    request = make_request(
        response_schema=MySchema
    )

    # First request: Cache MISS.
    response1 = await cached_client.generate(request)

    assert fake_client.calls == 1

    # The adapter/fake client has not parsed the output.
    # The cache wrapper will re-hydrate it on a cache hit.
    assert response1.parsed is None

    # Second request: Cache HIT.
    response2 = await cached_client.generate(request)

    assert fake_client.calls == 1

    assert response2.cached is True

    # Parsed output must be a Pydantic model.
    assert isinstance(response2.parsed, MySchema)

    assert response2.parsed.name == "Adil"
    assert response2.parsed.age == 21

    cache.close()

# --------------------------------------------------
# TEST 4: Non-deterministic Bypass
# --------------------------------------------------

@pytest.mark.asyncio
async def test_non_deterministic_bypass(tmp_path):

    db_path = tmp_path / "cache.db"

    cache = SQLiteResponseCache(db_path)

    fake_client = FakeLLMClient()

    cached_client = CachedLLMClient(
        client=fake_client,
        cache=cache,
    )

    request = make_request(
        temperature=0.7
    )

    # First request.
    response1 = await cached_client.generate(request)

    # Second identical request.
    response2 = await cached_client.generate(request)

    # Both requests should reach the fake LLM.
    assert fake_client.calls == 2

    assert response1.cached is False
    assert response2.cached is False

    cache.close()


# --------------------------------------------------
# TEST 5: Disk Persistence
# --------------------------------------------------

@pytest.mark.asyncio
async def test_disk_persistence(tmp_path):

    db_path = tmp_path / "cache.db"

    fake_client = FakeLLMClient()

    request = make_request()

    # First SQLite cache instance.
    cache1 = SQLiteResponseCache(db_path)

    cached_client1 = CachedLLMClient(
        client=fake_client,
        cache=cache1,
    )

    # First request: Cache MISS and write to disk.
    response1 = await cached_client1.generate(request)

    assert fake_client.calls == 1
    assert response1.cached is False

    # Close the first database connection.
    cache1.close()

    # Create an entirely NEW SQLite cache instance.
    cache2 = SQLiteResponseCache(db_path)

    cached_client2 = CachedLLMClient(
        client=fake_client,
        cache=cache2,
    )

    # Second request: Should read from the existing database.
    response2 = await cached_client2.generate(request)

    assert fake_client.calls == 1
    assert response2.cached is True
    assert response2.latency_ms == 0.0

    cache2.close()
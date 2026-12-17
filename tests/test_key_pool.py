from types import SimpleNamespace

import pytest
from google.genai.errors import APIError

from veriops.adapters.base import (
    LLMAuthError,
    LLMBadRequestError,
    LLMClient,
    LLMMessage,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    TokenUsage,
)
from veriops.adapters.key_pool import APIKeyPool, RotatingGeminiClient
from veriops.retrieval.embeddings import GeminiEmbedder


class FakePerKeyClient:
    def __init__(self, name: str, fail_with: Exception | None = None):
        self.provider_name = "gemini"
        self.name = name
        self.fail_with = fail_with
        self.calls = 0

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        return LLMResponse(
            text=f"ok from {self.name}",
            model="gemini-3.5-flash",
            provider="gemini",
            usage=TokenUsage(input_tokens=5, output_tokens=5),
        )

    async def count_tokens(self, request: LLMRequest) -> int:
        return 5


def make_request() -> LLMRequest:
    return LLMRequest(messages=[LLMMessage(role="user", content="hello")])


def test_api_key_pool_round_robin():
    now = 100.0
    pool = APIKeyPool(["k1", "k2", "k3"], cooldown_s=60.0, clock=lambda: now)

    assert pool.acquire_now() == (0, "k1", 0.0)
    assert pool.acquire_now() == (1, "k2", 0.0)
    assert pool.acquire_now() == (2, "k3", 0.0)
    assert pool.acquire_now() == (0, "k1", 0.0)


@pytest.mark.asyncio
async def test_rotating_client_skips_rate_limited_key_without_sleeping():
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    c1 = FakePerKeyClient("k1", fail_with=LLMRateLimitError("429", "gemini", 429))
    c2 = FakePerKeyClient("k2")
    client = RotatingGeminiClient(
        clients=[c1, c2],
        cooldown_s=60.0,
        sleep=fake_sleep,
    )

    assert isinstance(client, LLMClient)

    resp = await client.generate(make_request())
    assert resp.text == "ok from k2"
    assert c1.calls == 1
    assert c2.calls == 1
    assert sleeps == []


@pytest.mark.asyncio
async def test_rotating_client_waits_for_cooldown_when_all_keys_limited():
    current_time = 10.0
    sleeps: list[float] = []

    def fake_clock() -> float:
        return current_time

    async def fake_sleep(seconds: float) -> None:
        nonlocal current_time
        sleeps.append(seconds)
        current_time += seconds

    c1 = FakePerKeyClient("k1", fail_with=LLMRateLimitError("429", "gemini", 429))
    c2 = FakePerKeyClient("k2", fail_with=LLMRateLimitError("429", "gemini", 429))
    pool = APIKeyPool(["k1", "k2"], cooldown_s=60.0, clock=fake_clock)

    async def recovering_generate(req: LLMRequest) -> LLMResponse:
        c1.calls += 1
        if c1.calls == 1:
            raise LLMRateLimitError("429", "gemini", 429)
        return LLMResponse(
            text="recovered after cooldown",
            model="gemini-3.5-flash",
            provider="gemini",
        )

    c1.generate = recovering_generate  # type: ignore[method-assign]

    client = RotatingGeminiClient(
        clients=[c1, c2],
        pool=pool,
        max_cooldown_cycles=1,
        sleep=fake_sleep,
    )

    resp = await client.generate(make_request())
    assert resp.text == "recovered after cooldown"
    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(60.0)


@pytest.mark.asyncio
async def test_rotating_client_skips_denied_key_permanently():
    c1 = FakePerKeyClient("k1", fail_with=LLMAuthError("403 denied", "gemini", 403))
    c2 = FakePerKeyClient("k2")
    client = RotatingGeminiClient(clients=[c1, c2])

    resp1 = await client.generate(make_request())
    resp2 = await client.generate(make_request())

    assert resp1.text == "ok from k2"
    assert resp2.text == "ok from k2"
    assert c1.calls == 1
    assert c2.calls == 2


@pytest.mark.asyncio
async def test_rotating_client_raises_when_all_keys_denied():
    c1 = FakePerKeyClient("k1", fail_with=LLMAuthError("403 denied", "gemini", 403))
    c2 = FakePerKeyClient("k2", fail_with=LLMAuthError("401 invalid", "gemini", 401))
    client = RotatingGeminiClient(clients=[c1, c2])

    with pytest.raises(LLMAuthError):
        await client.generate(make_request())


@pytest.mark.asyncio
async def test_rotating_client_propagates_bad_request_immediately():
    c1 = FakePerKeyClient("k1", fail_with=LLMBadRequestError("bad request", "gemini", 400))
    c2 = FakePerKeyClient("k2")
    client = RotatingGeminiClient(clients=[c1, c2])

    with pytest.raises(LLMBadRequestError):
        await client.generate(make_request())

    assert c1.calls == 1
    assert c2.calls == 0


def test_gemini_embedder_skips_403_and_rotates_on_429(monkeypatch):
    created_keys: list[str] = []

    class FakeModels:
        def __init__(self, api_key: str):
            self.api_key = api_key

        def embed_content(self, **kwargs):
            if self.api_key == "k1":
                raise APIError(code=403, response_json={"error": {"message": "403"}})
            if self.api_key == "k2":
                raise APIError(code=429, response_json={"error": {"message": "429"}})
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0])])

    class FakeGenAIClient:
        def __init__(self, api_key: str):
            created_keys.append(api_key)
            self.models = FakeModels(api_key)

    monkeypatch.setattr("google.genai.Client", FakeGenAIClient)

    embedder = GeminiEmbedder(dimension=2, api_keys=["k1", "k2", "k3"])
    vec = embedder.embed_query("test query")

    assert created_keys == ["k1", "k2", "k3"]
    assert vec.tolist() == pytest.approx([0.6, 0.8])

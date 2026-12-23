"""Offline tests for the VeriOps Studio Starlette API."""

from pathlib import Path

from starlette.testclient import TestClient

from veriops.api.app import create_app
from veriops.api.service import VeriOpsStudioService
from veriops.config import Settings
from veriops.observability.tracing import JSONLTraceRecorder


def _make_client(tmp_path: Path) -> TestClient:
    kb = tmp_path / "sample_kb"
    kb.mkdir()
    (kb / "runbook.md").write_text(
        "# Redis\nERR_REDIS_POOL_EXHAUSTED recovery: raise max connections.\n",
        encoding="utf-8",
    )
    (kb / ".env").write_text("SECRET=do-not-expose\n", encoding="utf-8")

    traces_path = tmp_path / "traces.jsonl"
    recorder = JSONLTraceRecorder(traces_path)
    with recorder.span(
        "studio_request",
        trace_id="trace-1",
        prompt_version="v3",
        attributes={"abstained": False},
    ):
        pass

    settings = Settings(gemini_api_key=None)
    service = VeriOpsStudioService(
        repo_root=tmp_path,
        settings=settings,
        traces_path=traces_path,
        index_root=tmp_path / "indexes",
    )
    return TestClient(create_app(service=service))


def test_health_and_workspaces(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["api_keys_configured"] == 0
        assert "ollama" in body

        ws = client.get("/api/workspaces")
        assert ws.status_code == 200
        assert len(ws.json()["presets"]) >= 1


def test_repo_search_and_security_boundaries(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        search = client.get("/api/repo/search", params={"q": "ERR_REDIS_POOL_EXHAUSTED"})
        assert search.status_code == 200
        hits = search.json()["hits"]
        assert len(hits) == 1
        assert hits[0]["path"] == "runbook.md"

        env_resp = client.get("/api/repo/file", params={"path": ".env"})
        assert env_resp.status_code == 403

        traversal = client.get("/api/repo/file", params={"path": "../secret.txt"})
        assert traversal.status_code == 403


def test_sandbox_requires_hitl_approval(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        blocked = client.post(
            "/api/sandbox/run",
            json={"code": "print('hi')", "approved": False},
        )
        assert blocked.status_code == 403
        assert "approval" in blocked.json()["error"].lower()


def test_traces_and_ask_validation(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        traces = client.get("/api/traces")
        assert traces.status_code == 200
        assert traces.json()["summary"]["total_traces"] == 1

        invalid_ask = client.post("/api/ask", json={"query": ""})
        assert invalid_ask.status_code == 400


def test_evals_endpoint_reads_real_results() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    service = VeriOpsStudioService(repo_root=repo_root)
    with TestClient(create_app(service=service)) as client:
        resp = client.get("/api/evals")
        assert resp.status_code == 200
        versions = {item["version"]: item for item in resp.json()["versions"]}
        if "v3" in versions:
            assert versions["v3"]["gate_passed"] is True
        if "v4" in versions:
            assert versions["v4"]["gate_passed"] is False
            assert versions["v4"]["gate_status"]["keyword_hit_rate"] is False

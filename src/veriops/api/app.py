"""Starlette ASGI app serving VeriOps Studio REST endpoints and static UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from veriops.api.service import (
    AskRequest,
    SandboxRunRequest,
    VeriOpsStudioService,
    WorkspaceSyncRequest,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _error(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status_code)


async def _parse_json(request: Request) -> dict[str, Any]:
    data = await request.json()
    if not isinstance(data, dict):
        raise TypeError("JSON body must be an object.")
    return data


def create_app(service: VeriOpsStudioService | None = None) -> Starlette:
    svc = service or VeriOpsStudioService()

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        yield
        await svc.close()

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(await svc.get_health())

    async def list_workspaces(_request: Request) -> JSONResponse:
        return JSONResponse(svc.list_workspaces())

    async def sync_workspace(request: Request) -> JSONResponse:
        try:
            body = WorkspaceSyncRequest.model_validate(await _parse_json(request))
            result = await svc.sync_workspace(body.path)
            return JSONResponse(result)
        except (ValidationError, ValueError, TypeError) as exc:
            return _error(str(exc), 400)
        except RuntimeError as exc:
            return _error(str(exc), 500)

    async def ask(request: Request) -> JSONResponse:
        try:
            body = AskRequest.model_validate(await _parse_json(request))
            return JSONResponse(await svc.ask(body))
        except (ValidationError, ValueError, TypeError) as exc:
            return _error(str(exc), 400)
        except PermissionError as exc:
            return _error(str(exc), 429)
        except RuntimeError as exc:
            return _error(str(exc), 500)

    async def repo_search(request: Request) -> JSONResponse:
        query = request.query_params.get("q", "").strip()
        if not query:
            return _error("Query parameter 'q' is required.", 400)
        try:
            max_hits = int(request.query_params.get("max_hits", "20"))
            hits = svc.search_repo(query=query, max_hits=min(max(max_hits, 1), 50))
            return JSONResponse({"query": query, "hits": hits})
        except ValueError as exc:
            return _error(str(exc), 400)

    async def repo_file(request: Request) -> JSONResponse:
        rel_path = request.query_params.get("path", "").strip()
        if not rel_path:
            return _error("Query parameter 'path' is required.", 400)
        try:
            start_line = int(request.query_params.get("start_line", "1"))
            end_line = int(request.query_params.get("end_line", "120"))
            content = svc.read_repo_file(rel_path, start_line=start_line, end_line=end_line)
            return JSONResponse(
                {
                    "path": rel_path,
                    "start_line": start_line,
                    "end_line": end_line,
                    "content": content,
                }
            )
        except PermissionError as exc:
            return _error(str(exc), 403)
        except ValueError as exc:
            return _error(str(exc), 400)

    async def repo_commits(request: Request) -> JSONResponse:
        try:
            limit = int(request.query_params.get("limit", "10"))
            commits = svc.get_repo_commits(limit=limit)
            return JSONResponse({"commits": commits})
        except (ValueError, RuntimeError) as exc:
            return _error(str(exc), 400)

    async def sandbox_run(request: Request) -> JSONResponse:
        try:
            body = SandboxRunRequest.model_validate(await _parse_json(request))
            return JSONResponse(await svc.run_sandbox(body))
        except (ValidationError, ValueError, TypeError) as exc:
            return _error(str(exc), 400)
        except PermissionError as exc:
            return _error(str(exc), 403)
        except (OSError, RuntimeError) as exc:
            return _error(f"Sandbox unavailable: {exc}", 503)

    async def traces(_request: Request) -> JSONResponse:
        return JSONResponse(svc.get_traces())

    async def evals(_request: Request) -> JSONResponse:
        return JSONResponse(svc.get_evals())

    async def audit(_request: Request) -> JSONResponse:
        return JSONResponse({"entries": svc.get_audit_log()})

    routes = [
        Route("/api/health", health, methods=["GET"]),
        Route("/api/workspaces", list_workspaces, methods=["GET"]),
        Route("/api/workspaces/sync", sync_workspace, methods=["POST"]),
        Route("/api/ask", ask, methods=["POST"]),
        Route("/api/repo/search", repo_search, methods=["GET"]),
        Route("/api/repo/file", repo_file, methods=["GET"]),
        Route("/api/repo/commits", repo_commits, methods=["GET"]),
        Route("/api/sandbox/run", sandbox_run, methods=["POST"]),
        Route("/api/traces", traces, methods=["GET"]),
        Route("/api/evals", evals, methods=["GET"]),
        Route("/api/audit", audit, methods=["GET"]),
    ]
    if STATIC_DIR.is_dir():
        routes.append(Mount("/", app=StaticFiles(directory=STATIC_DIR, html=True), name="static"))

    return Starlette(routes=routes, lifespan=lifespan)

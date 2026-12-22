import subprocess
from pathlib import Path
from typing import Any

BLOCKED_FILENAMES = {".env", ".env.local", ".env.prod"}
IGNORED_DIRS = {".git", ".venv", "__pycache__", "node_modules", ".pytest_cache", ".ruff_cache"}

def resolve_safe_path(
        repo_root: Path,
        rel_path: str
)->Path:
    #  """Resolve a repository-relative path and reject unsafe targets."""
    root_resolved = repo_root.resolve()
    target = (root_resolved/rel_path).resolve()

    if not target.is_relative_to(root_resolved):
        raise PermissionError(
            f"Access denied: {rel_path!r} escapes the repository"
        )

    filename = target.name.lower()

    if filename in BLOCKED_FILENAMES or filename.startswith(".env."):
        raise PermissionError(
            f"Access denied: {rel_path!r} is a protected file"
        )

    return target

def read_file_lines(
        repo_root: Path,
        rel_path: str,
        start_line: int = 1,
        end_line: int = 80,
        max_lines: int = 200
)->str:
    """Read a bounded, numbered section of a repository file."""
    if start_line < 1:
        raise ValueError("start_line must be >= 1")

    if end_line < start_line:
        raise ValueError("end_line must be >= start_line")

    if max_lines < 1:
        raise ValueError("max_lines must be >= 1")

    effective_max = min(max_lines, 200)
    requested_lines = end_line - start_line + 1

    if requested_lines > effective_max:
        raise ValueError(
            f"Requested window ({requested_lines} lines) exceeds "
            f"max_lines ({effective_max})"
        )
    target = resolve_safe_path(repo_root, rel_path)

    if not target.is_file():
        raise ValueError(f"Not a regular file: {rel_path}")

    lines_to_read = min(
        end_line - start_line + 1,
        effective_max,
    )

    with target.open("r", encoding="utf-8") as file:
        lines = []

        for line_number, line in enumerate(file, start = 1):
            if line_number < start_line:
                continue

            if line_number > end_line:
                break

            lines.append(f"{line_number}: {line.rstrip()}")

            if len(lines) >= lines_to_read:
                break

        return "\n".join(lines)


def search_repo_text(
        repo_root: Path,
        query: str,
        max_hits: int = 20
)->list[dict[str, Any]]:
    """Search repository files for a case-insensitive literal substring."""
    if not query:
        raise ValueError("query must not be empty")

    if max_hits < 1:
        raise ValueError("max_hits must be >= 1")

    root_resolved = repo_root.resolve()

    if not root_resolved.is_dir():
        raise ValueError(f"Repository root is not a directory: {repo_root}")

    query_lower = query.lower()
    results: list[dict[str, Any]] = []

    for current_dir, dirnames, filenames in __import__("os").walk(
        root_resolved
    ):
        # Prune ignored directories before walking into them.
        dirnames[:] = [
            name for name in dirnames
            if name not in IGNORED_DIRS
        ]

        current_path = Path(current_dir)
        for filename in filenames:
            try:
                target = resolve_safe_path(
                    root_resolved,
                    (current_path/filename).relative_to(root_resolved).as_posix(),
                )
            except PermissionError:
                continue

            if not target.is_file():
                continue

            try:
                with target.open(
                    "r",
                    encoding="utf-8",
                    errors="ignore"
                ) as file:
                    for line_number, line in enumerate(file, start = 1):
                        if query_lower in line.lower():
                            results.append({
                                "path": target.relative_to(
                                    root_resolved
                                ).as_posix(),
                                "line": line_number,
                                "text": line.rstrip(),
                            })

                            if len(results) >= max_hits:
                                return results
            except (OSError, UnicodeError):
                continue

    return results

def get_recent_commits(
        repo_root: Path,
        limit: int = 5
)->list[str]:
    """Return recent Git commits in one-line format."""
    limit = max(1, min(limit, 20))

    root_resolved = repo_root.resolve()
    if not root_resolved.is_dir():
        raise ValueError(f"Repository root is not a directory: {repo_root}")

    result = subprocess.run(
        [
            "git",
            "-C",
            str(root_resolved),
            "log",
            f"-n{limit}",
            "--oneline",
        ],
        shell=False,
        capture_output=True,
        text=True,
        timeout=10,
        check=False
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Git log failed: {result.stderr.strip()}"
        )

    return result.stdout.splitlines()


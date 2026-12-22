
"""Offline tests for repository inspection and Docker sandbox tools."""

import subprocess
from pathlib import Path

import pytest

from veriops.tools.repo_tools import (
    read_file_lines,
    resolve_safe_path,
    search_repo_text,
)
from veriops.tools.sandbox import (
    DockerSandbox,
    build_docker_command,
)

# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Create a temporary repository for testing."""

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "example.py").write_text(
        "def hello():\n"
        "    return 'hello'\n"
        "def goodbye():\n"
        "    return 'goodbye'\n",
        encoding="utf-8",
    )

    (tmp_path / "README.md").write_text(
        "# VeriOps\n"
        "BM25 retrieval implementation\n",
        encoding="utf-8",
    )

    return tmp_path


# ---------------------------------------------------------
# 1. Path traversal and secret-file protection
# ---------------------------------------------------------


def test_path_traversal_rejected(repo: Path) -> None:
    """Reject paths attempting to escape the repository."""

    with pytest.raises(PermissionError):
        resolve_safe_path(repo, "../../secret.txt")


def test_absolute_path_outside_repo_rejected(
    repo: Path,
    tmp_path: Path,
) -> None:
    """Reject absolute paths outside the repository."""

    secret = tmp_path.parent / "outside_secret.txt"
    secret.write_text("secret", encoding="utf-8")

    with pytest.raises(PermissionError):
        resolve_safe_path(repo, str(secret))


@pytest.mark.parametrize(
    "filename",
    [
        ".env",
        ".env.local",
        ".env.prod",
        ".env.production",
    ],
)
def test_blocked_env_files_rejected(
    repo: Path,
    filename: str,
) -> None:
    """Reject explicitly blocked environment files and .env variants."""

    (repo / filename).write_text("SECRET=value", encoding="utf-8")

    with pytest.raises(PermissionError):
        resolve_safe_path(repo, filename)


def test_symlink_escape_rejected(
    repo: Path,
    tmp_path: Path,
) -> None:
    """Reject symlinks pointing outside the repository."""

    secret = tmp_path.parent / "external_secret.txt"
    secret.write_text("secret", encoding="utf-8")

    link = repo / "external_link.txt"

    try:
        link.symlink_to(secret)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is unavailable")

    with pytest.raises(PermissionError):
        resolve_safe_path(repo, "external_link.txt")


# ---------------------------------------------------------
# 2. read_file_lines
# ---------------------------------------------------------


def test_read_file_lines_returns_numbered_lines(repo: Path) -> None:
    """Returned lines should contain their original line numbers."""

    result = read_file_lines(
        repo,
        "src/example.py",
        start_line=1,
        end_line=3,
    )

    assert result.splitlines() == [
        "1: def hello():",
        "2:     return 'hello'",
        "3: def goodbye():",
    ]


def test_read_file_lines_respects_start_and_end(
    repo: Path,
) -> None:
    result = read_file_lines(
        repo,
        "src/example.py",
        start_line=2,
        end_line=3,
    )

    assert result.splitlines() == [
        "2:     return 'hello'",
        "3: def goodbye():",
    ]


def test_read_file_lines_rejects_end_before_start(
    repo: Path,
) -> None:
    with pytest.raises(ValueError):
        read_file_lines(
            repo,
            "src/example.py",
            start_line=5,
            end_line=2,
        )


def test_read_file_lines_rejects_window_larger_than_max_lines(
    repo: Path,
) -> None:
    """Reject oversized requested windows instead of silently capping."""

    with pytest.raises(ValueError, match="max_lines|window"):
        read_file_lines(
            repo,
            "src/example.py",
            start_line=1,
            end_line=10,
            max_lines=2,
        )


def test_read_file_lines_rejects_more_than_global_limit(
    repo: Path,
) -> None:
    """The caller cannot raise the hard 200-line ceiling."""

    with pytest.raises(ValueError):
        read_file_lines(
            repo,
            "src/example.py",
            start_line=1,
            end_line=201,
            max_lines=500,
        )


# ---------------------------------------------------------
# 3. search_repo_text
# ---------------------------------------------------------


def test_search_repo_text_finds_matches_across_files(
    repo: Path,
) -> None:
    """Search should find matching text in multiple files."""

    results = search_repo_text(repo, "bm25")

    assert len(results) == 1
    assert results[0]["path"] == "README.md"
    assert results[0]["line"] == 2


def test_search_repo_text_is_case_insensitive(
    repo: Path,
) -> None:
    results = search_repo_text(repo, "HELLO")

    assert len(results) == 2


def test_search_repo_text_ignores_git_and_env(
    repo: Path,
) -> None:
    """Ignored directories and protected environment files are skipped."""

    git_dir = repo / ".git"
    git_dir.mkdir()
    (git_dir / "config.txt").write_text(
        "unique_secret_keyword",
        encoding="utf-8",
    )

    (repo / ".env").write_text(
        "unique_secret_keyword",
        encoding="utf-8",
    )

    (repo / ".env.production").write_text(
        "unique_secret_keyword",
        encoding="utf-8",
    )

    results = search_repo_text(repo, "unique_secret_keyword")

    assert results == []


def test_search_repo_text_respects_max_hits(repo: Path) -> None:
    """Search must stop after reaching max_hits."""

    for index in range(5):
        (repo / f"match_{index}.txt").write_text(
            "target_keyword\n",
            encoding="utf-8",
        )

    results = search_repo_text(
        repo,
        "target_keyword",
        max_hits=2,
    )

    assert len(results) == 2


# ---------------------------------------------------------
# 4. build_docker_command
# ---------------------------------------------------------


def test_build_docker_command_contains_security_flags() -> None:
    command = build_docker_command("print('hello')")

    required_flags = [
        "--rm",
        "--network=none",
        "--read-only",
        "--memory=256m",
        "--cpus=1",
        "--pids-limit=64",
    ]

    for flag in required_flags:
        assert flag in command


def test_build_docker_command_uses_stdin() -> None:
    command = build_docker_command("print('hello')")

    assert "-i" in command
    assert command[-3:] == ["python", "-I", "-"]


def test_build_docker_command_rejects_invalid_limits() -> None:
    with pytest.raises(ValueError):
        build_docker_command("print(1)", memory="invalid")

    with pytest.raises(ValueError):
        build_docker_command("print(1)", cpus="invalid")

    with pytest.raises(ValueError):
        build_docker_command("print(1)", pids_limit=0)


# ---------------------------------------------------------
# 5. DockerSandbox with fake runners
# ---------------------------------------------------------


def test_docker_sandbox_success_with_fake_runner() -> None:
    """Test successful execution without launching Docker."""

    calls = []

    def fake_runner(command, **kwargs):
        calls.append((command, kwargs))

        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="Hello from sandbox!",
            stderr="",
        )

    sandbox = DockerSandbox(runner=fake_runner)

    result = sandbox.run_python("print('Hello from sandbox!')")

    assert result.exit_code == 0
    assert result.stdout == "Hello from sandbox!"
    assert result.stderr == ""
    assert result.timed_out is False

    assert len(calls) == 1

    _command, kwargs = calls[0]

    assert kwargs["input"] == "print('Hello from sandbox!')"
    assert kwargs["shell"] is False
    assert kwargs["timeout"] == 15.0
    assert kwargs["check"] is False


def test_docker_sandbox_handles_timeout() -> None:
    """TimeoutExpired should produce a timed_out result."""

    def fake_runner(command, **kwargs):
        raise subprocess.TimeoutExpired(
            cmd=command,
            timeout=kwargs["timeout"],
            output="Partial stdout",
            stderr="Partial stderr",
        )

    sandbox = DockerSandbox(runner=fake_runner)

    result = sandbox.run_python(
        "while True: pass",
        timeout_s=2.0,
    )

    assert result.timed_out is True
    assert result.exit_code == -1
    assert result.stdout == "Partial stdout"
    assert result.stderr == "Partial stderr"


def test_docker_sandbox_truncates_oversized_stdout() -> None:
    """Large output should be bounded."""

    large_output = "A" * 10000

    def fake_runner(command, **kwargs):
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout=large_output,
            stderr="",
        )

    sandbox = DockerSandbox(
        runner=fake_runner,
        max_output_chars=100,
    )

    result = sandbox.run_python("print('A' * 10000)")

    assert len(result.stdout) == 100
    assert result.stdout.endswith("... [output truncated]")


def test_docker_sandbox_truncates_oversized_stderr() -> None:
    large_error = "E" * 10000

    def fake_runner(command, **kwargs):
        return subprocess.CompletedProcess(
            args=command,
            returncode=1,
            stdout="",
            stderr=large_error,
        )

    sandbox = DockerSandbox(
        runner=fake_runner,
        max_output_chars=100,
    )

    result = sandbox.run_python("raise RuntimeError()")

    assert len(result.stderr) == 100
    assert result.stderr.endswith("... [output truncated]")


def test_docker_sandbox_rejects_invalid_timeout() -> None:
    sandbox = DockerSandbox(runner=lambda *args, **kwargs: None)

    with pytest.raises(ValueError):
        sandbox.run_python("print(1)", timeout_s=0)

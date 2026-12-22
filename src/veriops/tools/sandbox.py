"""Ephemeral Docker sandbox for safely reproducing Python code."""

import re
import subprocess
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict


class SandboxResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    command: list[str]

def build_docker_command(code: str, image: str = "python:3.13-slim", memory: str = "256m", cpus: str = "1", pids_limit: int = 64) -> list[str]:
    """Build an isolated Docker command for Python code execution.

    Code is supplied through stdin, not interpolated into a shell command.
    """

    if not image:
        raise ValueError("image must not be empty")

    if not re.fullmatch(r"\d+[kKmMgG]?", memory):
        raise ValueError("Invalid Docker memory limit")

    if not re.fullmatch(r"\d+(?:\.\d+)?", cpus):
        raise ValueError("Invalid Docker CPU limit")

    if pids_limit < 1:
        raise ValueError("pids_limit must be >= 1")

    if not isinstance(code, str):
        raise TypeError("code must be a string")

    return [
        "docker",
        "run",
        "--rm",
        "--network=none",
        f"--memory={memory}",
        f"--cpus={cpus}",
        f"--pids-limit={pids_limit}",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,size=64m",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "-i",
        image,
        "python",
        "-I",
        "-",
    ]

class DockerSandbox:
    """Execute Python code inside an isolated, ephemeral Docker container."""

    def __init__(
            self,
            runner: Callable[..., Any] = subprocess.run,
            max_output_chars: int = 4000,
    )->None:
        if max_output_chars < 1:
            raise ValueError("max_output_chars must be >= 1")

        self.runner = runner
        self.max_output_chars = max_output_chars

    def _truncate(self,
                 output: str | bytes | None
    )->str:
        """Normalize and truncate subprocess output."""
        if output is None:
            return ""

        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")

        if len(output) <= self.max_output_chars:
            return output

        marker = "\n... [output truncated]"
        if self.max_output_chars <= len(marker):
            return marker[:self.max_output_chars]

        return (
            output[: self.max_output_chars - len(marker)]
            + marker
        )
        

    def run_python(
            self,
            code: str,
            timeout_s: float = 15.0,
    )->SandboxResult:
        """Execute Python code inside Docker with a hard timeout."""

        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")

        command = build_docker_command(code)

        try:
            result = self.runner(
                command,
                input=code,
                shell=False,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )

            return SandboxResult(
                exit_code=result.returncode,
                stdout=self._truncate(result.stdout),
                stderr=self._truncate(result.stderr),
                timed_out=False,
                command=command,
            )

        except subprocess.TimeoutExpired as exc:
            return SandboxResult(
                exit_code=-1,
                stdout=self._truncate(exc.stdout or exc.output),
                stderr=self._truncate(exc.stderr),
                timed_out=True,
                command=command,
            )
        
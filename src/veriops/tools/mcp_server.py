"""FastMCP server exposing read-only repository inspection tools."""

from pathlib import Path

from veriops.tools import repo_tools


def create_mcp_server(repo_root: Path):
    """Create an MCP server bound to a specific repository root.

    The repository root is configured by the backend and is never
    supplied by the LLM through tool arguments.
    """

    try:
        from fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError(
            "FastMCP is required to run the MCP server. "
            "Install it using: uv add fastmcp"
        ) from exc

    resolved_root = repo_root.resolve()

    if not resolved_root.is_dir():
        raise ValueError(
            f"Repository root is not a directory: {resolved_root}"
        )

    mcp = FastMCP("VeriOps Repository Inspector")

    @mcp.tool()
    def read_file_lines(
        rel_path: str,
        start_line: int = 1,
        end_line: int = 80,
    ) -> str:
        """Read numbered lines from a file inside the configured repository.

        Args:
            rel_path: Repository-relative file path.
            start_line: First line to read (1-indexed).
            end_line: Last line to read (inclusive).

        Returns:
            Numbered source-code lines.
        """
        return repo_tools.read_file_lines(
            repo_root=resolved_root,
            rel_path=rel_path,
            start_line=start_line,
            end_line=end_line,
        )

    @mcp.tool()
    def search_repo_text(
        query: str,
        max_hits: int = 20,
    ) -> list[dict[str, object]]:
        """Search repository files for a case-insensitive literal substring.

        Args:
            query: Text to search for.
            max_hits: Maximum number of matching lines to return.

        Returns:
            Matching file paths, line numbers, and line contents.
        """
        return repo_tools.search_repo_text(
            repo_root=resolved_root,
            query=query,
            max_hits=max_hits,
        )

    @mcp.tool()
    def git_recent_commits(
        limit: int = 5,
    ) -> list[str]:
        """Retrieve recent Git commits in one-line format.

        Args:
            limit: Number of commits to retrieve (clamped between 1 and 20).

        Returns:
            Recent Git commit summaries.
        """
        return repo_tools.get_recent_commits(
            repo_root=resolved_root,
            limit=limit,
        )

    return mcp

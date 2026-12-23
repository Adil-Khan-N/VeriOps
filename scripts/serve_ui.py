"""Launch the VeriOps Studio local web UI on http://127.0.0.1:8000.

Run from inside `veriops/`:
    uv run python scripts/serve_ui.py
    uv run python scripts/serve_ui.py --port 8080
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import uvicorn

from veriops.api.app import create_app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve VeriOps Studio web UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app()
    print(f"\nVeriOps Studio running at http://{args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

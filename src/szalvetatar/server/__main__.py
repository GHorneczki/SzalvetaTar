from __future__ import annotations

import argparse
import sys

import uvicorn

from szalvetatar.config import (
    CAMERA_AGENT_URL,
    DATA_DIR,
    FRONTEND_DIST_DIR,
    SERVER_HOST,
    SERVER_PORT,
)
from szalvetatar.server.app import create_server_app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the SzalvétaTár NAS Core Server.")
    parser.add_argument("--host", default=SERVER_HOST, help=f"Bind host (default: {SERVER_HOST})")
    parser.add_argument(
        "--port", type=int, default=SERVER_PORT, help=f"Bind port (default: {SERVER_PORT})"
    )
    parser.add_argument("--data-dir", default=str(DATA_DIR), help="Persistent data directory.")
    parser.add_argument(
        "--agent-url",
        default=CAMERA_AGENT_URL,
        help=f"Camera Agent base URL (default: {CAMERA_AGENT_URL})",
    )
    parser.add_argument(
        "--static-dir",
        default=str(FRONTEND_DIST_DIR),
        help="Built frontend static directory.",
    )
    args = parser.parse_args(argv)

    app = create_server_app(
        data_dir=args.data_dir,
        camera_agent_url=args.agent_url,
        static_dir=args.static_dir,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())

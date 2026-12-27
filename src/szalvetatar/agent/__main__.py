from __future__ import annotations

import argparse
import sys

import uvicorn

from szalvetatar.agent.app import create_app
from szalvetatar.agent.manager import AgentManager
from szalvetatar.camera.service import CameraError
from szalvetatar.config import (
    AGENT_HOST,
    AGENT_PORT,
    DEFAULT_CAMERA_INDEX,
    PREVIEW_HEIGHT,
    PREVIEW_WIDTH,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the SzalvétaTár Camera Agent HTTP service.")
    parser.add_argument("--host", default=AGENT_HOST, help=f"Bind host (default: {AGENT_HOST})")
    parser.add_argument(
        "--port", type=int, default=AGENT_PORT, help=f"Bind port (default: {AGENT_PORT})"
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=DEFAULT_CAMERA_INDEX,
        help=f"Camera index to open if --auto-open is set (default: {DEFAULT_CAMERA_INDEX})",
    )
    parser.add_argument(
        "--preview-width",
        type=int,
        default=PREVIEW_WIDTH,
        help=f"Preview capture width (default: {PREVIEW_WIDTH})",
    )
    parser.add_argument(
        "--preview-height",
        type=int,
        default=PREVIEW_HEIGHT,
        help=f"Preview capture height (default: {PREVIEW_HEIGHT})",
    )
    parser.add_argument(
        "--auto-open",
        action="store_true",
        help="Automatically open the USB camera on startup.",
    )
    args = parser.parse_args(argv)

    manager = AgentManager()
    if args.auto_open:
        try:
            manager.open_camera(
                camera_index=args.camera_index,
                width=args.preview_width,
                height=args.preview_height,
            )
        except CameraError as exc:
            print(f"FIGYELEM: {exc}", file=sys.stderr)

    app = create_app(manager=manager)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())

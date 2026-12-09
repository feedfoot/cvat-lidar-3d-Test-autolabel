"""CLI entry point for Super Ultra Auto Labeling Tool."""

from __future__ import annotations

import argparse
import logging
import os
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="super-ultra-autolabel",
        description="Unified CVAT Auto-Labeling Platform (Local Models Backend).",
    )
    sub = parser.add_subparsers(dest="command")

    serve_p = sub.add_parser("serve", help="Start the unified FastAPI dashboard server.")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    serve_p.add_argument("--port", type=int, default=8766, help="Bind port (default: 8766).")
    serve_p.add_argument("--log-level", default="info", help="Uvicorn log level.")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command or "serve"

    if cmd == "serve":
        import uvicorn

        from app.config.settings import load_settings
        from app.server import create_app

        settings = load_settings()
        host = getattr(args, "host", None) or settings.autolabel_host
        port = getattr(args, "port", None) or settings.autolabel_port
        log_level = getattr(args, "log_level", "info")
        app = create_app()
        uvicorn.run(app, host=host, port=port, log_level=log_level)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())

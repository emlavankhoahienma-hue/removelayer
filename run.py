"""Entrypoint for Image Prep desktop application, localhost web UI, and CLI."""

from __future__ import annotations

import sys


def main() -> int:
    if "--cli" in sys.argv:
        args = [a for a in sys.argv[1:] if a != "--cli"]
        from image_prep.cli import run_cli

        return run_cli(args)

    force_core = True if "--core-only" in sys.argv else None

    if "--web" in sys.argv:
        port = 8765
        for idx, arg in enumerate(sys.argv):
            if arg in ("--port", "-p") and idx + 1 < len(sys.argv):
                port = int(sys.argv[idx + 1])
        from image_prep.ui.web_server import serve_localhost

        return serve_localhost(host="127.0.0.1", port=port, force_core=force_core)

    from image_prep.ui.desktop_app import launch_desktop_app

    return launch_desktop_app(force_core=force_core)


if __name__ == "__main__":
    sys.exit(main())

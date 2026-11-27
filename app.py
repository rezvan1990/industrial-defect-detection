"""Hugging Face Spaces entry point.

The Space UI sets the SDK to Gradio and the app file to ``app.py``.
Deployment steps are in ``demo/README.md``. This process does not create
a Space by itself.
"""

from __future__ import annotations

import os

from iad.qc.demo_app import build_demo


def main() -> None:
    demo = build_demo()
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", os.environ.get("PORT", "7860"))),
    )


if __name__ == "__main__":
    main()

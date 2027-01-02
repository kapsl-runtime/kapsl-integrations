"""The process the pack's launcher starts."""

from __future__ import annotations

import json
import os
from pathlib import Path

# Before anything imports the Hugging Face libraries: a pack never downloads.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from kapsl_managed_adapter import pack_profile, run  # noqa: E402

from .backend import TransformersBackend  # noqa: E402


def installed_profile() -> str:
    """The profile of the pack these files were installed from."""
    root = Path(__file__).resolve().parents[2]
    return json.loads((root / "backend-pack.json").read_text(encoding="utf-8"))["profile"]


if __name__ == "__main__":
    installed = installed_profile()
    run(TransformersBackend(installed, started_by=pack_profile(installed)))

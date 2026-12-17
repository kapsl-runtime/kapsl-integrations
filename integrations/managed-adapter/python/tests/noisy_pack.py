"""The fake pack with a backend that writes to stdout, as libraries do."""

import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "examples" / "fake_pack"))

from kapsl_fake_python_pack import FakeBackend  # noqa: E402

from kapsl_managed_adapter import run  # noqa: E402


class Noisy(FakeBackend):
    async def initialize(self, owner, config):
        print("printed to stdout")
        os.write(1, b"written to descriptor 1\n")
        await super().initialize(owner, config)


if __name__ == "__main__":
    run(Noisy())

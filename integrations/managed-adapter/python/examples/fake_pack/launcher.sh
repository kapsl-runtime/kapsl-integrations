#!/bin/sh
# The pack's entrypoint. The engine starts it with --kapsl-managed-protocol=1;
# it starts the pack's backend on a Python 3.10 or later.
#
# A released pack ships its own Python environment and names it here. This
# fake uses KAPSL_FAKE_PYTHON, or the python3 on PATH.
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd) || exit 1
# The pack directory may be read-only: no bytecode files.
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$root/lib" exec "${KAPSL_FAKE_PYTHON:-python3}" "$root/lib/kapsl_fake_python_pack.py" "$@"

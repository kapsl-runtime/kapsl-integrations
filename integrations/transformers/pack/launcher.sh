#!/bin/sh
# The pack's entrypoint. The engine starts it with --kapsl-managed-protocol=1;
# it starts the adapter on the Python environment the pack carries.
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd) || exit 1
# Nothing from the user's own Python setup, and no bytecode files: the pack
# directory may be read-only.
unset PYTHONHOME PYTHONSTARTUP
export PYTHONPATH="$root/lib" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
# KAPSL_TRANSFORMERS_PYTHON is for tests.
exec "${KAPSL_TRANSFORMERS_PYTHON:-$root/bin/python}" -m kapsl_transformers_adapter "$@"

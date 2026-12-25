#!/usr/bin/env python3
"""Lay out the fake Python pack and write its manifest (backend contract v1).

  package.py --out DIR [--kapsl-version 0.3.3]

  <out>/root/bin/kapsl-fake-python-pack    the entrypoint (launcher.sh)
  <out>/root/lib/kapsl_fake_python_pack.py the backend
  <out>/root/lib/kapsl_managed_adapter/    the base package, copied in: a
                                           pack carries what it imports
  <out>/root/LICENSE, backend-pack.json
  <out>/manifest.json                      the pack manifest, with the
                                           SHA-256 of every file

The entrypoint is a shell script, so the pack runs on Linux and macOS. The
engine starts a pack's entrypoint directly; on Windows that needs an
executable.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = HERE.parents[1]
REPOSITORY = HERE.parents[4]
sys.path.insert(0, str(PYTHON.parent / "packaging"))
sys.path.insert(0, str(PYTHON / "src"))
sys.path.insert(0, str(HERE))

import kapsl_fake_python_pack as fake  # noqa: E402
import managed_pack  # noqa: E402

ENTRYPOINT = "bin/kapsl-fake-python-pack"
# Identity, formats, tasks and capabilities come from the backend, so the
# manifest and its descriptor cannot drift apart.
FIELDS = {
    "schema_version": 1,
    "backend": fake.BACKEND,
    "profile": fake.PROFILE,
    "pack_version": fake.PACK_VERSION,
    "runtime_abi": 1,
    "adapter_abi": "kapsl-managed-v1",
    "accelerator_profile": "cpu",
    "accelerator_requirements": {"kind": "cpu"},
    "execution_mode": "managed",
    "formats": list(fake.FORMATS),
    "model_types": list(fake.MODEL_TYPES),
    "tasks": list(fake.TASKS),
    "capabilities": {
        "batching": fake.CAPABILITIES.batching,
        "streaming": fake.CAPABILITIES.streaming,
        "cancellation": fake.CAPABILITIES.cancellation,
        "memory_reporting": fake.CAPABILITIES.memory_reporting,
        "governed_device_allocator": False,
        "scoped_device_allocator": False,
        "kv_participation": fake.CAPABILITIES.kv_participation,
        "concurrent_inference": fake.CAPABILITIES.concurrent_inference,
        "openai_wire": fake.CAPABILITIES.openai_wire,
        "elastic_memory": fake.CAPABILITIES.elastic_memory,
    },
    "memory_behavior": {
        "planned_reporting": True,
        "live_reporting": True,
        "request_reporting": True,
        "synchronize_before_free": False,
    },
    "memory": {"host_bytes": 1_048_576},
    "settings_schema": {
        "type": "object",
        "properties": {name: {"type": "integer", "minimum": 0} for name in fake.DEFAULT_SETTINGS},
        "additionalProperties": False,
    },
    "priority": 0,
    "entrypoint": ENTRYPOINT,
    "installer": {"kind": "extract"},
    "licenses": [{"name": "Apache-2.0", "path": "LICENSE"}],
}


def pack_files() -> dict[str, tuple[bytes, int]]:
    """The pack's files: bytes and Unix mode."""
    files = {
        # A shell script with CRLF line endings does not start.
        ENTRYPOINT: ((HERE / "launcher.sh").read_bytes().replace(b"\r\n", b"\n"), 0o755),
        "lib/kapsl_fake_python_pack.py": ((HERE / "kapsl_fake_python_pack.py").read_bytes(), 0o644),
        "LICENSE": ((REPOSITORY / "LICENSE").read_bytes(), 0o644),
    }
    package = PYTHON / "src" / "kapsl_managed_adapter"
    for source in sorted(package.glob("*.py")) + [package / "py.typed"]:
        files[f"lib/kapsl_managed_adapter/{source.name}"] = (source.read_bytes(), 0o644)
    return files


def package(out: Path, kapsl_version: str) -> Path:
    platform_name, architecture = managed_pack.host_platform()
    fields = {
        **FIELDS,
        "compatible_kapsl": f"={kapsl_version}",
        "platform": platform_name,
        "architecture": architecture,
    }
    files = pack_files()
    payload = {key: fields[key] for key in managed_pack.PAYLOAD_FIELDS}
    files["backend-pack.json"] = (managed_pack.json_bytes(payload), 0o644)
    root = out / "root"
    if root.exists():
        shutil.rmtree(root)
    for name, (data, mode) in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if os.name != "nt":
            path.chmod(mode)
    manifest = {
        **fields,
        "installed_bytes": sum(len(data) for data, _ in files.values()),
        "files": {name: hashlib.sha256(data).hexdigest() for name, (data, _) in sorted(files.items())},
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_bytes(managed_pack.json_bytes(manifest))
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kapsl-version", default="0.3.3")
    args = parser.parse_args()
    try:
        print(package(args.out, args.kapsl_version))
    except (managed_pack.PackageError, OSError) as error:
        print(f"package: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

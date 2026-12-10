#!/usr/bin/env python3
"""Lay out the vLLM pack and write its manifest (backend contract v1).

  <out>/root/            bin/kapsl-vllm-adapter, bin/python (with --python),
                         LICENSE, NOTICE, backend-pack.json
  <out>/manifest.json    the pack manifest: the fields below, the settings
                         schema, and the SHA-256 of every file

The real pack also carries the certified Python environment; a release
lays it out next to the adapter (bin/python) before packaging. The
conformance run passes a stub instead.

Usage:
  package.py --adapter target/release/kapsl-vllm-adapter --out DIR
             [--python FILE] [--kapsl-version 0.3.3]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import sys
from pathlib import Path

ADAPTER = Path(__file__).resolve().parents[1]
VLLM = ADAPTER.parent
ENTRYPOINT = "bin/kapsl-vllm-adapter"

# The fields every vLLM pack has. Identity, formats, tasks and capabilities
# must agree with the adapter's descriptor (src/backend.rs).
FIELDS = {
    "schema_version": 1,
    "backend": "vllm",
    "profile": "cuda",
    "runtime_abi": 1,
    "adapter_abi": "kapsl-managed-v1",
    "accelerator_profile": "cuda",
    "accelerator_requirements": {"kind": "cuda"},
    "minimum_cuda": "13.0",
    "execution_mode": "managed",
    "kv_mode": "shared_pool",
    "formats": ["safetensors"],
    "tasks": ["generate"],
    "capabilities": {
        "batching": False,
        "streaming": True,
        "cancellation": True,
        "memory_reporting": True,
        "governed_device_allocator": False,
        "scoped_device_allocator": False,
        "kv_participation": False,
        "concurrent_inference": True,
        "openai_wire": True,
    },
    "memory_behavior": {
        "planned_reporting": True,
        "live_reporting": True,
        "request_reporting": True,
        "synchronize_before_free": False,
    },
    "priority": 0,
    "entrypoint": ENTRYPOINT,
    "installer": {"kind": "extract"},
    "licenses": [
        {"name": "Apache-2.0", "path": "LICENSE", "url": "https://www.apache.org/licenses/LICENSE-2.0"}
    ],
}

# The manifest fields copied into the pack's own backend-pack.json.
PAYLOAD_FIELDS = (
    "schema_version", "backend", "profile", "pack_version", "runtime_abi", "adapter_abi", "platform",
    "execution_mode", "entrypoint", "formats", "tasks", "capabilities", "accelerator_requirements",
    "memory_behavior",
)


class PackageError(Exception):
    pass


def host_platform() -> tuple[str, str]:
    machine = platform.machine().lower()
    architecture = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "aarch64", "aarch64": "aarch64"}.get(machine)
    system = {"linux": "linux", "darwin": "macos", "win32": "windows"}.get(sys.platform)
    if architecture is None or system is None:
        raise PackageError(f"unsupported host {sys.platform}/{machine}")
    return f"{system}-{architecture}", architecture


def adapter_version() -> str:
    """The adapter's crate version, which its descriptor reports."""
    text = (ADAPTER / "Cargo.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"$', text, re.MULTILINE)
    if match is None:
        raise PackageError("kapsl-vllm-adapter has no version")
    return match.group(1)


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def manifest_fields(kapsl_version: str) -> dict:
    platform_name, architecture = host_platform()
    settings_schema = json.loads((ADAPTER / "settings-schema.json").read_text(encoding="utf-8"))
    return {
        **FIELDS,
        "pack_version": adapter_version(),
        "compatible_kapsl": f"={kapsl_version}",
        "platform": platform_name,
        "architecture": architecture,
        "settings_schema": settings_schema,
    }


def package(adapter: Path, out: Path, python: Path | None, kapsl_version: str) -> Path:
    if not adapter.is_file():
        raise PackageError(f"{adapter} is not built (cargo build -p kapsl-vllm-adapter)")
    fields = manifest_fields(kapsl_version)
    payload = {key: fields[key] for key in PAYLOAD_FIELDS}
    files: dict[str, tuple[bytes, int]] = {
        ENTRYPOINT: (adapter.read_bytes(), 0o755),
        "LICENSE": ((VLLM / "LICENSE").read_bytes(), 0o644),
        "NOTICE": ((VLLM / "NOTICE").read_bytes(), 0o644),
        "backend-pack.json": (json_bytes(payload), 0o644),
    }
    if python is not None:
        files["bin/python"] = (python.read_bytes(), 0o755)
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
    manifest_path.write_bytes(json_bytes(manifest))
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", type=Path, required=True, help="the built kapsl-vllm-adapter")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--python", type=Path, help="installed as bin/python")
    parser.add_argument("--kapsl-version", default="0.3.3")
    args = parser.parse_args()
    try:
        print(package(args.adapter, args.out, args.python, args.kapsl_version))
    except (PackageError, OSError) as error:
        print(f"package: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

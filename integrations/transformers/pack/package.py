#!/usr/bin/env python3
"""Lay out the Transformers pack and write its manifest (backend contract v1).

  package.py --profile cpu --adapter launcher.sh --out DIR [--kapsl-version 0.3.3]

  <out>/root/bin/kapsl-transformers          the entrypoint (launcher.sh)
  <out>/root/lib/kapsl_transformers_adapter/ the adapter
  <out>/root/lib/kapsl_managed_adapter/      the base package it runs on
  <out>/root/LICENSE, NOTICE, backend-pack.json
  <out>/manifest.json                        the pack manifest, with the
                                             SHA-256 of every file

A release adds the Python environment (bin/python, from requirements.txt)
when it installs the pack.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
INTEGRATION = HERE.parent
MANAGED = INTEGRATION.parent / "managed-adapter"
for folder in (MANAGED / "packaging", MANAGED / "python" / "src", INTEGRATION / "src"):
    sys.path.insert(0, str(folder))

import managed_pack  # noqa: E402
from kapsl_transformers_adapter import identity, memory  # noqa: E402

ENTRYPOINT = "bin/kapsl-transformers"
PACKAGES = (INTEGRATION / "src" / "kapsl_transformers_adapter", MANAGED / "python" / "src" / "kapsl_managed_adapter")


def fields(profile: str) -> dict:
    device = identity.PROFILES[profile]
    capabilities = {
        **identity.CAPABILITIES.to_json(),
        "governed_device_allocator": False,
        "scoped_device_allocator": False,
    }
    value = {
        "schema_version": 1,
        "backend": identity.BACKEND,
        "aliases": list(identity.ALIASES),
        "profile": profile,
        "pack_version": identity.PACK_VERSION,
        "runtime_abi": 1,
        "adapter_abi": "kapsl-managed-v1",
        "accelerator_profile": device,
        "accelerator_requirements": {"kind": device},
        "execution_mode": "managed",
        "formats": list(identity.FORMATS),
        "model_types": list(identity.MODEL_TYPES),
        "tasks": list(identity.TASKS),
        "capabilities": capabilities,
        "memory_behavior": {
            "planned_reporting": True,
            "live_reporting": True,
            "request_reporting": True,
            "synchronize_before_free": False,
        },
        # An estimate until the adapter plans with the model's own files.
        "memory": {
            "host_bytes": memory.HOST_PROCESS_BYTES[device],
            "workspace_weight_ppm": 250_000,
            "minimum_workspace_bytes": memory.WORKSPACE_MIN_BYTES
            + (memory.CUDA_CONTEXT_BYTES if device == "cuda" else 0),
        },
        # One model runs on one device.
        "limits": {"tensor_parallel": 1},
        "priority": 50,
        "entrypoint": ENTRYPOINT,
        "installer": {"kind": "extract"},
        "licenses": [{"name": "Apache-2.0", "path": "LICENSE", "url": "https://www.apache.org/licenses/LICENSE-2.0"}],
    }
    if device == "cuda":
        # CUDA 13.0 and its first driver branch.
        value.update(minimum_cuda="13.0", minimum_driver="580.65.06")
    return value


def pack_files(launcher: Path) -> dict[str, tuple[bytes, int]]:
    """The pack's files: bytes and Unix mode."""
    files = {
        # A shell script with CRLF line endings does not start.
        ENTRYPOINT: (launcher.read_bytes().replace(b"\r\n", b"\n"), 0o755),
        "LICENSE": ((INTEGRATION / "LICENSE").read_bytes(), 0o644),
        "NOTICE": ((INTEGRATION / "NOTICE").read_bytes(), 0o644),
    }
    for package in PACKAGES:
        for source in sorted(package.glob("*.py")):
            files[f"lib/{package.name}/{source.name}"] = (source.read_bytes(), 0o644)
    return files


def package(profile: str, launcher: Path, out: Path, kapsl_version: str) -> Path:
    platform_name, architecture = managed_pack.host_platform()
    manifest = {
        **fields(profile),
        "compatible_kapsl": f"={kapsl_version}",
        "platform": platform_name,
        "architecture": architecture,
        "settings_schema": json.loads((INTEGRATION / "settings-schema.json").read_text(encoding="utf-8")),
    }
    files = pack_files(launcher)
    payload = {key: manifest[key] for key in managed_pack.PAYLOAD_FIELDS}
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
    manifest["installed_bytes"] = sum(len(data) for data, _ in files.values())
    manifest["files"] = {name: hashlib.sha256(data).hexdigest() for name, (data, _) in sorted(files.items())}
    manifest_path = out / "manifest.json"
    manifest_path.write_bytes(managed_pack.json_bytes(manifest))
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", choices=sorted(identity.PROFILES), required=True)
    # The engine's release script names every pack's adapter; here it is the
    # launcher.
    parser.add_argument("--adapter", type=Path, default=HERE / "launcher.sh", help="installed as the entrypoint")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kapsl-version", default="0.3.3")
    args = parser.parse_args()
    try:
        print(package(args.profile, args.adapter, args.out, args.kapsl_version))
    except (managed_pack.PackageError, OSError) as error:
        print(f"package: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

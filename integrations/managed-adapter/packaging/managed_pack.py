"""Lay out a managed pack and write its manifest (backend contract v1).

Shared by the managed adapters' pack/package.py scripts, which give the
fields their pack declares:

  <out>/root/            the adapter at its entrypoint, bin/python (with
                         --python), LICENSE, NOTICE, backend-pack.json
  <out>/manifest.json    the pack manifest: the fields, pack_version (the
                         adapter crate's version), compatible_kapsl, the host
                         platform, the settings schema, and the SHA-256 of
                         every file

A release lays the certified Python environment out next to the adapter
(bin/python) before packaging; the conformance run passes a stub instead.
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


def crate_version(crate: Path) -> str:
    """The adapter crate's version, which its descriptor reports."""
    text = (crate / "Cargo.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"$', text, re.MULTILINE)
    if match is None:
        raise PackageError(f"{crate / 'Cargo.toml'} has no version")
    return match.group(1)


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def manifest_fields(fields: dict, crate: Path, kapsl_version: str) -> dict:
    platform_name, architecture = host_platform()
    settings_schema = json.loads((crate / "settings-schema.json").read_text(encoding="utf-8"))
    return {
        **fields,
        "pack_version": crate_version(crate),
        "compatible_kapsl": f"={kapsl_version}",
        "platform": platform_name,
        "architecture": architecture,
        "settings_schema": settings_schema,
    }


def package(
    fields: dict, crate: Path, notices: Path, adapter: Path, out: Path, python: Path | None, kapsl_version: str
) -> Path:
    """Writes the pack for `crate`'s built `adapter`; `notices` holds its LICENSE and NOTICE."""
    if not adapter.is_file():
        raise PackageError(f"{adapter} is not built")
    fields = manifest_fields(fields, crate, kapsl_version)
    payload = {key: fields[key] for key in PAYLOAD_FIELDS}
    files: dict[str, tuple[bytes, int]] = {
        fields["entrypoint"]: (adapter.read_bytes(), 0o755),
        "LICENSE": ((notices / "LICENSE").read_bytes(), 0o644),
        "NOTICE": ((notices / "NOTICE").read_bytes(), 0o644),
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


def main(fields: dict, crate: Path, notices: Path, description: str) -> int:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", type=Path, required=True, help="the built adapter binary")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--python", type=Path, help="installed as bin/python")
    parser.add_argument("--kapsl-version", default="0.3.3")
    args = parser.parse_args()
    try:
        print(package(fields, crate, notices, args.adapter, args.out, args.python, args.kapsl_version))
    except (PackageError, OSError) as error:
        print(f"package: {error}", file=sys.stderr)
        return 1
    return 0

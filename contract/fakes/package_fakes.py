#!/usr/bin/env python3
"""Lay out the two fake packs the way an installed pack looks, and optionally
sign them into a pack index with a test key.

For each fake, the output holds:

  <out>/<backend>/root/            the pack's files: entrypoint, LICENSE,
                                   backend-pack.json
  <out>/<backend>/manifest.json    its signed manifest (pack fields + files)

With --signing-key, it also writes deterministic archives with a detached
Ed25519 signature each, and a signed index listing both packs:

  <out>/packs/<artifact>.tar.gz[.sha256|.sig]
  <out>/backend-index.json[.sig]

With --container-image, the managed fake is a container pack: Kapsl 0.3.4 and
later runs its entrypoint inside that image, which needs only a C library as
new as this machine's.

Signatures use the same domains as Kapsl's release tooling, so an engine
given the test public key in KAPSL_BACKEND_PUBLIC_KEYS and the index in
KAPSL_BACKEND_INDEX_PATH accepts their signatures. Signing needs OpenSSL 3.

Usage:
  package_fakes.py --target-dir target/debug --out DIR
                   [--kapsl-version 0.3.3] [--container-image REPOSITORY@sha256:DIGEST]
                   [--signing-key key.pem --public-key BASE64]
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

CONTRACT = Path(__file__).resolve().parents[1]
REPOSITORY = CONTRACT.parent
ARTIFACT_DOMAIN = b"kapsl-backend-artifact-v1\0"
INDEX_DOMAIN = b"kapsl-backend-index-v1\0"
# Fixed archive timestamp, so two runs produce identical bytes.
SOURCE_DATE_EPOCH = 1_765_324_800

FORMATS = ["kapsl-fake"]
MODEL_TYPES = ["fake-echo"]
TASKS = ["generate"]
SETTINGS_SCHEMA = {
    "type": "object",
    "properties": {
        "chunk_delay_ms": {"type": "integer", "minimum": 0},
        "stream_chunks": {"type": "integer", "minimum": 0},
    },
    "additionalProperties": False,
}
# More than any image needs that has little beyond a C library.
CONTAINER_IMAGE_BYTES = 256 << 20
CAPABILITIES = {
    "batching": True,
    "streaming": True,
    "cancellation": True,
    "memory_reporting": True,
    "governed_device_allocator": False,
    "scoped_device_allocator": False,
    "kv_participation": False,
    "concurrent_inference": True,
}


class PackageError(Exception):
    pass


def host_platform() -> tuple[str, str]:
    """Kapsl's platform name and architecture for this machine."""
    machine = platform.machine().lower()
    architecture = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "aarch64", "aarch64": "aarch64"}.get(machine)
    system = {"linux": "linux", "darwin": "macos", "win32": "windows"}.get(sys.platform)
    if architecture is None or system is None:
        raise PackageError(f"unsupported host {sys.platform}/{machine}")
    return f"{system}-{architecture}", architecture


def fake_version() -> str:
    """The version the fakes report (kapsl-fake-backend's crate version)."""
    text = (CONTRACT / "fakes" / "model" / "Cargo.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"$', text, re.MULTILINE)
    if match is None:
        raise PackageError("kapsl-fake-backend has no version")
    return match.group(1)


def entrypoints(target_dir: Path) -> dict[str, tuple[Path, str]]:
    """Built entrypoint and its path inside the pack, per fake."""
    if sys.platform == "win32":
        library, executable = "kapsl_fake_native_pack.dll", "kapsl-fake-managed-pack.exe"
    elif sys.platform == "darwin":
        library, executable = "libkapsl_fake_native_pack.dylib", "kapsl-fake-managed-pack"
    else:
        library, executable = "libkapsl_fake_native_pack.so", "kapsl-fake-managed-pack"
    found = {
        "fake-native": (target_dir / library, f"lib/{library}"),
        "fake-managed": (target_dir / executable, f"bin/{executable}"),
    }
    for backend, (path, _) in found.items():
        if not path.is_file():
            raise PackageError(f"{backend}: {path} is not built (cargo build -p kapsl-fake-*-pack)")
    return found


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def manifest_fields(
    backend: str, entrypoint: str, version: str, kapsl_version: str, container_image: str | None = None
) -> dict:
    platform_name, architecture = host_platform()
    native = backend == "fake-native"
    manifest = {
        "schema_version": 1,
        "backend": backend,
        "profile": "cpu",
        "pack_version": version,
        "runtime_abi": 1,
        "adapter_abi": "kapsl-backend-v1" if native else "kapsl-managed-v1",
        "compatible_kapsl": f"={kapsl_version}",
        "platform": platform_name,
        "architecture": architecture,
        "accelerator_profile": "cpu",
        "accelerator_requirements": (
            {"kind": "cpu", "execution_providers": ["cpu"], "implicit_cpu_fallback": False}
            if native
            else {"kind": "cpu"}
        ),
        "execution_mode": "native" if native else "managed",
        "formats": FORMATS,
        "model_types": MODEL_TYPES,
        "tasks": TASKS,
        "capabilities": (
            dict(CAPABILITIES) if native else {**CAPABILITIES, "openai_wire": False, "elastic_memory": True}
        ),
        "memory_behavior": {
            "planned_reporting": True,
            "live_reporting": True,
            "request_reporting": True,
            "synchronize_before_free": False,
            **({"device_allocation": "none"} if native else {}),
        },
        "memory": {"host_bytes": 1_048_576},
        "settings_schema": SETTINGS_SCHEMA,
        "priority": 0,
        "entrypoint": entrypoint,
        "installer": {"kind": "extract"},
        "licenses": [{"name": "Apache-2.0", "path": "LICENSE"}],
    }
    if native:
        manifest["kv_mode"] = "native"
    elif container_image is not None:
        manifest["container"] = {"image": container_image, "image_bytes": CONTAINER_IMAGE_BYTES}
    return manifest


def pack_files(backend: str, built: Path, entrypoint: str, payload: dict) -> dict[str, tuple[bytes, int]]:
    """The pack's files: bytes and Unix mode."""
    executable = built.read_bytes()
    return {
        entrypoint: (executable, 0o755),
        "LICENSE": ((REPOSITORY / "LICENSE").read_bytes(), 0o644),
        "backend-pack.json": (json_bytes(payload), 0o644),
    }


def write_root(root: Path, files: dict[str, tuple[bytes, int]]) -> None:
    if root.exists():
        shutil.rmtree(root)
    for name, (data, mode) in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if os.name != "nt":
            path.chmod(mode)


def write_archive(path: Path, files: dict[str, tuple[bytes, int]]) -> None:
    """A deterministic tar.gz: sorted names, fixed owner, mode and time."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for name in sorted(files):
            data, mode = files[name]
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = mode
            info.mtime = SOURCE_DATE_EPOCH
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            archive.addfile(info, io.BytesIO(data))
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=SOURCE_DATE_EPOCH) as zipped:
        zipped.write(buffer.getvalue())


def sign(key: Path, public_key: str, message: bytes) -> str:
    """Ed25519 signature over `message` with OpenSSL, checked against the
    expected public key."""
    der = subprocess.run(
        ["openssl", "pkey", "-in", str(key), "-pubout", "-outform", "DER"],
        check=True,
        capture_output=True,
    ).stdout
    expected = base64.b64decode(public_key.removeprefix("ed25519:"), validate=True)
    if len(der) != 44 or der[-32:] != expected:
        raise PackageError("the signing key does not match --public-key")
    with tempfile.TemporaryDirectory(prefix="kapsl-fake-sign-") as temporary:
        source = Path(temporary) / "message"
        source.write_bytes(message)
        signature = subprocess.run(
            ["openssl", "pkeyutl", "-sign", "-rawin", "-inkey", str(key), "-in", str(source)],
            check=True,
            capture_output=True,
        ).stdout
    if len(signature) != 64:
        raise PackageError(f"OpenSSL produced a {len(signature)} byte signature")
    return "ed25519:" + base64.b64encode(signature).decode("ascii")


def package(args: argparse.Namespace) -> list[Path]:
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    version = fake_version()
    entries = []
    manifests = []
    for backend, (built, entrypoint) in entrypoints(args.target_dir).items():
        fields = manifest_fields(backend, entrypoint, version, args.kapsl_version, args.container_image)
        payload = {key: fields[key] for key in ("schema_version", "backend", "profile", "pack_version",
                                                 "runtime_abi", "adapter_abi", "platform", "execution_mode",
                                                 "entrypoint", "formats", "tasks", "capabilities",
                                                 "accelerator_requirements", "memory_behavior")}
        files = pack_files(backend, built, entrypoint, payload)
        manifest = {
            **fields,
            "installed_bytes": sum(len(data) for data, _ in files.values()),
            "files": {name: sha256_bytes(data) for name, (data, _) in sorted(files.items())},
        }
        write_root(out / backend / "root", files)
        manifest_path = out / backend / "manifest.json"
        manifest_path.write_bytes(json_bytes(manifest))
        manifests.append(manifest_path)
        if args.signing_key is None:
            continue
        packs = out / "packs"
        packs.mkdir(exist_ok=True)
        artifact = f"kapsl-backend-{backend}-cpu-{version}-{manifest['platform']}.tar.gz"
        archive = packs / artifact
        write_archive(archive, files)
        digest = sha256_bytes(archive.read_bytes())
        signature = sign(args.signing_key, args.public_key, ARTIFACT_DOMAIN + f"sha256:{digest}".encode("ascii"))
        (packs / f"{artifact}.sha256").write_text(f"{digest}  {artifact}\n", encoding="ascii")
        (packs / f"{artifact}.sig").write_text(f"{signature}\n", encoding="ascii")
        entries.append(
            {
                **manifest,
                "artifact": archive.resolve().as_uri(),
                "download_bytes": archive.stat().st_size,
                "sha256": digest,
                "signature": signature,
            }
        )
    if args.signing_key is not None:
        index = {
            "schema_version": 1,
            "runtime_version": args.kapsl_version,
            "generated_at": "2026-01-01T00:00:00Z",
            "packs": entries,
        }
        index_bytes = json_bytes(index)
        (out / "backend-index.json").write_bytes(index_bytes)
        (out / "backend-index.json.sig").write_text(
            sign(args.signing_key, args.public_key, INDEX_DOMAIN + index_bytes) + "\n", encoding="ascii"
        )
    return manifests


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target-dir", type=Path, required=True, help="cargo's output directory, e.g. target/debug")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kapsl-version", default="0.3.3")
    parser.add_argument("--container-image", help="run the managed fake in this image, pinned by digest (Linux)")
    parser.add_argument("--signing-key", type=Path, help="Ed25519 private key (PEM)")
    parser.add_argument("--public-key", help="its raw public key, base64")
    args = parser.parse_args()
    if (args.signing_key is None) != (args.public_key is None):
        parser.error("--signing-key and --public-key go together")
    try:
        for manifest in package(args):
            print(manifest)
    except (PackageError, OSError, subprocess.CalledProcessError) as error:
        print(f"package_fakes: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

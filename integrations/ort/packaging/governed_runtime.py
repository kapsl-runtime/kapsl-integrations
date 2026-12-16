"""Verify reviewed source-built ORT inputs before signing an accelerator pack."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from package_cpu import PackageError, read_bounded, sha256_file

ORT_ROOT = Path(__file__).resolve().parents[1]
PROVENANCE_NAME = "governed-runtime.json"
sys.path.insert(0, str(ORT_ROOT))
from runtime.prepare_source import recipe_identity, runtime_names, source_lock  # noqa: E402


def compatible_recipe(recorded: object, current: dict, compatibility: object) -> bool:
    if recorded == current:
        return True
    if not isinstance(recorded, dict) or not isinstance(compatibility, list):
        return False
    manifest_key = "adapter.Cargo.toml"
    # Rust dependency-only changes can reuse a reviewed C++ runtime, but only
    # through an explicit pair of complete manifest hashes in the artifact lock.
    # Every native source, header, patch and build-script hash still must match.
    if manifest_key not in recorded or manifest_key not in current:
        return False
    if {k: v for k, v in recorded.items() if k != manifest_key} != {
        k: v for k, v in current.items() if k != manifest_key
    }:
        return False
    return any(
        isinstance(entry, dict)
        and entry.get("build_sha256") == recorded[manifest_key]
        and entry.get("packaging_sha256") == current[manifest_key]
        and isinstance(entry.get("reason"), str)
        and bool(entry["reason"].strip())
        for entry in compatibility
    )


def verify(directory: Path, profile: str) -> dict:
    locks = json.loads((ORT_ROOT / "runtime/governed-runtimes.lock.json").read_text())
    if locks.get("schema_version") != 1:
        raise PackageError("unsupported governed ORT artifact lock schema")
    expected = locks.get("profiles", {}).get(profile)
    if not expected:
        raise PackageError(
            f"{profile} has no reviewed governed ORT runtime artifact lock; build and qualify the integration runtime before publishing a pack"
        )
    path = directory / PROVENANCE_NAME
    if path.is_symlink() or not path.is_file():
        raise PackageError("governed ORT runtime provenance is missing")
    if sha256_file(path) != expected.get("provenance_sha256"):
        raise PackageError(
            "governed ORT provenance differs from its reviewed artifact lock"
        )
    try:
        manifest = json.loads(read_bounded(path, "governed ORT provenance"))
    except (ValueError, OSError) as error:
        raise PackageError(f"invalid governed ORT provenance: {error}") from error
    if (
        manifest.get("schema_version") != 1
        or manifest.get("profile") != profile
        or manifest.get("source_commit") != source_lock()["commit"]
        or not compatible_recipe(
            manifest.get("recipe"),
            recipe_identity(),
            locks.get("adapter_manifest_compatibility", []),
        )
    ):
        raise PackageError(
            "governed ORT runtime does not match the reviewed source/build recipe"
        )
    files = manifest.get("files", {})
    if files != expected.get("files") or set(files) != set(
        runtime_names(profile).values()
    ):
        raise PackageError(
            "governed ORT runtime file set differs from its reviewed artifact lock"
        )
    for name, record in files.items():
        library = directory / name
        if (
            library.is_symlink()
            or not library.is_file()
            or library.stat().st_size != record.get("size")
            or sha256_file(library) != record.get("sha256")
        ):
            raise PackageError(
                f"governed ORT runtime object differs from its reviewed artifact lock: {name}"
            )
    return manifest

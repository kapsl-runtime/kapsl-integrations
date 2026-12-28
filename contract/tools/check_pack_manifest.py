#!/usr/bin/env python3
"""Check Kapsl backend pack manifests and signed indexes against contract v1.

    python contract/tools/check_pack_manifest.py PACK.json [...]
    python contract/tools/check_pack_manifest.py --index INDEX.json [...]

Runs the JSON Schema in contract/schema, then the rules a schema cannot
express (contract/schema/README.md). Exits 1 if any file fails.
Needs the `jsonschema` package, version 4.18 or later.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from referencing import Registry, Resource

SCHEMA_DIR = pathlib.Path(__file__).resolve().parent.parent / "schema"
PACK_SCHEMA_ID = "urn:kapsl:contract:backend-pack:v1"
INDEX_SCHEMA_ID = "urn:kapsl:contract:backend-index:v1"


def _load_schemas() -> tuple[dict[str, Any], dict[str, Any], Registry]:
    pack = json.loads((SCHEMA_DIR / "backend-pack.v1.json").read_text(encoding="utf-8"))
    index = json.loads((SCHEMA_DIR / "backend-index.v1.json").read_text(encoding="utf-8"))
    registry = Registry().with_resources(
        [
            (PACK_SCHEMA_ID, Resource.from_contents(pack)),
            (INDEX_SCHEMA_ID, Resource.from_contents(index)),
        ]
    )
    return pack, index, registry


PACK_SCHEMA, INDEX_SCHEMA, REGISTRY = _load_schemas()
PACK_VALIDATOR = Draft202012Validator(PACK_SCHEMA, registry=REGISTRY)
INDEX_VALIDATOR = Draft202012Validator(INDEX_SCHEMA, registry=REGISTRY)


def _schema_errors(validator: Draft202012Validator, document: Any) -> list[str]:
    errors = []
    for error in sorted(validator.iter_errors(document), key=lambda e: list(e.absolute_path)):
        where = "/".join(str(part) for part in error.absolute_path) or "(root)"
        errors.append(f"{where}: {error.message}")
    return errors


def pack_rules(pack: dict[str, Any]) -> list[str]:
    """Rules that relate fields to each other. Assumes the schema passed."""
    errors = []
    capabilities = pack["capabilities"]
    behavior = pack["memory_behavior"]
    files = pack["files"]
    governed = capabilities["governed_device_allocator"]

    if pack["accelerator_requirements"]["kind"] != pack["accelerator_profile"]:
        errors.append("accelerator_requirements.kind must equal accelerator_profile")
    # A pack that allocates its device memory itself says so; it reports
    # those allocations as backend-managed, as every pack must.
    owns_device_memory = behavior.get("device_allocation") == "backend"
    if (
        pack["execution_mode"] == "native"
        and pack["accelerator_profile"] != "cpu"
        and not governed
        and not owns_device_memory
    ):
        errors.append(
            "a native accelerator pack must use the governed device allocator, "
            'or declare memory_behavior.device_allocation "backend"'
        )
    if governed and owns_device_memory:
        errors.append(
            "a pack that uses the governed device allocator does not allocate "
            "its device memory itself"
        )
    if behavior["synchronize_before_free"] and not governed:
        errors.append("memory_behavior.synchronize_before_free requires the governed device allocator")
    if capabilities["scoped_device_allocator"] and "allocation_scope" not in behavior:
        errors.append("a scoped device allocator requires memory_behavior.allocation_scope")
    if "concurrent_runs" in pack and not capabilities["concurrent_inference"]:
        errors.append("concurrent_runs requires capabilities.concurrent_inference")
    if pack.get("memory", {}).get("per_run", False) and "concurrent_runs" not in pack:
        errors.append("memory.per_run requires concurrent_runs")
    if pack["entrypoint"] not in files:
        errors.append(f"entrypoint {pack['entrypoint']} needs a checksum in files")
    installer = pack.get("installer", {"kind": "extract"})
    if installer["kind"] == "bootstrap" and installer["path"] not in files:
        errors.append(f"installer.path {installer['path']} needs a checksum in files")
    packaged = [notice["path"] for notice in pack["licenses"] if "path" in notice]
    if not packaged:
        errors.append("at least one license must be packaged (have a path)")
    for path in packaged:
        if path not in files:
            errors.append(f"license {path} needs a checksum in files")
    blake3 = pack.get("files_blake3")
    if blake3 is not None and set(blake3) != set(files):
        errors.append("files_blake3 must list exactly the files in files")
    if pack["backend"] in pack.get("aliases", []):
        errors.append("aliases must not repeat the backend id")
    if "container" in pack:
        # The image brings the backend's userland; nothing runs on the host first.
        if installer["kind"] == "bootstrap":
            errors.append("a container pack installs by extracting; it has no bootstrap installer")
        # Whether the KV pool's memory handles reach a process in a container
        # is not verified yet, so a container pack does not take part.
        if capabilities["kv_participation"] or pack.get("kv_mode") == "shared_pool":
            errors.append(
                "a container pack cannot take part in the engine's KV memory yet "
                '(kv_participation, kv_mode "shared_pool")'
            )
    settings_schema = pack.get("settings_schema")
    if settings_schema is not None:
        try:
            Draft202012Validator.check_schema(settings_schema)
        except SchemaError as error:
            errors.append(f"settings_schema is not a valid JSON Schema: {error.message}")
    return errors


def check_pack(pack: Any) -> list[str]:
    errors = _schema_errors(PACK_VALIDATOR, pack)
    return errors or pack_rules(pack)


def check_index(index: Any) -> list[str]:
    errors = _schema_errors(INDEX_VALIDATOR, index)
    if errors:
        return errors
    names: dict[str, str] = {}
    identities = set()
    for position, pack in enumerate(index["packs"]):
        label = f"packs/{position} ({pack['backend']}/{pack['profile']})"
        errors.extend(f"{label}: {message}" for message in pack_rules(pack))
        identity = (pack["backend"], pack["profile"], pack["platform"], pack["pack_version"])
        if identity in identities:
            errors.append(f"{label}: the same backend, profile, platform and version appear twice")
        identities.add(identity)
        for name in [pack["backend"], *pack.get("aliases", [])]:
            owner = names.setdefault(name, pack["backend"])
            if owner != pack["backend"]:
                errors.append(f"{label}: id {name} already names backend {owner}")
    return errors


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index", action="store_true", help="the files are signed indexes")
    parser.add_argument("files", nargs="+", type=pathlib.Path)
    args = parser.parse_args(argv)
    failed = False
    for path in args.files:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            print(f"{path}: cannot read: {error}")
            failed = True
            continue
        errors = check_index(document) if args.index else check_pack(document)
        for message in errors:
            print(f"{path}: {message}")
        if errors:
            failed = True
        else:
            print(f"{path}: ok")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

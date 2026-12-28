#!/usr/bin/env python3
"""Build and optionally sign the reproducible ORT CPU pack for one native platform.

Packs are built and inspected on their own platform: linux-x86_64, linux-aarch64,
macos-aarch64 or windows-x86_64. Each pack holds the adapter entrypoint beside the
official ONNX Runtime library it links, and nothing else that is executable.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import gzip
import hashlib
import io
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from fetch_ort_notices import (
    NOTICE_SHA256,
    ORT_RUNTIME_VERSION,
    NoticeFetchError,
    validate_notice,
)
from fetch_ort_platform_runtime import CPU_RUNTIMES, PlatformRuntime, RuntimeFile
from fetch_ort_runtime import RUNTIME_SONAME as RUNTIME_SONAME  # package_accelerator
from native_binary import (
    CPU_TYPE_ARM64,
    IMAGE_FILE_MACHINE_AMD64,
    BinaryFormatError,
    MachOLibrary,
    PeLibrary,
    read_macho,
    read_pe,
)

SCHEMA_VERSION = 1
RUNTIME_ABI = 1
ADAPTER_ABI = "kapsl-backend-v1"
ADAPTER_VERSION = "0.2.3"
ORT_BINDING_VERSION = "2.0.0-rc.11"
RUST_TOOLCHAIN = "1.92.0"
TARGET = "x86_64-unknown-linux-gnu"
PLATFORM = "linux-x86_64"
ENTRYPOINT = "libkapsl_backend_ort.so"
SUPPORTED_FORMATS = ("onnx",)
SUPPORTED_TASKS = (
    "forward",
    "embed",
    "classify",
    "detect",
    "transcribe",
    "generate",
)
PROVENANCE_PATH = "provenance.json"
ARTIFACT_SIGNATURE_ALGORITHM = "ed25519"
ARTIFACT_SIGNATURE_DOMAIN = "kapsl-backend-artifact-v1"
ARTIFACT_DOMAIN = b"kapsl-backend-artifact-v1\0"
HEX_COMMIT = re.compile(r"[0-9a-f]{40}")
RUNTIME_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?")
MAX_INPUT_BYTES = 1024 * 1024 * 1024
MAX_GLIBC_VERSION = (2, 35)
ALLOWED_SYSTEM_LIBRARIES = {
    "ld-linux-x86-64.so.2",
    "libatomic.so.1",
    "libc.so.6",
    "libdl.so.2",
    "libgcc_s.so.1",
    "libgomp.so.1",
    "libm.so.6",
    "libpthread.so.0",
    "libresolv.so.2",
    "librt.so.1",
    "libstdc++.so.6",
    "libutil.so.1",
}
EM_X86_64 = 62
EM_AARCH64 = 183
ELF_MACHINE_NAMES = {EM_X86_64: "x86_64", EM_AARCH64: "aarch64"}
# Microsoft's macOS arm64 ONNX Runtime 1.23.2 declares macOS 13.4; the adapter is
# built for the same deployment target (build_cpu_pack.sh), so no pack file may need
# a newer macOS.
MAX_MACOS_VERSION = (13, 4)
MACOS_SYSTEM_PREFIXES = ("/usr/lib/", "/System/Library/Frameworks/")
# Windows DLLs every supported Windows installation provides.
WINDOWS_SYSTEM_LIBRARIES = frozenset(
    {
        "advapi32.dll",
        "bcrypt.dll",
        "bcryptprimitives.dll",
        "cfgmgr32.dll",
        "crypt32.dll",
        "dbghelp.dll",
        "dxgi.dll",
        "iphlpapi.dll",
        "kernel32.dll",
        "ncrypt.dll",
        "ntdll.dll",
        "ole32.dll",
        "oleaut32.dll",
        "powrprof.dll",
        "psapi.dll",
        "rpcrt4.dll",
        "secur32.dll",
        "setupapi.dll",
        "shell32.dll",
        "shlwapi.dll",
        "user32.dll",
        "userenv.dll",
        "version.dll",
        "winmm.dll",
        "ws2_32.dll",
    }
)
WINDOWS_SYSTEM_PREFIXES = ("api-ms-win-", "ext-ms-win-")
# The Microsoft Visual C++ 2015-2022 x64 runtime. Microsoft's onnxruntime.dll imports
# it, so the host needs the Visual C++ Redistributable whatever the adapter does.
MSVC_RUNTIME_LIBRARIES = frozenset(
    {
        "msvcp140.dll",
        "msvcp140_1.dll",
        "msvcp140_2.dll",
        "msvcp140_atomic_wait.dll",
        "msvcp140_codecvt_ids.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
    }
)
ACCELERATOR_TOKENS = ("onnxruntime", "cuda", "cudnn", "nvinfer", "tensorrt", "directml")


@dataclass(frozen=True)
class CpuPlatform:
    """One native target of the ORT CPU pack and the load contract it must meet."""

    name: str
    architecture: str
    binary_format: str
    host_system: str
    host_machines: tuple[str, ...]
    runtime: PlatformRuntime
    elf_machine: int = 0
    maximum_glibc: tuple[int, ...] = ()
    system_libraries: frozenset[str] = frozenset()

    @property
    def target(self) -> str:
        return self.runtime.target

    @property
    def entrypoint(self) -> str:
        return self.runtime.entrypoint

    @property
    def runtime_file(self) -> RuntimeFile:
        shipped = [item for item in self.runtime.files if not item.build_only]
        if len(shipped) != 1:
            raise PackageError(f"{self.name} must lock exactly one ORT runtime library")
        return shipped[0]

    @property
    def runtime_library(self) -> str:
        return self.runtime_file.output_name

    @property
    def runtime_sha256(self) -> str:
        return self.runtime_file.sha256


LINUX_X86_64 = CpuPlatform(
    name="linux-x86_64",
    architecture="x86_64",
    binary_format="elf",
    host_system="Linux",
    host_machines=("x86_64", "amd64"),
    runtime=CPU_RUNTIMES["linux-x86_64"],
    elf_machine=EM_X86_64,
    maximum_glibc=MAX_GLIBC_VERSION,
    system_libraries=frozenset(ALLOWED_SYSTEM_LIBRARIES),
)
LINUX_AARCH64 = CpuPlatform(
    name="linux-aarch64",
    architecture="aarch64",
    binary_format="elf",
    host_system="Linux",
    host_machines=("aarch64", "arm64"),
    runtime=CPU_RUNTIMES["linux-aarch64"],
    elf_machine=EM_AARCH64,
    # Built on ubuntu-22.04-arm, the same glibc baseline as linux-x86_64.
    maximum_glibc=(2, 35),
    system_libraries=frozenset(
        (ALLOWED_SYSTEM_LIBRARIES - {"ld-linux-x86-64.so.2"})
        | {"ld-linux-aarch64.so.1"}
    ),
)
MACOS_AARCH64 = CpuPlatform(
    name="macos-aarch64",
    architecture="aarch64",
    binary_format="macho",
    host_system="Darwin",
    host_machines=("arm64",),
    runtime=CPU_RUNTIMES["macos-aarch64"],
)
WINDOWS_X86_64 = CpuPlatform(
    name="windows-x86_64",
    architecture="x86_64",
    binary_format="pe",
    host_system="Windows",
    host_machines=("AMD64", "x86_64"),
    runtime=CPU_RUNTIMES["windows-x86_64"],
)
CPU_PLATFORMS = {
    item.name: item
    for item in (LINUX_X86_64, LINUX_AARCH64, MACOS_AARCH64, WINDOWS_X86_64)
}


def capability_contract(governed_device_allocator: bool) -> dict[str, bool]:
    """Return the backend-neutral capabilities repeated in both manifests."""
    return {
        "batching": True,
        "cancellation": True,
        "concurrent_inference": True,
        "governed_device_allocator": governed_device_allocator,
        "kv_participation": False,
        "memory_reporting": True,
        "scoped_device_allocator": governed_device_allocator,
        "streaming": True,
    }


def memory_behavior(governed_device_allocator: bool) -> dict[str, Any]:
    """Describe memory ownership without embedding backend implementation types."""
    behabvior = {
        "device_allocation": (
            "host-governed-scoped" if governed_device_allocator else "none"
        ),
        "live_reporting": True,
        "planned_reporting": True,
        "request_reporting": True,
        "synchronize_before_free": governed_device_allocator,
    }

    if governed_device_allocator:
        behabvior["allocation_scope"] = "kapsl-scoped-device-allocator-v1"
    return behabvior


def artifact_authentication() -> dict[str, Any]:
    """Declare the detached artifact authentication contract; never key material."""
    return {
        "hash_algorithm": "sha256",
        "signature_algorithm": ARTIFACT_SIGNATURE_ALGORITHM,
        "signature_domain": ARTIFACT_SIGNATURE_DOMAIN,
        "signature_encoding": "ed25519:base64-raw",
        "signature_location": "detached",
    }


def ort_settings_schema() -> dict[str, Any]:
    provider = {"type": "string", "enum": ["cpu", "cuda", "tensorrt"]}

    positive_int = {"type": "integer", "minimum": 1}

    one_to_64 = {**positive_int, "maximum": 64}

    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "preferred_provider": provider,
            "fallback_providers": {"type": "array", "items": provider},
            "onnx_tuning": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "memory_pattern": {"type": "boolean"},
                    "disable_cpu_mem_arena": {"type": "boolean"},
                    "session_buckets": one_to_64,
                    "peak_concurrency_hint": one_to_64,
                    "bucket_dim_granularity": positive_int,
                    "bucket_max_dims": positive_int,
                    "intra_op_threads": positive_int,
                },
            },
        },
    }


def concurrent_runs() -> dict[str, Any]:
    """One run for each session. `default_session_pool_size` in the adapter's
    `model.rs` uses the same setting and the same default."""
    return {
        "setting": "onnx_tuning.peak_concurrency_hint",
        "default_maximum": 4,
    }


def common_pack_contract(governed_device_allocator: bool) -> dict[str, Any]:
    return {
        "formats": list(SUPPORTED_FORMATS),
        "tasks": list(SUPPORTED_TASKS),
        "capabilities": capability_contract(governed_device_allocator),
        "memory_behavior": memory_behavior(governed_device_allocator),
        "concurrent_runs": concurrent_runs(),
        "settings_schema": ort_settings_schema(),
    }


PACK_CONTRACT_FIELDS = (
    "schema_version",
    "backend",
    "profile",
    "pack_version",
    "runtime_abi",
    "adapter_abi",
    "platform",
    "execution_mode",
    "entrypoint",
    "formats",
    "tasks",
    "capabilities",
    "accelerator_requirements",
    "memory_behavior",
    "concurrent_runs",
    "settings_schema",
)


class PackageError(RuntimeError):
    """The pack inputs or resulting archive violate the release contract."""


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while block := handle.read(1024 * 1024):
                digest.update(block)
    except OSError as error:
        raise PackageError(f"hash {path}: {error}") from error
    return digest.hexdigest()


def read_bounded(path: Path, label: str) -> bytes:
    try:
        size = path.stat().st_size
        if size <= 0 or size > MAX_INPUT_BYTES:
            raise PackageError(
                f"{label} must contain 1..{MAX_INPUT_BYTES} bytes: {path}"
            )
        return path.read_bytes()
    except OSError as error:
        raise PackageError(f"read {label} {path}: {error}") from error


def atomic_write(path: Path, payload: bytes, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        # Windows has no POSIX modes; archive members carry their own.
        if os.name != "nt":
            os.fchmod(descriptor, mode)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def run_tool(arguments: Sequence[str], label: str) -> str:
    try:
        completed = subprocess.run(
            list(arguments),
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", "")
        raise PackageError(f"{label}: {error}: {detail}") from error
    return completed.stdout


def inspect_elf_header(path: Path, label: str, expected: int = EM_X86_64) -> None:
    try:
        with path.open("rb") as stream:
            payload = stream.read(20)
    except OSError as error:
        raise PackageError(f"read {label} {path}: {error}") from error
    if len(payload) < 20 or payload[:4] != b"\x7fELF":
        raise PackageError(f"{label} must be an ELF library")
    if payload[4] != 2 or payload[5] != 1:
        raise PackageError(f"{label} must be little-endian ELF64")
    machine = struct.unpack_from("<H", payload, 18)[0]
    if machine != expected:
        raise PackageError(
            f"{label} has ELF machine {machine}; expected "
            f"{ELF_MACHINE_NAMES.get(expected, 'unknown')} ({expected})"
        )


def inspect_glibc_contract(
    path: Path,
    label: str,
    maximum_glibc: tuple[int, ...] = MAX_GLIBC_VERSION,
    *,
    allow_dependency_free: bool = False,
) -> str | None:
    version_info = run_tool(
        ["readelf", "--version-info", "--wide", str(path)],
        f"inspect {label} glibc versions",
    )
    versions = {
        tuple(int(component) for component in raw.split("."))
        for raw in re.findall(r"\bGLIBC_([0-9]+(?:\.[0-9]+)+)\b", version_info)
    }
    if not versions:
        if allow_dependency_free:
            needed, _, _ = parse_dynamic_contract(path, label)
            unresolved = run_tool(
                ["nm", "-D", "--undefined-only", str(path)],
                f"inspect {label} unresolved symbols",
            )
            # ORT's shared-provider host can contain only pointer accessors,
            # with no libc dependency. Permit the optional compiler CRT hooks,
            # but never infer compatibility for required unversioned imports.
            crt_hooks = {
                "_ITM_deregisterTMCloneTable",
                "_ITM_registerTMCloneTable",
                "__cxa_finalize",
                "__gmon_start__",
            }
            imports = [line.split() for line in unresolved.splitlines() if line.strip()]
            if not needed and all(
                len(fields) == 2 and fields[0] in {"w", "v"} and fields[1] in crt_hooks
                for fields in imports
            ):
                return None
        raise PackageError(f"{label} declares no versioned glibc requirements")
    maximum = max(versions)
    if maximum > maximum_glibc:
        rendered = ".".join(str(component) for component in maximum)
        policy = ".".join(str(component) for component in maximum_glibc)
        raise PackageError(
            f"{label} requires GLIBC_{rendered}; release policy permits at most "
            f"GLIBC_{policy}"
        )
    dynamic_symbols = run_tool(
        ["readelf", "--dyn-syms", "--wide", str(path)],
        f"inspect {label} dynamic symbols",
    )
    c23_symbols = sorted(
        set(re.findall(r"\b(__isoc23_[A-Za-z0-9_]+)", dynamic_symbols))
    )
    if c23_symbols:
        raise PackageError(
            f"{label} imports unsupported C23 glibc symbols: " + ", ".join(c23_symbols)
        )
    return ".".join(str(component) for component in maximum)


def parse_dynamic_contract(
    path: Path, label: str
) -> tuple[list[str], str | None, list[str]]:
    dynamic = run_tool(["readelf", "-d", str(path)], f"inspect {label} dependencies")
    needed = sorted(set(re.findall(r"\(NEEDED\).*\[([^]]+)]", dynamic)))
    sonames = sorted(set(re.findall(r"\(SONAME\).*\[([^]]+)]", dynamic)))
    if len(sonames) > 1:
        raise PackageError(f"{label} declares multiple ELF SONAME values")
    runpaths: list[str] = []
    for value in re.findall(r"\((?:RPATH|RUNPATH)\).*\[([^]]*)]", dynamic):
        for component in value.split(":"):
            if (
                component
                and component != "$ORIGIN"
                and not component.startswith("$ORIGIN/")
            ):
                raise PackageError(
                    f"{label} contains a non-pack-local runtime path: {component}"
                )
            if component:
                runpaths.append(component)
    return needed, sonames[0] if sonames else None, runpaths


def reject_accelerator_dependencies(names: Sequence[str], runtime: str) -> None:
    for name in names:
        lowered = name.lower()
        if lowered != runtime.lower() and any(
            token in lowered for token in ACCELERATOR_TOKENS
        ):
            raise PackageError(
                f"CPU entrypoint unexpectedly links accelerator/runtime {name}"
            )


def verify_runtime_lock(path: Path, pack_platform: CpuPlatform) -> str:
    digest = sha256_file(path)
    if digest != pack_platform.runtime_sha256:
        raise PackageError(
            f"ONNX Runtime library has SHA-256 {digest}; "
            f"expected {pack_platform.runtime_sha256}"
        )
    return digest


def inspect_linux_adapter(
    path: Path, pack_platform: CpuPlatform = LINUX_X86_64
) -> dict[str, Any]:
    inspect_elf_header(path, "ORT adapter library", pack_platform.elf_machine)
    symbols = run_tool(["nm", "-D", "--defined-only", str(path)], "inspect symbols")
    if not re.search(r"(?:^|\s)kapsl_backend_v1$", symbols, re.MULTILINE):
        raise PackageError("ORT CPU pack entrypoint does not export kapsl_backend_v1")

    runtime = pack_platform.runtime_library
    needed, _, runpaths = parse_dynamic_contract(path, "ORT adapter library")
    unexpected = sorted(set(needed) - pack_platform.system_libraries - {runtime})
    if unexpected:
        raise PackageError(
            "ORT CPU entrypoint has unpackaged non-system dependencies: "
            + ", ".join(unexpected)
        )
    if runtime not in needed:
        raise PackageError(
            f"ORT CPU entrypoint must dynamically link the pack-local {runtime}"
        )
    reject_accelerator_dependencies(needed, runtime)
    if "$ORIGIN" not in runpaths:
        raise PackageError(
            "ORT CPU entrypoint must resolve its runtime through $ORIGIN"
        )
    return {
        "needed_libraries": needed,
        "maximum_required_glibc": inspect_glibc_contract(
            path, "ORT adapter library", pack_platform.maximum_glibc
        ),
    }


def inspect_linux_runtime(
    path: Path, pack_platform: CpuPlatform = LINUX_X86_64
) -> dict[str, Any]:
    inspect_elf_header(path, "ONNX Runtime library", pack_platform.elf_machine)
    digest = verify_runtime_lock(path, pack_platform)
    runtime = pack_platform.runtime_library
    needed, soname, _ = parse_dynamic_contract(path, "ONNX Runtime library")
    if soname != runtime:
        raise PackageError(
            f"ONNX Runtime library SONAME is {soname!r}; expected {runtime!r}"
        )
    unexpected = sorted(set(needed) - pack_platform.system_libraries)
    if unexpected:
        raise PackageError(
            "ONNX Runtime library has unexpected non-system dependencies: "
            + ", ".join(unexpected)
        )
    return {
        "needed_libraries": needed,
        "soname": soname,
        "sha256": digest,
        "maximum_required_glibc": inspect_glibc_contract(
            path, "ONNX Runtime library", pack_platform.maximum_glibc
        ),
    }


def parse_version(value: str) -> tuple[int, ...]:
    return tuple(int(component) for component in value.split("."))


def is_macos_system_library(name: str) -> bool:
    return name.startswith(MACOS_SYSTEM_PREFIXES)


def inspect_macho(path: Path, label: str) -> MachOLibrary:
    try:
        library = read_macho(path)
    except BinaryFormatError as error:
        raise PackageError(f"{label}: {error}") from error
    if library.cpu_type != CPU_TYPE_ARM64:
        raise PackageError(f"{label} is not an arm64 Mach-O library")
    if not library.code_signed:
        raise PackageError(f"{label} has no code signature; arm64 macOS refuses it")
    if library.minimum_macos is None:
        raise PackageError(f"{label} declares no minimum macOS version")
    if parse_version(library.minimum_macos) > MAX_MACOS_VERSION:
        policy = ".".join(str(component) for component in MAX_MACOS_VERSION)
        raise PackageError(
            f"{label} requires macOS {library.minimum_macos}; release policy "
            f"permits at most macOS {policy}"
        )
    # Ad-hoc, upstream or Developer ID: whatever signs the file must verify.
    run_tool(
        ["codesign", "--verify", "--strict", str(path)], f"verify {label} signature"
    )
    return library


def inspect_macos_adapter(
    path: Path, pack_platform: CpuPlatform = MACOS_AARCH64
) -> dict[str, Any]:
    label = "ORT adapter library"
    library = inspect_macho(path, label)
    install_name = f"@rpath/{pack_platform.entrypoint}"
    if library.install_name != install_name:
        raise PackageError(
            f"{label} install name is {library.install_name!r}; expected {install_name!r}"
        )
    symbols = run_tool(["nm", "-gU", str(path)], "inspect symbols")
    if not re.search(r"(?:^|\s)_kapsl_backend_v1$", symbols, re.MULTILINE):
        raise PackageError("ORT CPU pack entrypoint does not export kapsl_backend_v1")

    runtime = f"@rpath/{pack_platform.runtime_library}"
    unexpected = sorted(
        name
        for name in library.dependencies
        if name != runtime and not is_macos_system_library(name)
    )
    if unexpected:
        raise PackageError(
            "ORT CPU entrypoint has unpackaged non-system dependencies: "
            + ", ".join(unexpected)
        )
    if runtime not in library.dependencies:
        raise PackageError(
            f"ORT CPU entrypoint must dynamically link the pack-local {runtime}"
        )
    reject_accelerator_dependencies(library.dependencies, runtime)
    for rpath in library.rpaths:
        if rpath != "@loader_path" and not rpath.startswith("@loader_path/"):
            raise PackageError(f"{label} contains a non-pack-local run path: {rpath}")
    if "@loader_path" not in library.rpaths:
        raise PackageError(
            "ORT CPU entrypoint must resolve its runtime through @loader_path"
        )
    return {
        "install_name": library.install_name,
        "needed_libraries": sorted(library.dependencies),
        "run_paths": sorted(library.rpaths),
        "minimum_macos": library.minimum_macos,
        "code_signing": "as-built",
    }


def inspect_macos_runtime(
    path: Path, pack_platform: CpuPlatform = MACOS_AARCH64, *, verify_lock: bool = True
) -> dict[str, Any]:
    label = "ONNX Runtime library"
    digest = (
        verify_runtime_lock(path, pack_platform) if verify_lock else sha256_file(path)
    )
    library = inspect_macho(path, label)
    install_name = f"@rpath/{pack_platform.runtime_library}"
    if library.install_name != install_name:
        raise PackageError(
            f"{label} install name is {library.install_name!r}; expected {install_name!r}"
        )
    unexpected = sorted(
        name for name in library.dependencies if not is_macos_system_library(name)
    )
    if unexpected:
        raise PackageError(
            f"{label} has unexpected non-system dependencies: " + ", ".join(unexpected)
        )
    return {
        "install_name": library.install_name,
        "needed_libraries": sorted(library.dependencies),
        "minimum_macos": library.minimum_macos,
        "sha256": digest,
        "upstream_sha256": digest,
        "code_signing": "as-built",
    }


def is_windows_system_library(name: str) -> bool:
    lowered = name.lower()
    return (
        lowered in WINDOWS_SYSTEM_LIBRARIES
        or lowered in MSVC_RUNTIME_LIBRARIES
        or lowered.startswith(WINDOWS_SYSTEM_PREFIXES)
    )


def inspect_pe(path: Path, label: str) -> PeLibrary:
    try:
        library = read_pe(path)
    except BinaryFormatError as error:
        raise PackageError(f"{label}: {error}") from error
    if library.machine != IMAGE_FILE_MACHINE_AMD64:
        raise PackageError(f"{label} is not an x86_64 (AMD64) DLL")
    return library


def inspect_windows_adapter(
    path: Path, pack_platform: CpuPlatform = WINDOWS_X86_64
) -> dict[str, Any]:
    library = inspect_pe(path, "ORT adapter library")
    if "kapsl_backend_v1" not in library.exports:
        raise PackageError("ORT CPU pack entrypoint does not export kapsl_backend_v1")
    runtime = pack_platform.runtime_library
    dependencies = (*library.imports, *library.delay_imports)
    unexpected = sorted(
        name
        for name in dependencies
        if name.lower() != runtime.lower() and not is_windows_system_library(name)
    )
    if unexpected:
        raise PackageError(
            "ORT CPU entrypoint has unpackaged non-system dependencies: "
            + ", ".join(unexpected)
        )
    # A load-time import lets the host's LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR find the
    # pack-local runtime beside the adapter before any other onnxruntime.dll.
    if runtime.lower() not in {name.lower() for name in library.imports}:
        raise PackageError(
            f"ORT CPU entrypoint must import the pack-local {runtime} at load time"
        )
    reject_accelerator_dependencies(dependencies, runtime)
    return {
        "needed_libraries": sorted(library.imports),
        "delay_load_libraries": sorted(library.delay_imports),
    }


def inspect_windows_runtime(
    path: Path, pack_platform: CpuPlatform = WINDOWS_X86_64
) -> dict[str, Any]:
    label = "ONNX Runtime library"
    digest = verify_runtime_lock(path, pack_platform)
    library = inspect_pe(path, label)
    if "OrtGetApiBase" not in library.exports:
        raise PackageError(f"{label} does not export OrtGetApiBase")
    unexpected = sorted(
        name
        for name in (*library.imports, *library.delay_imports)
        if not is_windows_system_library(name)
    )
    if unexpected:
        raise PackageError(
            f"{label} has unexpected non-system dependencies: " + ", ".join(unexpected)
        )
    return {
        "needed_libraries": sorted(library.imports),
        "delay_load_libraries": sorted(library.delay_imports),
        "sha256": digest,
    }


def inspect_adapter(path: Path, pack_platform: CpuPlatform) -> dict[str, Any]:
    if pack_platform.binary_format == "elf":
        return inspect_linux_adapter(path, pack_platform)
    if pack_platform.binary_format == "macho":
        return inspect_macos_adapter(path, pack_platform)
    return inspect_windows_adapter(path, pack_platform)


def inspect_runtime(path: Path, pack_platform: CpuPlatform) -> dict[str, Any]:
    if pack_platform.binary_format == "elf":
        return inspect_linux_runtime(path, pack_platform)
    if pack_platform.binary_format == "macho":
        return inspect_macos_runtime(path, pack_platform)
    return inspect_windows_runtime(path, pack_platform)


def apply_macos_signing_hook(
    hook: Path,
    staging: Path,
    library_path: Path,
    runtime_library_path: Path,
    adapter_inspection: Mapping[str, Any],
    runtime_inspection: Mapping[str, Any],
    pack_platform: CpuPlatform = MACOS_AARCH64,
) -> tuple[Path, Path, dict[str, Any], dict[str, Any]]:
    """MACOS SIGNING HOOK: re-sign the pack's dylibs after inspection, before archiving.

    The hook runs as `HOOK ADAPTER RUNTIME` on staged copies and must re-sign both in
    place, for example with `codesign --force --timestamp --options runtime --sign
    "Developer ID Application: ..."`, so library validation in the hardened `kapsl`
    accepts them. The archive then holds the re-signed bytes and their hashes; the
    provenance keeps the upstream runtime digest. Signatures must verify afterwards
    and the load contract (install names, dependencies, run paths) must not change.
    """
    staged_library = staging / pack_platform.entrypoint
    staged_runtime = staging / pack_platform.runtime_library
    shutil.copyfile(library_path, staged_library)
    shutil.copyfile(runtime_library_path, staged_runtime)
    try:
        subprocess.run(
            [str(hook), str(staged_library), str(staged_runtime)], check=True
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise PackageError(f"macOS signing hook failed: {error}") from error
    signed_adapter = inspect_macos_adapter(staged_library, pack_platform)
    signed_runtime = inspect_macos_runtime(
        staged_runtime, pack_platform, verify_lock=False
    )
    ignored = {"sha256", "upstream_sha256", "code_signing"}
    for label, before, after in (
        ("adapter", adapter_inspection, signed_adapter),
        ("ONNX Runtime library", runtime_inspection, signed_runtime),
    ):
        if {key: value for key, value in before.items() if key not in ignored} != {
            key: value for key, value in after.items() if key not in ignored
        }:
            raise PackageError(f"macOS signing hook changed the {label} load contract")
    signed_adapter["code_signing"] = "release-signing-hook"
    signed_runtime["code_signing"] = "release-signing-hook"
    signed_runtime["upstream_sha256"] = runtime_inspection["sha256"]
    return staged_library, staged_runtime, signed_adapter, signed_runtime


def validate_source_contract(
    repository_root: Path, source_commit: str, epoch: int
) -> None:
    if not repository_root.is_dir():
        raise PackageError(f"repository root is not a directory: {repository_root}")
    head = run_tool(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        "resolve source commit",
    ).strip()
    if head != source_commit:
        raise PackageError(
            f"source commit is {source_commit}, but checkout HEAD is {head}"
        )
    status = run_tool(
        ["git", "-C", str(repository_root), "status", "--porcelain"],
        "inspect source checkout",
    )
    if status.strip():
        raise PackageError("refusing to package a dirty source checkout")
    commit_epoch = run_tool(
        ["git", "-C", str(repository_root), "show", "-s", "--format=%ct", "HEAD"],
        "resolve source epoch",
    ).strip()
    if commit_epoch != str(epoch):
        raise PackageError(
            f"source-date-epoch is {epoch}, but source commit timestamp is {commit_epoch}"
        )

    manifest = read_bounded(
        repository_root / "integrations/ort/Cargo.toml", "ORT Cargo manifest"
    ).decode("utf-8")
    required_literals = (
        f'version = "{ADAPTER_VERSION}"',
        f'ort = {{ version = "={ORT_BINDING_VERSION}"',
        'kapsl-backend-abi = "=0.2.1"',
        'kapsl-core = "=0.4.0"',
        'kapsl-engine-api = "=0.3.3"',
        'kapsl-llm = { version = "=0.6.1"',
    )
    missing = [literal for literal in required_literals if literal not in manifest]
    if missing:
        raise PackageError(
            "ORT source manifest does not match packaging constants: "
            + ", ".join(missing)
        )


def json_bytes(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def build_entries(
    *,
    library: bytes,
    runtime_library: bytes,
    kapsl_license: bytes,
    kapsl_notice: bytes,
    ort_license: bytes,
    ort_notices: bytes,
    cargo_notices: bytes,
    source_commit: str,
    source_date_epoch: int,
    cargo_lock_sha256: str,
    rust_toolchain_sha256: str,
    adapter_inspection: Mapping[str, Any],
    runtime_inspection: Mapping[str, Any],
    pack_platform: CpuPlatform = LINUX_X86_64,
) -> dict[str, tuple[bytes, int]]:
    try:
        validate_notice(ort_notices)
    except NoticeFetchError as error:
        raise PackageError(str(error)) from error
    if b"KAPSL ORT ADAPTER RUST DEPENDENCY NOTICES" not in cargo_notices:
        raise PackageError("Rust dependency notices are missing their expected heading")
    binary_sha256 = sha256_bytes(library)
    runtime_sha256 = sha256_bytes(runtime_library)
    if runtime_sha256 != runtime_inspection["sha256"]:
        raise PackageError(
            f"ONNX Runtime library has SHA-256 {runtime_sha256}, "
            f"but the inspected library has {runtime_inspection['sha256']}"
        )
    upstream_sha256 = runtime_inspection.get("upstream_sha256", runtime_sha256)
    if upstream_sha256 != pack_platform.runtime_sha256:
        raise PackageError(
            f"ONNX Runtime library has SHA-256 {upstream_sha256}; "
            f"expected {pack_platform.runtime_sha256}"
        )
    entrypoint = pack_platform.entrypoint
    runtime_name = pack_platform.runtime_library
    if pack_platform.binary_format == "elf":
        platform_build = {
            "maximum_permitted_glibc": ".".join(
                str(component) for component in pack_platform.maximum_glibc
            ),
        }
        closure = "allowlisted host system libraries"
    elif pack_platform.binary_format == "macho":
        platform_build = {
            "maximum_permitted_macos": ".".join(
                str(component) for component in MAX_MACOS_VERSION
            ),
        }
        closure = "macOS system libraries and frameworks"
    else:
        platform_build = {}
        closure = (
            "allowlisted Windows system DLLs and the Microsoft Visual C++ "
            "2015-2022 x64 runtime"
        )
    payload_manifest = {
        "schema_version": SCHEMA_VERSION,
        "backend": "onnx",
        "profile": "cpu",
        "pack_version": ADAPTER_VERSION,
        "runtime_abi": RUNTIME_ABI,
        "adapter_abi": ADAPTER_ABI,
        "platform": pack_platform.name,
        "execution_mode": "native",
        "entrypoint": entrypoint,
        "accelerator_requirements": {
            "execution_providers": ["cpu"],
            "implicit_cpu_fallback": False,
            "kind": "cpu",
        },
        **common_pack_contract(False),
    }
    provenance = {
        "schema_version": 1,
        "source_repository": "https://github.com/kapsl-runtime/kapsl-integrations",
        "source_commit": source_commit,
        "source_date_epoch": source_date_epoch,
        "adapter": {
            "crate": "kapsl-backend-ort",
            "version": ADAPTER_VERSION,
            "backend_abi": RUNTIME_ABI,
            "adapter_abi": ADAPTER_ABI,
        },
        "onnx_runtime": {
            "version": ORT_RUNTIME_VERSION,
            "binding_crate": "ort",
            "binding_version": ORT_BINDING_VERSION,
            "distribution_url": pack_platform.runtime.url,
            "distribution_sha256": pack_platform.runtime.archive_sha256,
            "library": {
                **{
                    key: sorted(value) if isinstance(value, list) else value
                    for key, value in runtime_inspection.items()
                },
                "path": runtime_name,
                "sha256": runtime_sha256,
            },
        },
        "build": {
            "target": pack_platform.target,
            "rust_toolchain": RUST_TOOLCHAIN,
            "cargo_lock_sha256": cargo_lock_sha256,
            "rust_toolchain_sha256": rust_toolchain_sha256,
            **platform_build,
        },
        "entrypoint": {
            **{
                key: sorted(value) if isinstance(value, list) else value
                for key, value in adapter_inspection.items()
            },
            "path": entrypoint,
            "sha256": binary_sha256,
            "dependency_closure": (
                f"pack-local official ONNX Runtime shared library plus {closure}"
            ),
        },
        "notices": {
            "onnx_runtime_third_party_sha256": NOTICE_SHA256,
            "rust_dependencies_sha256": sha256_bytes(cargo_notices),
        },
    }
    return {
        entrypoint: (library, 0o755),
        runtime_name: (runtime_library, 0o755),
        "backend-pack.json": (json_bytes(payload_manifest), 0o644),
        "provenance.json": (json_bytes(provenance), 0o644),
        "licenses/KAPSL-LICENSE": (kapsl_license, 0o644),
        "licenses/KAPSL-NOTICE": (kapsl_notice, 0o644),
        "licenses/ONNX-RUNTIME-LICENSE": (ort_license, 0o644),
        "licenses/ONNX-RUNTIME-THIRD-PARTY-NOTICES": (ort_notices, 0o644),
        "licenses/RUST-DEPENDENCY-NOTICES": (cargo_notices, 0o644),
    }


def manifest_template(
    entries: Mapping[str, tuple[bytes, int]],
    kapsl_version: str,
    pack_platform: CpuPlatform = LINUX_X86_64,
) -> dict[str, Any]:
    required = {pack_platform.entrypoint, pack_platform.runtime_library}
    missing = (required | {"backend-pack.json", PROVENANCE_PATH}) - set(entries)
    if missing:
        raise PackageError(
            "CPU pack is missing required entries: " + ", ".join(sorted(missing))
        )
    files = {
        name: sha256_bytes(payload) for name, (payload, _) in sorted(entries.items())
    }
    licenses = [
        {"name": PurePosixPath(name).name, "path": name}
        for name in sorted(entries)
        if name.startswith("licenses/")
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "backend": "onnx",
        "profile": "cpu",
        "pack_version": ADAPTER_VERSION,
        "runtime_abi": RUNTIME_ABI,
        "adapter_abi": ADAPTER_ABI,
        "compatible_kapsl": f"={kapsl_version}",
        "platform": pack_platform.name,
        "architecture": pack_platform.architecture,
        "accelerator_profile": "cpu",
        "execution_mode": "native",
        "entrypoint": pack_platform.entrypoint,
        "accelerator_requirements": {
            "execution_providers": ["cpu"],
            "implicit_cpu_fallback": False,
            "kind": "cpu",
        },
        **common_pack_contract(False),
        "installed_bytes": sum(len(payload) for payload, _ in entries.values()),
        "memory": {
            "host_bytes": 64 * 1024 * 1024,
            "accelerator_bytes": 0,
            "workspace_weight_ppm": 250_000,
            "minimum_workspace_bytes": 256 * 1024 * 1024,
            "per_run": True,
        },
        "installer": {"kind": "extract"},
        "files": files,
        "licenses": licenses,
        "priority": 200,
    }


def write_archive(
    path: Path, entries: Mapping[str, tuple[bytes, int]], source_date_epoch: int
) -> None:
    directories = sorted(
        {
            str(parent)
            for name in entries
            for parent in PurePosixPath(name).parents
            if str(parent) != "."
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    temporary_path = Path(temporary)
    try:
        with (
            temporary_path.open("wb") as output,
            gzip.GzipFile(
                filename="",
                mode="wb",
                compresslevel=9,
                fileobj=output,
                mtime=source_date_epoch,
            ) as compressed,
            tarfile.open(
                fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT
            ) as archive,
        ):
            for directory in directories:
                info = tarfile.TarInfo(directory)
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                info.uid = 0
                info.gid = 0
                info.uname = "root"
                info.gname = "root"
                info.mtime = source_date_epoch
                archive.addfile(info)
            for name, (payload, mode) in sorted(entries.items()):
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                info.mode = mode
                info.uid = 0
                info.gid = 0
                info.uname = "root"
                info.gname = "root"
                info.mtime = source_date_epoch
                archive.addfile(info, io.BytesIO(payload))
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def validate_archive(
    archive_path: Path,
    entries: Mapping[str, tuple[bytes, int]],
    template: Mapping[str, Any],
    source_date_epoch: int,
) -> None:
    expected_files = set(entries)
    observed_files: set[str] = set()
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            for member in archive.getmembers():
                path = PurePosixPath(member.name)
                if path.is_absolute() or any(
                    part in ("", ".", "..") for part in path.parts
                ):
                    raise PackageError(f"archive contains unsafe path {member.name}")
                if (
                    member.uid != 0
                    or member.gid != 0
                    or member.mtime != source_date_epoch
                ):
                    raise PackageError(
                        f"archive metadata is not reproducible: {member.name}"
                    )
                if member.isdir():
                    if member.mode != 0o755:
                        raise PackageError(
                            f"archive directory mode is invalid: {member.name}"
                        )
                    continue
                if not member.isfile() or member.issym() or member.islnk():
                    raise PackageError(
                        f"archive member is not a regular file: {member.name}"
                    )
                if member.name not in entries or member.name in observed_files:
                    raise PackageError(
                        f"archive has unexpected or duplicate file: {member.name}"
                    )
                stream = archive.extractfile(member)
                if stream is None:
                    raise PackageError(f"archive file cannot be read: {member.name}")
                payload = stream.read()
                expected_payload, expected_mode = entries[member.name]
                if payload != expected_payload or member.mode != expected_mode:
                    raise PackageError(
                        f"archive file differs from signed input: {member.name}"
                    )
                observed_files.add(member.name)
    except (OSError, tarfile.TarError) as error:
        raise PackageError(f"inspect archive {archive_path}: {error}") from error
    if observed_files != expected_files:
        raise PackageError(
            "archive is missing files: "
            + ", ".join(sorted(expected_files - observed_files))
        )
    payload = json.loads(entries["backend-pack.json"][0])
    for field in PACK_CONTRACT_FIELDS:
        if payload.get(field) != template.get(field):
            raise PackageError(f"payload/template mismatch for {field}")
    if template.get("files") != {
        name: sha256_bytes(value) for name, (value, _) in sorted(entries.items())
    }:
        raise PackageError("manifest installed-file hashes do not match archive inputs")


def signing_public_key(signing_key: Path) -> str:
    output = run_tool_bytes(
        ["openssl", "pkey", "-in", str(signing_key), "-pubout", "-outform", "DER"],
        "derive signing public key",
    )
    if len(output) != 44:
        raise PackageError("artifact signing key is not an Ed25519 private key")
    return base64.b64encode(output[-32:]).decode("ascii")


def run_tool_bytes(arguments: Sequence[str], label: str) -> bytes:
    try:
        completed = subprocess.run(list(arguments), check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", b"")
        raise PackageError(f"{label}: {error}: {detail!r}") from error
    return completed.stdout


def sign_artifact(signing_key: Path, expected_public_key: str, digest: str) -> str:
    if not signing_key.is_file():
        raise PackageError(f"artifact signing key is not a file: {signing_key}")
    normalized_expected = expected_public_key.removeprefix("ed25519:")
    try:
        expected_bytes = base64.b64decode(normalized_expected, validate=True)
    except ValueError as error:
        raise PackageError(
            f"expected Ed25519 public key is invalid: {error}"
        ) from error
    if len(expected_bytes) != 32:
        raise PackageError("expected Ed25519 public key must contain 32 bytes")
    actual_public_key = signing_public_key(signing_key)
    if actual_public_key != base64.b64encode(expected_bytes).decode("ascii"):
        raise PackageError(
            "artifact signing key does not match the expected public key"
        )

    message = ARTIFACT_DOMAIN + f"sha256:{digest}".encode("ascii")
    # A closed file in a private directory: Windows cannot reopen an open temporary.
    with tempfile.TemporaryDirectory(prefix="kapsl-ort-sign-") as directory:
        source = Path(directory) / "message"
        source.write_bytes(message)
        signature = run_tool_bytes(
            [
                "openssl",
                "pkeyutl",
                "-sign",
                "-rawin",
                "-inkey",
                str(signing_key),
                "-in",
                str(source),
            ],
            "sign artifact digest",
        )
    if len(signature) != 64:
        raise PackageError(
            f"OpenSSL emitted a {len(signature)} byte signature; expected 64"
        )
    return "ed25519:" + base64.b64encode(signature).decode("ascii")


def create_pack(
    *,
    library_path: Path,
    runtime_library_path: Path,
    output_dir: Path,
    kapsl_version: str,
    source_commit: str,
    source_date_epoch: int,
    cargo_lock_path: Path,
    rust_toolchain_path: Path,
    kapsl_license_path: Path,
    kapsl_notice_path: Path,
    ort_license_path: Path,
    ort_notices_path: Path,
    cargo_notices_path: Path,
    adapter_inspection: Mapping[str, Any],
    runtime_inspection: Mapping[str, Any],
    signing_key: Path | None = None,
    expected_public_key: str | None = None,
    pack_platform: CpuPlatform = LINUX_X86_64,
) -> dict[str, Path]:
    if not RUNTIME_VERSION.fullmatch(kapsl_version):
        raise PackageError("kapsl-version must be an exact semantic version")
    if not HEX_COMMIT.fullmatch(source_commit):
        raise PackageError("source-commit must be a lowercase 40-character commit")
    if source_date_epoch <= 0 or source_date_epoch > 0xFFFF_FFFF:
        raise PackageError("source-date-epoch must fit the gzip timestamp field")

    entries = build_entries(
        library=read_bounded(library_path, "ORT adapter library"),
        runtime_library=read_bounded(runtime_library_path, "ONNX Runtime library"),
        kapsl_license=read_bounded(kapsl_license_path, "Kapsl license"),
        kapsl_notice=read_bounded(kapsl_notice_path, "Kapsl notice"),
        ort_license=read_bounded(ort_license_path, "ONNX Runtime license"),
        ort_notices=read_bounded(ort_notices_path, "ONNX Runtime notices"),
        cargo_notices=read_bounded(cargo_notices_path, "Rust dependency notices"),
        source_commit=source_commit,
        source_date_epoch=source_date_epoch,
        cargo_lock_sha256=sha256_file(cargo_lock_path),
        rust_toolchain_sha256=sha256_file(rust_toolchain_path),
        adapter_inspection=adapter_inspection,
        runtime_inspection=runtime_inspection,
        pack_platform=pack_platform,
    )
    template = manifest_template(entries, kapsl_version, pack_platform)
    filename = f"kapsl-backend-onnx-cpu-{kapsl_version}-{pack_platform.name}.tar.gz"
    archive_path = output_dir / filename
    template_path = output_dir / f"{filename}.manifest.json"
    checksum_path = output_dir / f"{filename}.sha256"
    signature_path = output_dir / f"{filename}.sig"
    write_archive(archive_path, entries, source_date_epoch)
    validate_archive(archive_path, entries, template, source_date_epoch)
    atomic_write(template_path, json_bytes(template))
    digest = sha256_file(archive_path)
    atomic_write(checksum_path, f"{digest}  {filename}\n".encode("ascii"))
    result = {
        "archive": archive_path,
        "manifest": template_path,
        "checksum": checksum_path,
    }
    if signing_key is not None:
        if expected_public_key is None:
            raise PackageError("expected-public-key is required with signing-key")
        signature = sign_artifact(signing_key, expected_public_key, digest)
        atomic_write(signature_path, f"{signature}\n".encode("ascii"))
        result["signature"] = signature_path
    elif signature_path.exists():
        signature_path.unlink()
    return result


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--library", type=Path, required=True)
    result.add_argument("--runtime-library", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--kapsl-version", required=True)
    result.add_argument("--source-commit", required=True)
    result.add_argument("--source-date-epoch", type=int, required=True)
    result.add_argument("--repository-root", type=Path, required=True)
    result.add_argument("--cargo-notices", type=Path, required=True)
    result.add_argument("--ort-notices", type=Path, required=True)
    result.add_argument("--signing-key", type=Path)
    result.add_argument("--expected-public-key")
    result.add_argument(
        "--platform",
        choices=tuple(CPU_PLATFORMS),
        help="pack platform; it must be this host's platform (default: detect)",
    )
    result.add_argument(
        "--macos-signing-hook",
        type=Path,
        help="executable that re-signs the staged macOS dylibs before archiving",
    )
    return result


def host_platform() -> CpuPlatform:
    system, machine = platform.system(), platform.machine()
    for candidate in CPU_PLATFORMS.values():
        if candidate.host_system == system and machine in candidate.host_machines:
            return candidate
    raise PackageError(
        "ORT CPU packs are built natively on "
        + ", ".join(CPU_PLATFORMS)
        + f"; this host is {system} {machine}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        pack_platform = host_platform()
        if args.platform is not None and args.platform != pack_platform.name:
            raise PackageError(
                f"the {args.platform} ORT CPU pack must be built on a native "
                f"{args.platform} host, not {pack_platform.name}"
            )
        source_commit = args.source_commit.lower()
        repository_root = args.repository_root.resolve()
        validate_source_contract(repository_root, source_commit, args.source_date_epoch)
        library_path = args.library.resolve()
        runtime_library_path = args.runtime_library.resolve()
        adapter_inspection = inspect_adapter(library_path, pack_platform)
        runtime_inspection = inspect_runtime(runtime_library_path, pack_platform)
        with contextlib.ExitStack() as stack:
            if args.macos_signing_hook is not None:
                if pack_platform.binary_format != "macho":
                    raise PackageError(
                        "--macos-signing-hook applies to macOS packs only"
                    )
                staging = Path(
                    stack.enter_context(
                        tempfile.TemporaryDirectory(prefix="kapsl-ort-macos-signing-")
                    )
                )
                (
                    library_path,
                    runtime_library_path,
                    adapter_inspection,
                    runtime_inspection,
                ) = apply_macos_signing_hook(
                    args.macos_signing_hook.resolve(),
                    staging,
                    library_path,
                    runtime_library_path,
                    adapter_inspection,
                    runtime_inspection,
                    pack_platform,
                )
            paths = create_pack(
                library_path=library_path,
                runtime_library_path=runtime_library_path,
                output_dir=args.output_dir.resolve(),
                kapsl_version=args.kapsl_version,
                source_commit=source_commit,
                source_date_epoch=args.source_date_epoch,
                cargo_lock_path=repository_root / "Cargo.lock",
                rust_toolchain_path=repository_root / "rust-toolchain.toml",
                kapsl_license_path=repository_root / "LICENSE",
                kapsl_notice_path=repository_root / "NOTICE",
                ort_license_path=repository_root
                / "integrations/ort/third_party/ONNX-RUNTIME-LICENSE",
                ort_notices_path=args.ort_notices.resolve(),
                cargo_notices_path=args.cargo_notices.resolve(),
                adapter_inspection=adapter_inspection,
                runtime_inspection=runtime_inspection,
                signing_key=args.signing_key.resolve() if args.signing_key else None,
                expected_public_key=args.expected_public_key,
                pack_platform=pack_platform,
            )
        for path in paths.values():
            print(path)
        return 0
    except PackageError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

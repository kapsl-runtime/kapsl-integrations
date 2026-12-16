#!/usr/bin/env python3
"""Load an extracted ORT CPU pack the way the Kapsl pack host does, then check that
the ONNX Runtime the adapter pulled in is the pack's own copy, at the pinned version.

CI smoke test for each native platform; it loads libraries but runs no inference.
On Windows the adapter is loaded with LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, the flags the engine uses for pack entrypoints.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from fetch_ort_notices import ORT_RUNTIME_VERSION
from package_cpu import CPU_PLATFORMS, CpuPlatform, PackageError, host_platform

LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR = 0x00000100
LOAD_LIBRARY_SEARCH_DEFAULT_DIRS = 0x00001000


class LoadCheckError(RuntimeError):
    """The pack did not load, or loaded a runtime from outside the pack."""


class OrtApiBase(ctypes.Structure):
    _fields_ = [
        ("GetApi", ctypes.c_void_p),
        ("GetVersionString", ctypes.CFUNCTYPE(ctypes.c_char_p)),
    ]


def loaded_runtime_path(pack_platform: CpuPlatform) -> Path:
    """Path of the ONNX Runtime library this process has loaded."""
    name = pack_platform.runtime_library
    if pack_platform.binary_format == "pe":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
        kernel32.GetModuleHandleW.restype = ctypes.c_void_p
        kernel32.GetModuleFileNameW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_uint32,
        ]
        kernel32.GetModuleFileNameW.restype = ctypes.c_uint32
        handle = kernel32.GetModuleHandleW(name)
        if not handle:
            raise LoadCheckError(f"{name} is not loaded")
        buffer = ctypes.create_unicode_buffer(32_768)
        if not kernel32.GetModuleFileNameW(handle, buffer, len(buffer)):
            raise LoadCheckError(f"cannot resolve the path of {name}")
        return Path(buffer.value)
    if pack_platform.binary_format == "macho":
        process = ctypes.CDLL(None)
        process._dyld_image_count.restype = ctypes.c_uint32
        process._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        process._dyld_get_image_name.restype = ctypes.c_char_p
        images = [
            os.fsdecode(process._dyld_get_image_name(index))
            for index in range(process._dyld_image_count())
        ]
    else:
        maps = Path("/proc/self/maps").read_text(encoding="utf-8")
        images = [line.split()[-1] for line in maps.splitlines() if "/" in line]
    matches = sorted({image for image in images if Path(image).name == name})
    if len(matches) != 1:
        raise LoadCheckError(f"expected one loaded {name}, found {matches}")
    return Path(matches[0])


def check_pack(pack_dir: Path, pack_platform: CpuPlatform) -> str:
    manifest = json.loads((pack_dir / "backend-pack.json").read_text(encoding="utf-8"))
    if manifest.get("platform") != pack_platform.name:
        raise LoadCheckError(f"pack platform is {manifest.get('platform')!r}")
    if manifest.get("entrypoint") != pack_platform.entrypoint:
        raise LoadCheckError(f"pack entrypoint is {manifest.get('entrypoint')!r}")
    entrypoint = (pack_dir / pack_platform.entrypoint).resolve()
    runtime = (pack_dir / pack_platform.runtime_library).resolve()
    if pack_platform.binary_format == "pe":
        adapter = ctypes.CDLL(
            str(entrypoint),
            winmode=LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        )
    else:
        adapter = ctypes.CDLL(str(entrypoint), mode=os.RTLD_NOW | os.RTLD_LOCAL)
    getattr(adapter, "kapsl_backend_v1")

    loaded = loaded_runtime_path(pack_platform).resolve()
    if os.path.normcase(str(loaded)) != os.path.normcase(str(runtime)):
        raise LoadCheckError(f"the adapter loaded {loaded}, not the pack's {runtime}")
    # Opening the loaded file again returns the same module handle.
    library = ctypes.CDLL(str(runtime))
    library.OrtGetApiBase.restype = ctypes.POINTER(OrtApiBase)
    version = library.OrtGetApiBase().contents.GetVersionString().decode("ascii")
    if version != ORT_RUNTIME_VERSION:
        raise LoadCheckError(
            f"loaded ONNX Runtime {version}; expected {ORT_RUNTIME_VERSION}"
        )
    return f"{entrypoint} loaded ONNX Runtime {version} from {loaded}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--platform", choices=tuple(CPU_PLATFORMS))
    args = parser.parse_args(argv)
    try:
        pack_platform = host_platform()
        if args.platform is not None and args.platform != pack_platform.name:
            raise LoadCheckError(f"this host cannot load {args.platform} packs")
        print(check_pack(args.pack_dir.resolve(), pack_platform))
        return 0
    except (OSError, AttributeError, LoadCheckError, PackageError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

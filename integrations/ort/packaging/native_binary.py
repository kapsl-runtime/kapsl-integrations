"""Read the load contract of Mach-O and PE shared libraries without host tools.

ELF libraries are inspected with binutils on their Linux build host. The Mach-O and
PE readers here are bounded, read-only parsers of the fields pack validation needs:
CPU type, install name, dependencies, run paths, deployment target and code
signature presence for Mach-O; machine, import, delay-import and export tables for
PE. They never load or execute the inspected file, so they also run in unit tests on
any host.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

MAX_LIBRARY_BYTES = 1024 * 1024 * 1024
MAX_LOAD_COMMAND_BYTES = 16 * 1024 * 1024
MAX_TABLE_ENTRIES = 65_536
MAX_NAME_BYTES = 4096

MH_MAGIC_64 = 0xFEEDFACF
FAT_MAGICS = (0xCAFEBABE, 0xCAFEBABF)
MH_DYLIB = 6
CPU_TYPE_X86_64 = 0x01000007
CPU_TYPE_ARM64 = 0x0100000C
LC_REQ_DYLD = 0x80000000
LC_LOAD_DYLIB = 0xC
LC_ID_DYLIB = 0xD
LC_LOAD_WEAK_DYLIB = 0x18 | LC_REQ_DYLD
LC_RPATH = 0x1C | LC_REQ_DYLD
LC_CODE_SIGNATURE = 0x1D
LC_REEXPORT_DYLIB = 0x1F | LC_REQ_DYLD
LC_LAZY_LOAD_DYLIB = 0x20
LC_LOAD_UPWARD_DYLIB = 0x23 | LC_REQ_DYLD
LC_VERSION_MIN_MACOSX = 0x24
LC_BUILD_VERSION = 0x32
PLATFORM_MACOS = 1
DEPENDENCY_COMMANDS = frozenset(
    {
        LC_LOAD_DYLIB,
        LC_LOAD_WEAK_DYLIB,
        LC_REEXPORT_DYLIB,
        LC_LAZY_LOAD_DYLIB,
        LC_LOAD_UPWARD_DYLIB,
    }
)

IMAGE_FILE_MACHINE_AMD64 = 0x8664
IMAGE_FILE_MACHINE_ARM64 = 0xAA64
IMAGE_FILE_DLL = 0x2000
PE32_PLUS_MAGIC = 0x20B
EXPORT_DIRECTORY = 0
IMPORT_DIRECTORY = 1
DELAY_IMPORT_DIRECTORY = 13


class BinaryFormatError(ValueError):
    """The file is not a well-formed shared library of the expected format."""


@dataclass(frozen=True)
class MachOLibrary:
    cpu_type: int
    install_name: str | None
    dependencies: tuple[str, ...]
    rpaths: tuple[str, ...]
    minimum_macos: str | None
    code_signed: bool


@dataclass(frozen=True)
class PeLibrary:
    machine: int
    imports: tuple[str, ...]
    delay_imports: tuple[str, ...]
    exports: tuple[str, ...]


def _read_bounded(path: Path) -> bytes:
    try:
        size = path.stat().st_size
        if size <= 0 or size > MAX_LIBRARY_BYTES:
            raise BinaryFormatError(
                f"library must contain 1..{MAX_LIBRARY_BYTES} bytes: {path}"
            )
        return path.read_bytes()
    except OSError as error:
        raise BinaryFormatError(f"read {path}: {error}") from error


def _c_string(payload: bytes, offset: int, label: str) -> str:
    if offset < 0 or offset >= len(payload):
        raise BinaryFormatError(f"{label} points outside the file")
    end = payload.find(b"\0", offset, offset + MAX_NAME_BYTES + 1)
    if end < 0:
        raise BinaryFormatError(f"{label} is not a bounded NUL-terminated string")
    value = payload[offset:end]
    if not value:
        raise BinaryFormatError(f"{label} is empty")
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError as error:
        raise BinaryFormatError(f"{label} is not UTF-8") from error


def _macho_version(packed: int) -> str:
    major, minor, patch = packed >> 16, (packed >> 8) & 0xFF, packed & 0xFF
    return f"{major}.{minor}" if patch == 0 else f"{major}.{minor}.{patch}"


def _macho_command_string(command: bytes, label: str) -> str:
    if len(command) < 12:
        raise BinaryFormatError(f"{label} load command is truncated")
    offset = struct.unpack_from("<I", command, 8)[0]
    if offset < 12:
        raise BinaryFormatError(f"{label} string offset overlaps its header")
    return _c_string(command, offset, label)


def read_macho(path: Path) -> MachOLibrary:
    """Return the load contract of a thin, little-endian 64-bit Mach-O dylib."""
    try:
        with path.open("rb") as stream:
            header = stream.read(32)
            if len(header) < 32:
                raise BinaryFormatError("Mach-O header is truncated")
            if struct.unpack_from(">I", header)[0] in FAT_MAGICS:
                raise BinaryFormatError(
                    "universal Mach-O files are not accepted; packs ship one architecture"
                )
            if struct.unpack_from("<I", header)[0] != MH_MAGIC_64:
                raise BinaryFormatError("not a little-endian 64-bit Mach-O file")
            cpu_type, _, file_type, count, size, _, _ = struct.unpack_from(
                "<IIIIIII", header, 4
            )
            if file_type != MH_DYLIB:
                raise BinaryFormatError(f"Mach-O file type {file_type} is not a dylib")
            if size > MAX_LOAD_COMMAND_BYTES or count > MAX_TABLE_ENTRIES:
                raise BinaryFormatError("Mach-O load commands are implausibly large")
            commands = stream.read(size)
    except OSError as error:
        raise BinaryFormatError(f"read {path}: {error}") from error
    if len(commands) != size:
        raise BinaryFormatError("Mach-O load commands are truncated")

    install_name: str | None = None
    dependencies: list[str] = []
    rpaths: list[str] = []
    minimum_macos: str | None = None
    legacy_minimum: str | None = None
    code_signed = False
    offset = 0
    for _ in range(count):
        if offset + 8 > size:
            raise BinaryFormatError("Mach-O load command table is truncated")
        command_id, command_size = struct.unpack_from("<II", commands, offset)
        if command_size < 8 or command_size % 8 or offset + command_size > size:
            raise BinaryFormatError(f"Mach-O load command {command_id:#x} is malformed")
        command = commands[offset : offset + command_size]
        if command_id == LC_ID_DYLIB:
            if install_name is not None:
                raise BinaryFormatError("Mach-O dylib declares two install names")
            install_name = _macho_command_string(command, "LC_ID_DYLIB")
        elif command_id in DEPENDENCY_COMMANDS:
            dependencies.append(_macho_command_string(command, "dylib dependency"))
        elif command_id == LC_RPATH:
            rpaths.append(_macho_command_string(command, "LC_RPATH"))
        elif command_id == LC_BUILD_VERSION:
            if command_size < 24:
                raise BinaryFormatError("LC_BUILD_VERSION is truncated")
            platform_id, minimum = struct.unpack_from("<II", command, 8)
            if platform_id == PLATFORM_MACOS:
                minimum_macos = _macho_version(minimum)
        elif command_id == LC_VERSION_MIN_MACOSX:
            if command_size < 16:
                raise BinaryFormatError("LC_VERSION_MIN_MACOSX is truncated")
            legacy_minimum = _macho_version(struct.unpack_from("<I", command, 8)[0])
        elif command_id == LC_CODE_SIGNATURE:
            code_signed = True
        offset += command_size
    return MachOLibrary(
        cpu_type=cpu_type,
        install_name=install_name,
        dependencies=tuple(dependencies),
        rpaths=tuple(rpaths),
        minimum_macos=minimum_macos or legacy_minimum,
        code_signed=code_signed,
    )


class _PeImage:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        if len(payload) < 64 or payload[:2] != b"MZ":
            raise BinaryFormatError("not a PE file (missing MZ header)")
        pe_offset = struct.unpack_from("<I", payload, 0x3C)[0]
        if payload[pe_offset : pe_offset + 4] != b"PE\0\0":
            raise BinaryFormatError("not a PE file (missing PE signature)")
        coff = pe_offset + 4
        if coff + 20 > len(payload):
            raise BinaryFormatError("PE COFF header is truncated")
        (
            self.machine,
            section_count,
            _,
            _,
            _,
            optional_size,
            self.characteristics,
        ) = struct.unpack_from("<HHIIIHH", payload, coff)
        optional = coff + 20
        if optional_size < 112 or optional + optional_size > len(payload):
            raise BinaryFormatError("PE optional header is truncated")
        if struct.unpack_from("<H", payload, optional)[0] != PE32_PLUS_MAGIC:
            raise BinaryFormatError("only 64-bit (PE32+) images are accepted")
        self.image_base = struct.unpack_from("<Q", payload, optional + 24)[0]
        self.header_size = struct.unpack_from("<I", payload, optional + 60)[0]
        directory_count = struct.unpack_from("<I", payload, optional + 108)[0]
        self.directories: list[tuple[int, int]] = []
        for index in range(min(directory_count, 16)):
            start = optional + 112 + 8 * index
            if start + 8 > optional + optional_size:
                break
            self.directories.append(struct.unpack_from("<II", payload, start))
        self.sections: list[tuple[int, int, int, int]] = []
        table = optional + optional_size
        if section_count > 96 or table + 40 * section_count > len(payload):
            raise BinaryFormatError("PE section table is truncated")
        for index in range(section_count):
            start = table + 40 * index
            virtual_size, address, raw_size, raw_pointer = struct.unpack_from(
                "<IIII", payload, start + 8
            )
            self.sections.append(
                (address, max(virtual_size, raw_size), raw_pointer, raw_size)
            )

    def directory(self, index: int) -> tuple[int, int]:
        if index >= len(self.directories):
            return (0, 0)
        return self.directories[index]

    def offset(self, rva: int, length: int, label: str) -> int:
        if rva < self.header_size and rva + length <= self.header_size:
            return rva
        for address, span, raw_pointer, raw_size in self.sections:
            if address <= rva and rva + length <= address + span:
                delta = rva - address
                if delta + length > raw_size:
                    raise BinaryFormatError(
                        f"{label} lies in uninitialized section data"
                    )
                result = raw_pointer + delta
                if result + length > len(self.payload):
                    raise BinaryFormatError(f"{label} points outside the file")
                return result
        raise BinaryFormatError(f"{label} RVA {rva:#x} is not mapped by any section")

    def u32(self, rva: int, label: str) -> int:
        return struct.unpack_from("<I", self.payload, self.offset(rva, 4, label))[0]

    def name(self, rva: int, label: str) -> str:
        return _c_string(self.payload, self.offset(rva, 1, label), label)

    def imports(self) -> list[str]:
        rva, size = self.directory(IMPORT_DIRECTORY)
        if rva == 0 or size == 0:
            return []
        result = []
        for index in range(MAX_TABLE_ENTRIES):
            start = self.offset(rva + 20 * index, 20, "import descriptor")
            entry = struct.unpack_from("<IIIII", self.payload, start)
            if not any(entry):
                return result
            result.append(self.name(entry[3], "imported DLL name"))
        raise BinaryFormatError("PE import table has no terminator")

    def delay_imports(self) -> list[str]:
        rva, size = self.directory(DELAY_IMPORT_DIRECTORY)
        if rva == 0 or size == 0:
            return []
        result = []
        for index in range(MAX_TABLE_ENTRIES):
            start = self.offset(rva + 32 * index, 32, "delay-import descriptor")
            attributes, name = struct.unpack_from("<II", self.payload, start)
            if name == 0:
                return result
            if not attributes & 1:
                # Version 1 descriptors hold virtual addresses instead of RVAs.
                name -= self.image_base
            result.append(self.name(name, "delay-imported DLL name"))
        raise BinaryFormatError("PE delay-import table has no terminator")

    def exports(self) -> list[str]:
        rva, size = self.directory(EXPORT_DIRECTORY)
        if rva == 0 or size == 0:
            return []
        start = self.offset(rva, 40, "export directory")
        name_count, _, names = struct.unpack_from("<III", self.payload, start + 24)
        if name_count > MAX_TABLE_ENTRIES * 16:
            raise BinaryFormatError("PE export table is implausibly large")
        return [
            self.name(self.u32(names + 4 * index, "export name"), "export name")
            for index in range(name_count)
        ]


def read_pe(path: Path) -> PeLibrary:
    """Return the machine, imports and exports of a 64-bit PE DLL."""
    try:
        image = _PeImage(_read_bounded(path))
        if not image.characteristics & IMAGE_FILE_DLL:
            raise BinaryFormatError("PE image is not a DLL")
        return PeLibrary(
            machine=image.machine,
            imports=tuple(image.imports()),
            delay_imports=tuple(image.delay_imports()),
            exports=tuple(image.exports()),
        )
    except struct.error as error:
        raise BinaryFormatError(f"PE structure is truncated: {error}") from error

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from jsonschema import Draft202012Validator

from contract.tools.check_pack_manifest import check_pack

PACKAGING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGING_ROOT))

import fetch_ort_gpu_runtime  # noqa: E402
import fetch_ort_notices  # noqa: E402
import fetch_ort_runtime  # noqa: E402
import fetch_tensorrt_runtime  # noqa: E402
import generate_cargo_notices  # noqa: E402
import ort_mirror  # noqa: E402
import package_accelerator  # noqa: E402
import package_cpu  # noqa: E402
import release as release_packaging  # noqa: E402


def fixture_archive(members: dict[str, bytes]) -> bytes:
    output = io.BytesIO()
    with (
        gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=1) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as archive,
    ):
        for name, payload in sorted(members.items()):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return output.getvalue()


def contract_manifest(profile: str) -> dict:
    entries = {
        package_cpu.ENTRYPOINT: (b"adapter", 0o755),
        "backend-pack.json": (b"{}", 0o644),
        package_cpu.PROVENANCE_PATH: (b"{}", 0o644),
        "licenses/LICENSE": (b"license", 0o644),
    }
    if profile == "cpu":
        return package_cpu.manifest_template(entries, kapsl_version="0.3.3")
    accelerator_entries = {
        name: package_accelerator.PackEntry.from_bytes(data, mode)
        for name, (data, mode) in entries.items()
    }
    return package_accelerator.manifest_template(
        package_accelerator.PROFILES[profile], accelerator_entries, "0.3.3"
    )


class PackSettingsTests(unittest.TestCase):
    def test_published_settings_schema(self) -> None:
        fixture = PACKAGING_ROOT.parent / "tests/fixtures/pack-settings.json"
        cases = json.loads(fixture.read_text(encoding="utf-8"))
        for profile in ("cpu", "cuda12", "tensorrt10"):
            with self.subTest(profile=profile):
                manifest = contract_manifest(profile)
                schema = manifest.get("settings_schema")
                assert isinstance(schema, dict), f"{profile} needs a settings_schema"
                Draft202012Validator.check_schema(schema)
                validator = Draft202012Validator(schema)
                for settings in cases["valid"] + cases["valid_by_profile"][profile]:
                    with self.subTest(valid=settings):
                        validator.validate(settings)
                for settings in cases["invalid"]:
                    with self.subTest(invalid=settings):
                        self.assertFalse(validator.is_valid(settings))


class GpuRuntimeFetchTests(unittest.TestCase):
    def test_extracts_only_exact_pinned_runtime_files(self) -> None:
        members = {
            "fixture/core.so": b"core",
            "fixture/cuda.so": b"cuda",
        }
        archive = fixture_archive(members)
        files = {
            "core.so": fetch_ort_gpu_runtime.RuntimeFile(
                "fixture/core.so", hashlib.sha256(b"core").hexdigest(), 4
            ),
            "cuda.so": fetch_ort_gpu_runtime.RuntimeFile(
                "fixture/cuda.so", hashlib.sha256(b"cuda").hexdigest(), 4
            ),
        }
        with (
            mock.patch.object(
                fetch_ort_gpu_runtime,
                "GPU_RUNTIME_ARCHIVE_BYTES",
                len(archive),
            ),
            mock.patch.object(
                fetch_ort_gpu_runtime,
                "GPU_RUNTIME_ARCHIVE_SHA256",
                hashlib.sha256(archive).hexdigest(),
            ),
            mock.patch.object(fetch_ort_gpu_runtime, "GPU_RUNTIME_FILES", files),
        ):
            self.assertEqual(
                fetch_ort_gpu_runtime.extract_runtime(archive),
                {"core.so": b"core", "cuda.so": b"cuda"},
            )

    def test_rejects_unpinned_archive(self) -> None:
        with self.assertRaises(fetch_ort_gpu_runtime.GpuRuntimeFetchError):
            fetch_ort_gpu_runtime.validate_archive(b"not-the-release")


class TensorRtRuntimeFetchTests(unittest.TestCase):
    def test_authenticates_and_extracts_only_pinned_zip_members(self) -> None:
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
            output.writestr("runtime/libnvinfer.so.10", b"runtime")
            output.writestr("runtime/windows-only.so", b"windows")
        payload = archive.getvalue()
        source = fetch_tensorrt_runtime.MemoryRangeSource(payload)
        expected = fetch_tensorrt_runtime.RuntimeFile(
            member="runtime/libnvinfer.so.10",
            output_name="libnvinfer.so.10",
            sha256=hashlib.sha256(b"runtime").hexdigest(),
            size=len(b"runtime"),
            kind="runtime",
        )

        fetch_tensorrt_runtime.verify_distribution(
            source, hashlib.sha256(payload).hexdigest()
        )
        members = fetch_tensorrt_runtime.parse_central_directory(source)
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / expected.output_name
            fetch_tensorrt_runtime.extract_member(
                source, members[expected.member], expected, destination
            )
            self.assertEqual(destination.read_bytes(), b"runtime")
            self.assertEqual(destination.stat().st_mode & 0o777, 0o700)

    def test_rejects_a_distribution_digest_mismatch(self) -> None:
        source = fetch_tensorrt_runtime.MemoryRangeSource(b"not-the-wheel")
        with self.assertRaises(fetch_tensorrt_runtime.TensorRtFetchError):
            fetch_tensorrt_runtime.verify_distribution(source, "0" * 64)

    def test_resolves_zip64_local_offsets(self) -> None:
        extra = struct.pack("<HHQ", 0x0001, 8, 3_103_274_258)
        self.assertEqual(
            fetch_tensorrt_runtime.resolve_zip64_fields(
                name="LICENSE.txt",
                size=46_961,
                compressed_size=14_720,
                local_header_offset=0xFFFF_FFFF,
                disk=0,
                extra=extra,
            ),
            (46_961, 14_720, 3_103_274_258, 0),
        )


class AcceleratorPackagingTests(unittest.TestCase):
    @staticmethod
    def candidate(
        name: str, origin: str = "fixture"
    ) -> package_accelerator.CandidateLibrary:
        return package_accelerator.CandidateLibrary(
            Path("/fixture") / name,
            origin,
            hashlib.sha256(name.encode()).hexdigest(),
        )

    def test_dependency_closure_keeps_pack_libraries_and_host_driver_external(
        self,
    ) -> None:
        profile = package_accelerator.PROFILES["cuda12"]
        core, shared, cuda = profile.ort_libraries
        names = {
            package_accelerator.ENTRYPOINT,
            core,
            shared,
            cuda,
            "libcublas.so.12",
            "libcudnn.so.9",
            "libz.so.1",
        }
        candidates = {name: self.candidate(name) for name in names}
        dependencies = {
            package_accelerator.ENTRYPOINT: ["libc.so.6"],
            cuda: [
                shared,
                "libcublas.so.12",
                "libcudnn.so.9",
                "libcuda.so.1",
                "libc.so.6",
            ],
            "libcublas.so.12": ["libc.so.6"],
            "libcudnn.so.9": ["libz.so.1", "libc.so.6"],
            "libz.so.1": ["libc.so.6"],
            core: ["libc.so.6"],
            shared: ["libc.so.6"],
        }

        selected = package_accelerator.resolve_dependency_closure(
            candidates,
            package_accelerator.root_library_names(profile, candidates),
            lambda candidate: dependencies[candidate.path.name],
        )

        self.assertEqual(selected, names)
        self.assertNotIn("libcuda.so.1", selected)

    def test_dependency_closure_rejects_missing_user_space_library(self) -> None:
        candidate = self.candidate("provider.so")
        with self.assertRaisesRegex(package_accelerator.PackageError, "libmissing"):
            package_accelerator.resolve_dependency_closure(
                {"provider.so": candidate},
                {"provider.so"},
                lambda _: ["libmissing.so.1"],
            )

    def test_staging_is_owner_only_while_archive_mode_remains_executable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "provider.so"
            source.write_bytes(b"provider")
            candidate = package_accelerator.CandidateLibrary(
                source,
                "fixture",
                hashlib.sha256(source.read_bytes()).hexdigest(),
            )

            with mock.patch.object(package_accelerator, "run_tool"):
                staged = package_accelerator.stage_and_normalize(
                    {source.name: candidate},
                    {source.name},
                    root / "staged",
                )

            target = staged[source.name]
            self.assertEqual(target.stat().st_mode & 0o777, 0o700)
            self.assertEqual(
                package_accelerator.PackEntry.from_path(target).mode,
                0o755,
            )

    def test_release_staging_can_consume_scratch_input(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "provider.so"
            source.write_bytes(b"provider")
            candidate = package_accelerator.CandidateLibrary(
                source,
                "fixture",
                hashlib.sha256(source.read_bytes()).hexdigest(),
            )

            with mock.patch.object(package_accelerator, "run_tool"):
                staged = package_accelerator.stage_and_normalize(
                    {source.name: candidate},
                    {source.name},
                    root / "staged",
                    consume_sources=True,
                )

            self.assertFalse(source.exists())
            self.assertEqual(staged[source.name].read_bytes(), b"provider")

    def test_tensorrt_roots_include_linux_builder_resource_only(self) -> None:
        names = {
            package_accelerator.ENTRYPOINT,
            *package_accelerator.PROFILES["tensorrt10"].ort_libraries,
            "libcudnn.so.9",
            "libnvinfer.so.10",
            "libnvinfer_plugin.so.10",
            "libnvonnxparser.so.10",
            "libnvinfer_builder_resource.so.10.9.0",
            "libnvinfer_builder_resource_win.so.10.9.0",
        }
        candidates = {
            name: self.candidate(
                name,
                "tensorrt"
                if name.startswith(("libnvinfer", "libnvonnx"))
                else "fixture",
            )
            for name in names
        }

        roots = package_accelerator.root_library_names(
            package_accelerator.PROFILES["tensorrt10"], candidates
        )

        self.assertIn("libnvinfer_builder_resource.so.10.9.0", roots)
        self.assertNotIn("libnvinfer_builder_resource_win.so.10.9.0", roots)

    def test_runtime_provenance_authenticates_every_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            library = root / "libcudart.so.12"
            library.write_bytes(b"cuda")
            candidate = package_accelerator.CandidateLibrary(
                library,
                "cuda",
                hashlib.sha256(b"cuda").hexdigest(),
            )
            provenance = root / "source.json"
            provenance.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "files": {
                            library.name: {
                                "sha256": candidate.sha256,
                                "size": library.stat().st_size,
                            }
                        },
                    }
                )
            )

            payload = package_accelerator.validate_runtime_provenance(
                provenance, "cuda", {library.name: candidate}
            )

            self.assertEqual(payload["schema_version"], 1)

    def test_runtime_provenance_authenticates_packaged_licenses(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            license_path = root / "ZLIB-COPYRIGHT"
            license_path.write_bytes(b"zlib license")
            provenance = root / "source.json"
            provenance.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "files": {
                            license_path.name: {
                                "sha256": hashlib.sha256(
                                    license_path.read_bytes()
                                ).hexdigest(),
                                "size": license_path.stat().st_size,
                            }
                        },
                    }
                )
            )

            package_accelerator.validate_runtime_provenance(
                provenance,
                "cuda",
                {},
                {license_path.name: license_path},
            )
            license_path.write_bytes(b"tampered")
            with self.assertRaisesRegex(
                package_accelerator.PackageError, "does not authenticate ZLIB-COPYRIGHT"
            ):
                package_accelerator.validate_runtime_provenance(
                    provenance,
                    "cuda",
                    {},
                    {license_path.name: license_path},
                )

    def test_accelerator_manifests_match_v1_contract(self) -> None:
        for name in ("cuda12", "tensorrt10"):
            with self.subTest(profile=name):
                manifest = contract_manifest(name)
                self.assertEqual(
                    manifest["minimum_cuda"], package_accelerator.MINIMUM_CUDA
                )
                self.assertEqual(
                    manifest["minimum_driver"], package_accelerator.MINIMUM_DRIVER
                )
                errors = check_pack(manifest)
                self.assertEqual(errors, [], "\n".join(errors))

    def test_accelerator_payload_fields_match_the_published_manifest(self) -> None:
        notices = b"THIRD PARTY SOFTWARE NOTICES AND INFORMATION\nORT test fixture\n"
        for profile in package_accelerator.PROFILES.values():
            with (
                self.subTest(profile=profile.name),
                tempfile.TemporaryDirectory() as tmp,
                mock.patch.object(
                    fetch_ort_notices,
                    "NOTICE_SHA256",
                    hashlib.sha256(notices).hexdigest(),
                ),
            ):
                root = Path(tmp)
                staged = {}
                candidates = {}
                inspections = {}
                for name in (package_accelerator.ENTRYPOINT, *profile.ort_libraries):
                    library = root / name
                    library.write_bytes(name.encode())
                    candidate = package_accelerator.CandidateLibrary(
                        library, "fixture", package_cpu.sha256_file(library)
                    )
                    staged[name] = library
                    candidates[name] = candidate
                    inspections[name] = {"sha256": candidate.sha256}

                entries = package_accelerator.build_entries(
                    profile=profile,
                    staged=staged,
                    inspections=inspections,
                    candidates=candidates,
                    repository_root=PACKAGING_ROOT.parents[2],
                    source_commit="1" * 40,
                    source_date_epoch=1_700_000_000,
                    ort_notices=notices,
                    cargo_notices=b"KAPSL ORT ADAPTER RUST DEPENDENCY NOTICES\nfixture\n",
                    nvidia_license=b"NVIDIA license",
                    zlib_license=b"zlib license",
                    tensorrt_license_dir=None,
                    runtime_distributions={"onnx-runtime": {"files": inspections}},
                )
                manifest = package_accelerator.manifest_template(
                    profile, entries, "0.3.3"
                )
                with entries["backend-pack.json"].stream() as stream:
                    payload = json.load(stream)
                self.assertEqual(payload["profile"], profile.name)
                for field, value in payload.items():
                    self.assertEqual(manifest[field], value, field)

    def test_profile_manifest_is_exact_and_governed(self) -> None:
        entries = {
            package_accelerator.ENTRYPOINT: package_accelerator.PackEntry.from_bytes(
                b"adapter", 0o755
            ),
            "backend-pack.json": package_accelerator.PackEntry.from_bytes(b"{}"),
            package_cpu.PROVENANCE_PATH: package_accelerator.PackEntry.from_bytes(
                b"{}"
            ),
        }
        manifest = package_accelerator.manifest_template(
            package_accelerator.PROFILES["tensorrt10"], entries, "0.2.3"
        )
        self.assertEqual(manifest["profile"], "tensorrt10")
        self.assertEqual(manifest["accelerator_profile"], "tensorrt")
        self.assertEqual(manifest["adapter_abi"], "kapsl-backend-v1")
        self.assertEqual(manifest["minimum_cuda"], "12.0")
        self.assertEqual(manifest["formats"], ["onnx"])
        self.assertIn("generate", manifest["tasks"])
        self.assertTrue(manifest["capabilities"]["governed_device_allocator"])
        self.assertTrue(manifest["capabilities"]["scoped_device_allocator"])
        self.assertFalse(manifest["capabilities"]["kv_participation"])
        self.assertEqual(
            manifest["accelerator_requirements"]["execution_providers"],
            ["tensorrt", "cuda"],
        )
        self.assertFalse(manifest["accelerator_requirements"]["implicit_cpu_fallback"])
        self.assertEqual(
            manifest["memory_behavior"]["allocation_scope"],
            "kapsl-scoped-device-allocator-v1",
        )
        self.assertIn(package_cpu.PROVENANCE_PATH, manifest["files"])
        self.assertGreater(manifest["memory"]["accelerator_bytes"], 0)

    def test_streaming_archive_is_deterministic_and_validates(self) -> None:
        profile = package_accelerator.PROFILES["cuda12"]
        payload = {
            "schema_version": 1,
            "backend": "onnx",
            "profile": "cuda12",
            "pack_version": package_cpu.ADAPTER_VERSION,
            "runtime_abi": 1,
            "adapter_abi": "kapsl-backend-v1",
            "platform": "linux-x86_64",
            "execution_mode": "native",
            "entrypoint": package_accelerator.ENTRYPOINT,
            "accelerator_requirements": package_accelerator.accelerator_requirements(
                profile
            ),
            **package_cpu.common_pack_contract(True),
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            library = root / package_accelerator.ENTRYPOINT
            library.write_bytes(b"streamed adapter")
            entries = {
                package_accelerator.ENTRYPOINT: package_accelerator.PackEntry.from_path(
                    library
                ),
                "backend-pack.json": package_accelerator.PackEntry.from_bytes(
                    (json.dumps(payload, sort_keys=True) + "\n").encode()
                ),
                package_cpu.PROVENANCE_PATH: package_accelerator.PackEntry.from_bytes(
                    b"{}"
                ),
            }
            manifest = package_accelerator.manifest_template(profile, entries, "0.2.3")
            first = root / "first.tar.gz"
            second = root / "second.tar.gz"
            for archive in (first, second):
                package_accelerator.write_streaming_archive(
                    archive, entries, 1_700_000_000
                )
                package_accelerator.validate_streaming_archive(
                    archive, entries, manifest, 1_700_000_000
                )
            self.assertEqual(first.read_bytes(), second.read_bytes())

            consumed = root / "consumed.tar.gz"
            package_accelerator.write_streaming_archive(
                consumed,
                entries,
                1_700_000_000,
                consume_paths=True,
            )
            self.assertFalse(library.exists())
            package_accelerator.validate_streaming_archive(
                consumed, entries, manifest, 1_700_000_000
            )
            self.assertEqual(first.read_bytes(), consumed.read_bytes())

    def test_driver_library_names_are_host_owned(self) -> None:
        self.assertTrue(package_accelerator.is_driver_library("libcuda.so.1"))
        self.assertTrue(
            package_accelerator.is_driver_library("libnvidia-ml.so.560.28.03")
        )
        self.assertFalse(package_accelerator.is_driver_library("libcudart.so.12"))


def fake_elf() -> bytes:
    payload = bytearray(128)
    payload[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<H", payload, 18, 62)
    return bytes(payload)


def write_pack_inputs(root: Path) -> dict[str, Path]:
    values = {
        "library": ("adapter.so", fake_elf()),
        "runtime_library": (fetch_ort_runtime.RUNTIME_SONAME, fake_elf()),
        "cargo_lock": ("Cargo.lock", b"lock\n"),
        "rust_toolchain": ("rust-toolchain.toml", b"toolchain\n"),
        "kapsl_license": ("LICENSE", b"Apache-2.0\n"),
        "kapsl_notice": ("NOTICE", b"Copyright Kapsl\n"),
        "ort_license": ("ORT-LICENSE", b"MIT License\n"),
        "ort_notices": ("ORT-NOTICES", b"fixture ORT notices\n"),
        "cargo_notices": (
            "RUST-NOTICES",
            b"KAPSL ORT ADAPTER RUST DEPENDENCY NOTICES\nfixture\n",
        ),
    }
    result: dict[str, Path] = {}
    for key, (name, payload) in values.items():
        path = root / name
        path.write_bytes(payload)
        result[key] = path
    return result


class PackArchiveTests(unittest.TestCase):
    def test_elf_inspection_reads_only_the_fixed_header_from_large_libraries(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            library = Path(temporary) / "large.so"
            with library.open("wb") as stream:
                stream.write(fake_elf())
                stream.truncate(package_cpu.MAX_INPUT_BYTES + 1)

            package_cpu.inspect_elf_header(library, "large library")

    def test_cpu_manifest_matches_v1_contract(self) -> None:
        manifest = contract_manifest("cpu")
        self.assertNotIn("allocation_scope", manifest["memory_behavior"])
        errors = check_pack(manifest)
        self.assertEqual(errors, [], "\n".join(errors))

    def test_pack_is_deterministic_and_matches_engine_manifest_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = write_pack_inputs(root)
            arguments = {
                "library_path": inputs["library"],
                "runtime_library_path": inputs["runtime_library"],
                "kapsl_version": "0.2.3",
                "source_commit": "1" * 40,
                "source_date_epoch": 1_700_000_000,
                "cargo_lock_path": inputs["cargo_lock"],
                "rust_toolchain_path": inputs["rust_toolchain"],
                "kapsl_license_path": inputs["kapsl_license"],
                "kapsl_notice_path": inputs["kapsl_notice"],
                "ort_license_path": inputs["ort_license"],
                "ort_notices_path": inputs["ort_notices"],
                "cargo_notices_path": inputs["cargo_notices"],
                "adapter_inspection": {
                    "needed_libraries": [
                        "libc.so.6",
                        "libm.so.6",
                        fetch_ort_runtime.RUNTIME_SONAME,
                    ],
                    "maximum_required_glibc": "2.34",
                },
                "runtime_inspection": {
                    "needed_libraries": ["libc.so.6", "libm.so.6"],
                    "soname": fetch_ort_runtime.RUNTIME_SONAME,
                    "sha256": package_cpu.sha256_file(inputs["runtime_library"]),
                    "maximum_required_glibc": "2.27",
                },
            }
            runtime_digest = package_cpu.sha256_file(inputs["runtime_library"])
            with (
                mock.patch.object(package_cpu, "validate_notice"),
                mock.patch.object(
                    package_cpu, "RUNTIME_LIBRARY_SHA256", runtime_digest
                ),
            ):
                first = package_cpu.create_pack(output_dir=root / "first", **arguments)
                second = package_cpu.create_pack(
                    output_dir=root / "second", **arguments
                )

            self.assertEqual(
                first["archive"].read_bytes(), second["archive"].read_bytes()
            )
            self.assertEqual(
                first["manifest"].read_bytes(), second["manifest"].read_bytes()
            )
            self.assertEqual(
                first["checksum"].read_bytes(), second["checksum"].read_bytes()
            )
            manifest = json.loads(first["manifest"].read_text(encoding="utf-8"))
            self.assertEqual(manifest["backend"], "onnx")
            self.assertEqual(manifest["profile"], "cpu")
            self.assertEqual(manifest["adapter_abi"], package_cpu.ADAPTER_ABI)
            self.assertEqual(manifest["compatible_kapsl"], "=0.2.3")
            self.assertEqual(manifest["accelerator_profile"], "cpu")
            self.assertEqual(manifest["execution_mode"], "native")
            self.assertEqual(manifest["entrypoint"], package_cpu.ENTRYPOINT)
            self.assertEqual(manifest["pack_version"], "0.2.3")
            self.assertEqual(manifest["formats"], ["onnx"])
            self.assertIn("generate", manifest["tasks"])
            self.assertFalse(manifest["capabilities"]["governed_device_allocator"])
            self.assertFalse(manifest["capabilities"]["scoped_device_allocator"])
            self.assertEqual(
                manifest["accelerator_requirements"]["execution_providers"],
                ["cpu"],
            )
            self.assertEqual(manifest["memory_behavior"]["device_allocation"], "none")
            self.assertIn(package_cpu.PROVENANCE_PATH, manifest["files"])
            self.assertIn(package_cpu.ENTRYPOINT, manifest["files"])
            self.assertIn(fetch_ort_runtime.RUNTIME_SONAME, manifest["files"])
            self.assertGreaterEqual(len(manifest["licenses"]), 5)

            with tarfile.open(first["archive"], "r:gz") as archive:
                names = {member.name for member in archive.getmembers()}
                self.assertIn("backend-pack.json", names)
                self.assertIn("provenance.json", names)
                self.assertIn(package_cpu.ENTRYPOINT, names)
                self.assertIn(fetch_ort_runtime.RUNTIME_SONAME, names)
                provenance = json.load(archive.extractfile("provenance.json"))  # type: ignore
                payload = json.load(archive.extractfile("backend-pack.json"))  # type: ignore
            self.assertEqual(provenance["source_commit"], "1" * 40)
            self.assertEqual(payload["adapter_abi"], package_cpu.ADAPTER_ABI)
            for field in package_cpu.PACK_CONTRACT_FIELDS:
                self.assertEqual(payload[field], manifest[field], field)
            for field, value in payload.items():
                self.assertEqual(manifest[field], value, field)
            self.assertEqual(
                provenance["adapter"]["adapter_abi"], package_cpu.ADAPTER_ABI
            )
            self.assertEqual(
                provenance["onnx_runtime"]["version"],
                fetch_ort_notices.ORT_RUNTIME_VERSION,
            )
            self.assertEqual(
                provenance["entrypoint"]["needed_libraries"],
                ["libc.so.6", "libm.so.6", fetch_ort_runtime.RUNTIME_SONAME],
            )
            self.assertEqual(
                provenance["onnx_runtime"]["library"]["path"],
                fetch_ort_runtime.RUNTIME_SONAME,
            )
            self.assertEqual(
                provenance["onnx_runtime"]["distribution_sha256"],
                fetch_ort_runtime.RUNTIME_ARCHIVE_SHA256,
            )
            checksum = first["checksum"].read_text(encoding="ascii").split()[0]
            self.assertEqual(checksum, package_cpu.sha256_file(first["archive"]))

    def test_linux_library_contract_rejects_non_system_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            library = Path(temporary) / "adapter.so"
            library.write_bytes(fake_elf())
            with (
                mock.patch.object(
                    package_cpu,
                    "run_tool",
                    side_effect=[
                        "0000000000001000 T kapsl_backend_v1\n",
                        " 0x1 (NEEDED) Shared library: [libonnxruntime.so.1]\n 0x1 (NEEDED) Shared library: [libunexpected.so.1]\n 0x1d (RUNPATH) Library runpath: [$ORIGIN]",
                    ],
                ),
                self.assertRaisesRegex(
                    package_cpu.PackageError, "unpackaged non-system dependencies"
                ),
            ):
                package_cpu.inspect_linux_adapter(library)

    def test_linux_library_contract_accepts_allowlisted_system_dependencies(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            library = Path(temporary) / "adapter.so"
            library.write_bytes(fake_elf())
            with mock.patch.object(
                package_cpu,
                "run_tool",
                side_effect=[
                    "0000000000001000 T kapsl_backend_v1\n",
                    " 0x1 (NEEDED) Shared library: [ld-linux-x86-64.so.2]\n 0x1 (NEEDED) Shared library: [libc.so.6]\n 0x1 (NEEDED) Shared library: [libm.so.6]\n 0x1 (NEEDED) Shared library: [libonnxruntime.so.1]\n 0x1d (RUNPATH) Library runpath: [$ORIGIN]",
                    "Name: GLIBC_2.2.5\nName: GLIBC_2.34\n",
                    " 1: 0000000000000000 0 FUNC GLOBAL DEFAULT UND malloc@GLIBC_2.2.5\n",
                ],
            ):
                self.assertEqual(
                    package_cpu.inspect_linux_adapter(library),
                    {
                        "needed_libraries": [
                            "ld-linux-x86-64.so.2",
                            "libc.so.6",
                            "libm.so.6",
                            "libonnxruntime.so.1",
                        ],
                        "maximum_required_glibc": "2.34",
                    },
                )

    def test_linux_library_contract_rejects_c23_glibc_imports(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            library = Path(temporary) / "adapter.so"
            library.write_bytes(fake_elf())
            with (
                mock.patch.object(
                    package_cpu,
                    "run_tool",
                    side_effect=[
                        "0000000000001000 T kapsl_backend_v1\n",
                        " 0x1 (NEEDED) Shared library: [libc.so.6]\n 0x1 (NEEDED) Shared library: [libonnxruntime.so.1]\n 0x1d (RUNPATH) Library runpath: [$ORIGIN]",
                        "Name: GLIBC_2.34\n",
                        " 1: 0000000000000000 0 FUNC GLOBAL DEFAULT UND __isoc23_strtoll\n",
                    ],
                ),
                self.assertRaisesRegex(
                    package_cpu.PackageError, "unsupported C23 glibc symbols"
                ),
            ):
                package_cpu.inspect_linux_adapter(library)

    def test_runtime_contract_requires_pinned_soname_and_digest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            library = Path(temporary) / fetch_ort_runtime.RUNTIME_SONAME
            library.write_bytes(fake_elf())
            digest = package_cpu.sha256_file(library)
            with (
                mock.patch.object(package_cpu, "RUNTIME_LIBRARY_SHA256", digest),
                mock.patch.object(
                    package_cpu,
                    "run_tool",
                    side_effect=[
                        " 0x1 (NEEDED) Shared library: [libc.so.6]\n 0xe (SONAME) Library soname: [libonnxruntime.so.1]\n 0x1d (RUNPATH) Library runpath: [$ORIGIN]",
                        "Name: GLIBC_2.2.5\nName: GLIBC_2.27\n",
                        " 1: 0000000000000000 0 FUNC GLOBAL DEFAULT UND malloc@GLIBC_2.2.5\n",
                    ],
                ),
            ):
                self.assertEqual(
                    package_cpu.inspect_linux_runtime(library),
                    {
                        "needed_libraries": ["libc.so.6"],
                        "soname": fetch_ort_runtime.RUNTIME_SONAME,
                        "sha256": digest,
                        "maximum_required_glibc": "2.27",
                    },
                )


class SignatureTests(unittest.TestCase):
    def test_artifact_signature_is_domain_separated_and_verifiable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            key = root / "key.pem"
            public_key = root / "public.pem"
            subprocess.run(
                ["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(key)],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                [
                    "openssl",
                    "pkey",
                    "-in",
                    str(key),
                    "-pubout",
                    "-out",
                    str(public_key),
                ],
                check=True,
                capture_output=True,
            )
            expected = package_cpu.signing_public_key(key)
            digest = "a" * 64
            encoded = package_cpu.sign_artifact(key, expected, digest)
            release_packaging.verify_signature(expected, digest, encoded)
            signature = base64.b64decode(encoded.removeprefix("ed25519:"))
            message = package_cpu.ARTIFACT_DOMAIN + f"sha256:{digest}".encode()
            message_path = root / "message"
            signature_path = root / "signature"
            message_path.write_bytes(message)
            signature_path.write_bytes(signature)
            subprocess.run(
                [
                    "openssl",
                    "pkeyutl",
                    "-verify",
                    "-pubin",
                    "-inkey",
                    str(public_key),
                    "-rawin",
                    "-in",
                    str(message_path),
                    "-sigfile",
                    str(signature_path),
                ],
                check=True,
                capture_output=True,
            )
            with self.assertRaisesRegex(
                package_cpu.PackageError, "does not match the expected public key"
            ):
                package_cpu.sign_artifact(
                    key, base64.b64encode(b"x" * 32).decode(), digest
                )


class ReleasePackagingTests(unittest.TestCase):
    @staticmethod
    def signing_key(root: Path) -> tuple[Path, str]:
        key = root / "key.pem"
        subprocess.run(
            ["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(key)],
            check=True,
            capture_output=True,
        )
        return key, package_cpu.signing_public_key(key)

    def test_stable_release_ref_drives_all_publish_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "github-output"
            args = argparse.Namespace(
                repository_root=PACKAGING_ROOT.parents[2],
                event_name="push",
                ref_type="tag",
                ref_name="kapsl-ort-packs-v0.2.3-kapsl-v0.2.4",
                requested_kapsl_version="",
                requested_profile="all",
                requested_publish="false",
                github_output=output,
            )

            release_packaging.validate_release_ref(args)

            values = dict(
                line.split("=", 1)
                for line in output.read_text(encoding="utf-8").splitlines()
            )
            self.assertEqual(values["publish"], "true")
            self.assertEqual(values["kapsl_version"], "0.2.4")
            self.assertEqual(
                json.loads(values["matrix"]),
                {"profile": ["cpu", "cuda12", "tensorrt10"]},
            )

    def test_prerelease_ref_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            args = argparse.Namespace(
                repository_root=PACKAGING_ROOT.parents[2],
                event_name="push",
                ref_type="tag",
                ref_name="kapsl-ort-packs-v0.2.0-beta.1-kapsl-v0.2.4",
                requested_kapsl_version="",
                requested_profile="all",
                requested_publish="false",
                github_output=Path(temporary) / "github-output",
            )
            with self.assertRaises(package_cpu.PackageError):
                release_packaging.validate_release_ref(args)

    def test_release_archive_is_split_without_changing_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "pack.tar.gz"
            payload = b"0123456789abcdef"
            archive.write_bytes(payload)
            output = root / "parts"
            output.mkdir()

            parts = release_packaging.split_archive(archive, output, 7)

            self.assertEqual([item["size"] for item in parts], [7, 7, 2])
            reconstructed = b"".join(
                (output / item["name"]).read_bytes() for item in parts
            )
            self.assertEqual(reconstructed, payload)

    def test_signed_profile_catalogs_assemble_into_signed_release_index(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            key, public_key = self.signing_key(root)
            catalogs = root / "catalogs"
            catalogs.mkdir()
            github_assets = []
            release_tag = "kapsl-ort-packs-v0.2.0-kapsl-v0.2.4"
            source_commit = "1" * 40
            for profile in release_packaging.PROFILES:
                handoff = root / f"handoff-{profile}"
                handoff.mkdir()
                filename = f"kapsl-backend-onnx-{profile}-0.2.4-linux-x86_64.tar.gz"
                archive = handoff / filename
                archive.write_bytes((profile * 8).encode())
                digest = release_packaging.sha256_file(archive)
                (handoff / f"{filename}.manifest.json").write_text(
                    json.dumps(
                        {
                            "backend": "onnx",
                            "profile": profile,
                            "pack_version": "0.2.0",
                            "compatible_kapsl": "=0.2.4",
                            "platform": "linux-x86_64",
                        }
                    ),
                    encoding="utf-8",
                )
                (handoff / f"{filename}.sha256").write_text(
                    f"{digest}  {filename}\n", encoding="ascii"
                )
                (handoff / f"{filename}.sig").write_text(
                    package_cpu.sign_artifact(key, public_key, digest) + "\n",
                    encoding="ascii",
                )
                output = root / f"release-{profile}"
                release_packaging.prepare_profile(
                    argparse.Namespace(
                        profile=profile,
                        adapter_version="0.2.0",
                        kapsl_version="0.2.4",
                        release_tag=release_tag,
                        repository="kapsl-runtime/kapsl-integrations",
                        source_commit=source_commit,
                        signing_key=key,
                        expected_public_key=public_key,
                        directory=handoff,
                        output_dir=output,
                        part_bytes=7,
                        consume_archive=True,
                        installed_blake3=False,
                    )
                )
                self.assertFalse(archive.exists())
                for path in output.iterdir():
                    github_assets.append(
                        {
                            "name": path.name,
                            "size": path.stat().st_size,
                            "digest": f"sha256:{release_packaging.sha256_file(path)}",
                            "state": "uploaded",
                        }
                    )
                for path in output.glob("*.release.json*"):
                    shutil.copyfile(path, catalogs / path.name)

            index_dir = root / "index"
            github_assets_path = root / "github-assets.json"
            github_assets_path.write_text(
                json.dumps({"assets": github_assets}), encoding="utf-8"
            )
            release_packaging.assemble_index(
                argparse.Namespace(
                    adapter_version="0.2.0",
                    kapsl_version="0.2.4",
                    release_tag=release_tag,
                    repository="kapsl-runtime/kapsl-integrations",
                    source_commit=source_commit,
                    signing_key=key,
                    expected_public_key=public_key,
                    input_dir=catalogs,
                    github_assets=github_assets_path,
                    output_dir=index_dir,
                )
            )
            index_path = next(index_dir.glob("*.release.json"))
            index = json.loads(index_path.read_text(encoding="utf-8"))
            self.assertEqual(list(index["profiles"]), list(release_packaging.PROFILES))
            release_packaging.verify_signature(
                public_key,
                release_packaging.sha256_file(index_path),
                release_packaging.parse_signature(
                    index_path.with_name(f"{index_path.name}.sig")
                ),
            )


class CargoNoticeTests(unittest.TestCase):
    def test_notices_include_only_normal_linked_dependencies_without_host_paths(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workspace = root / "workspace"
            dependency = root / "dependency"
            dev_dependency = root / "dev-dependency"
            for directory in (workspace, dependency, dev_dependency):
                directory.mkdir()
                (directory / "Cargo.toml").write_text("[package]\n", encoding="utf-8")
            (dependency / "LICENSE-MIT").write_text("MIT fixture\n", encoding="utf-8")
            (dev_dependency / "LICENSE").write_text("dev fixture\n", encoding="utf-8")
            workspace_license = root / "LICENSE"
            workspace_license.write_text("Apache fixture\n", encoding="utf-8")
            metadata = {
                "workspace_members": ["root"],
                "packages": [
                    {
                        "id": "root",
                        "name": "kapsl-backend-ort",
                        "version": "0.1.0",
                        "manifest_path": str(workspace / "Cargo.toml"),
                        "license": "Apache-2.0",
                    },
                    {
                        "id": "dep",
                        "name": "example",
                        "version": "1.0.0",
                        "manifest_path": str(dependency / "Cargo.toml"),
                        "license": "MIT",
                        "source": "registry+https://example.invalid/index",
                        "repository": "https://example.invalid/example",
                    },
                    {
                        "id": "dev",
                        "name": "dev-only",
                        "version": "1.0.0",
                        "manifest_path": str(dev_dependency / "Cargo.toml"),
                        "license": "MIT",
                    },
                ],
                "resolve": {
                    "nodes": [
                        {
                            "id": "root",
                            "deps": [
                                {
                                    "pkg": "dep",
                                    "dep_kinds": [{"kind": None, "target": None}],
                                },
                                {
                                    "pkg": "dev",
                                    "dep_kinds": [{"kind": "dev", "target": None}],
                                },
                            ],
                        },
                        {"id": "dep", "deps": []},
                        {"id": "dev", "deps": []},
                    ]
                },
            }
            notices = generate_cargo_notices.render_notices(
                metadata,
                "kapsl-backend-ort",
                "x86_64-unknown-linux-gnu",
                workspace_license,
            )
            self.assertIn("example 1.0.0", notices)
            self.assertIn("MIT fixture", notices)
            self.assertNotIn("dev-only", notices)
            self.assertNotIn(str(root), notices)

    def test_missing_crate_license_uses_only_an_exact_digest_pinned_supplement(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dependency = root / "dependency"
            dependency.mkdir()
            (dependency / "Cargo.toml").write_text("[package]\n", encoding="utf-8")
            license_path = root / "licenses" / "example-LICENSE"
            license_path.parent.mkdir()
            license_payload = b"MIT fixture supplement\n"
            license_path.write_bytes(license_payload)
            index_path = root / "rust-license-supplements.json"
            index_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "licenses": [
                            {
                                "name": "example",
                                "version": "1.2.3",
                                "license": "MIT",
                                "path": "licenses/example-LICENSE",
                                "sha256": hashlib.sha256(license_payload).hexdigest(),
                                "source": (
                                    "https://example.invalid/"
                                    "0123456789abcdef0123456789abcdef01234567/LICENSE"
                                ),
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            supplements = generate_cargo_notices.load_supplemental_licenses(index_path)
            package = {
                "name": "example",
                "version": "1.2.3",
                "license": "MIT",
                "manifest_path": str(dependency / "Cargo.toml"),
            }
            self.assertEqual(
                generate_cargo_notices.license_paths(
                    package, root / "workspace-LICENSE", supplements
                ),
                [license_path.resolve()],
            )

            package["license"] = "Apache-2.0"
            with self.assertRaisesRegex(
                generate_cargo_notices.NoticeError, "no packaged license text"
            ):
                generate_cargo_notices.license_paths(
                    package, root / "workspace-LICENSE", supplements
                )

    def test_supplemental_license_index_rejects_digest_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            license_path = root / "LICENSE"
            license_path.write_text("changed\n", encoding="utf-8")
            index_path = root / "index.json"
            index_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "licenses": [
                            {
                                "name": "example",
                                "version": "1.0.0",
                                "license": "MIT",
                                "path": "LICENSE",
                                "sha256": "0" * 64,
                                "source": "https://example.invalid/LICENSE",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                generate_cargo_notices.NoticeError, "SHA-256 mismatch"
            ):
                generate_cargo_notices.load_supplemental_licenses(index_path)


class FetchedNoticeTests(unittest.TestCase):
    def test_notice_digest_is_fail_closed(self) -> None:
        with self.assertRaisesRegex(fetch_ort_notices.NoticeFetchError, "SHA-256"):
            fetch_ort_notices.validate_notice(b"tampered")


class FetchedRuntimeTests(unittest.TestCase):
    def test_runtime_archive_is_authenticated_and_extracts_one_regular_file(
        self,
    ) -> None:
        runtime = fake_elf()
        buffer = io.BytesIO()
        with (
            gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as gzip_file,
            tarfile.open(fileobj=gzip_file, mode="w") as archive,
        ):
            info = tarfile.TarInfo(fetch_ort_runtime.RUNTIME_ARCHIVE_MEMBER)
            info.size = len(runtime)
            info.mode = 0o755
            archive.addfile(info, io.BytesIO(runtime))
        archive_payload = buffer.getvalue()
        with (
            mock.patch.object(
                fetch_ort_runtime,
                "RUNTIME_ARCHIVE_SHA256",
                hashlib.sha256(archive_payload).hexdigest(),
            ),
            mock.patch.object(
                fetch_ort_runtime,
                "RUNTIME_LIBRARY_SHA256",
                hashlib.sha256(runtime).hexdigest(),
            ),
            mock.patch.object(fetch_ort_runtime, "RUNTIME_LIBRARY_BYTES", len(runtime)),
        ):
            self.assertEqual(
                fetch_ort_runtime.extract_runtime(archive_payload), runtime
            )

    def test_runtime_archive_digest_is_fail_closed(self) -> None:
        with self.assertRaisesRegex(fetch_ort_runtime.RuntimeFetchError, "SHA-256"):
            fetch_ort_runtime.validate_archive(b"tampered")


class MirrorFirstFetchTests(unittest.TestCase):
    """R2 mirror first, GitHub second, and every source held to the same pinned digest."""

    NOTICE = b"THIRD PARTY SOFTWARE NOTICES AND INFORMATION\nmirror fixture\n"

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.mirror = self.root / "mirror"
        self.upstream = self.root / "upstream"
        self.mirror.mkdir()
        self.upstream.mkdir()
        environment = mock.patch.dict(
            "os.environ", {ort_mirror.MIRROR_ENV: self.mirror.as_uri()}
        )
        environment.start()
        self.addCleanup(environment.stop)

    def put(self, directory: Path, relative: str, payload: bytes) -> str:
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return path.as_uri()

    def notice_pins(self, payload: bytes, upstream: str):
        return (
            mock.patch.object(
                fetch_ort_notices, "NOTICE_SHA256", hashlib.sha256(payload).hexdigest()
            ),
            mock.patch.object(fetch_ort_notices, "NOTICE_URL", upstream),
        )

    def test_mirror_url_layout_and_disabling(self) -> None:
        self.assertEqual(
            ort_mirror.mirror_url("1.23.2", "x.tgz"),
            f"{self.mirror.as_uri()}/v1.23.2/x.tgz",
        )
        with mock.patch.dict("os.environ", {ort_mirror.MIRROR_ENV: ""}):
            self.assertIsNone(ort_mirror.mirror_url("1.23.2", "x.tgz"))
        with mock.patch.dict("os.environ", clear=True):
            self.assertEqual(
                ort_mirror.mirror_url("1.23.2", "x.tgz"),
                "https://downloads.kapsl.net/mirror/onnxruntime/v1.23.2/x.tgz",
            )

    def test_provenance_urls_stay_on_the_upstream_release(self) -> None:
        # package_cpu.py and package_accelerator.py write these into provenance.json and the
        # engine validators assert them literally; the mirror must never replace them.
        for url in (
            fetch_ort_runtime.RUNTIME_ARCHIVE_URL,
            fetch_ort_gpu_runtime.GPU_RUNTIME_ARCHIVE_URL,
        ):
            self.assertTrue(
                url.startswith(
                    "https://github.com/microsoft/onnxruntime/releases/download/"
                )
            )

    def test_mirror_is_used_before_upstream(self) -> None:
        self.put(self.mirror, "v1.23.2/ThirdPartyNotices.txt", self.NOTICE)
        pins = self.notice_pins(self.NOTICE, (self.upstream / "absent").as_uri())
        with pins[0], pins[1]:
            self.assertEqual(fetch_ort_notices.fetch_notice(), self.NOTICE)

    def test_wrong_mirror_file_falls_back_to_upstream(self) -> None:
        self.put(self.mirror, "v1.23.2/ThirdPartyNotices.txt", b"tampered mirror file")
        upstream = self.put(self.upstream, "ThirdPartyNotices.txt", self.NOTICE)
        pins = self.notice_pins(self.NOTICE, upstream)
        with pins[0], pins[1]:
            self.assertEqual(fetch_ort_notices.fetch_notice(), self.NOTICE)

    def test_wrong_file_everywhere_is_refused_and_names_each_source(self) -> None:
        self.put(self.mirror, "v1.23.2/ThirdPartyNotices.txt", b"tampered mirror file")
        upstream = self.put(
            self.upstream, "ThirdPartyNotices.txt", b"tampered upstream"
        )
        pins = self.notice_pins(self.NOTICE, upstream)
        with (
            pins[0],
            pins[1],
            self.assertRaisesRegex(
                fetch_ort_notices.NoticeFetchError, "SHA-256"
            ) as caught,
        ):
            fetch_ort_notices.fetch_notice()
        self.assertIn(self.mirror.as_uri(), str(caught.exception))
        self.assertIn(upstream, str(caught.exception))

    def test_disabled_mirror_uses_upstream_only(self) -> None:
        self.put(self.mirror, "v1.23.2/ThirdPartyNotices.txt", self.NOTICE)
        upstream = self.put(self.upstream, "ThirdPartyNotices.txt", self.NOTICE)
        pins = self.notice_pins(self.NOTICE, upstream)
        with (
            pins[0],
            pins[1],
            mock.patch.dict("os.environ", {ort_mirror.MIRROR_ENV: ""}),
        ):
            self.assertEqual(
                [url for url, _ in fetch_ort_notices.notice_sources()], [upstream]
            )
            self.assertEqual(fetch_ort_notices.fetch_notice(), self.NOTICE)

    def test_gpu_archive_falls_back_when_the_mirror_copy_is_wrong(self) -> None:
        good = fixture_archive({"onnxruntime-linux-x64-gpu-1.23.2/lib/x": b"good"})
        self.put(
            self.mirror,
            "v1.23.2/onnxruntime-linux-x64-gpu-1.23.2.tgz",
            good[:-1] + b"X",
        )
        upstream = self.put(self.upstream, "gpu.tgz", good)
        with (
            mock.patch.object(
                fetch_ort_gpu_runtime, "GPU_RUNTIME_ARCHIVE_URL", upstream
            ),
            mock.patch.object(
                fetch_ort_gpu_runtime,
                "GPU_RUNTIME_ARCHIVE_SHA256",
                hashlib.sha256(good).hexdigest(),
            ),
            mock.patch.object(
                fetch_ort_gpu_runtime, "GPU_RUNTIME_ARCHIVE_BYTES", len(good)
            ),
        ):
            self.assertEqual(fetch_ort_gpu_runtime.fetch_archive(), good)

    def cpu_pins(self, runtime: bytes, archive: bytes, upstream: str):
        return (
            mock.patch.object(fetch_ort_runtime, "RUNTIME_ARCHIVE_URL", upstream),
            mock.patch.object(
                fetch_ort_runtime,
                "RUNTIME_ARCHIVE_SHA256",
                hashlib.sha256(archive).hexdigest(),
            ),
            mock.patch.object(
                fetch_ort_runtime,
                "RUNTIME_LIBRARY_SHA256",
                hashlib.sha256(runtime).hexdigest(),
            ),
            mock.patch.object(fetch_ort_runtime, "RUNTIME_LIBRARY_BYTES", len(runtime)),
        )

    def test_cpu_bare_library_on_the_mirror_is_accepted_without_the_archive(
        self,
    ) -> None:
        runtime = fake_elf()
        archive = fixture_archive({fetch_ort_runtime.RUNTIME_ARCHIVE_MEMBER: runtime})
        self.put(
            self.mirror,
            f"v1.23.2/{fetch_ort_runtime.RUNTIME_LIBRARY_MIRROR_PATH}",
            runtime,
        )
        pins = self.cpu_pins(runtime, archive, (self.upstream / "absent").as_uri())
        with pins[0], pins[1], pins[2], pins[3]:
            self.assertEqual(fetch_ort_runtime.fetch_runtime(), runtime)

    def test_cpu_wrong_bare_library_is_refused_and_upstream_archive_is_used(
        self,
    ) -> None:
        runtime = fake_elf()
        archive = fixture_archive({fetch_ort_runtime.RUNTIME_ARCHIVE_MEMBER: runtime})
        self.put(
            self.mirror,
            f"v1.23.2/{fetch_ort_runtime.RUNTIME_LIBRARY_MIRROR_PATH}",
            runtime[:-1] + b"X",
        )
        upstream = self.put(self.upstream, "cpu.tgz", archive)
        pins = self.cpu_pins(runtime, archive, upstream)
        with pins[0], pins[1], pins[2], pins[3]:
            self.assertEqual(fetch_ort_runtime.fetch_runtime(), runtime)

    def test_cpu_wrong_everything_is_refused(self) -> None:
        runtime = fake_elf()
        archive = fixture_archive({fetch_ort_runtime.RUNTIME_ARCHIVE_MEMBER: runtime})
        self.put(
            self.mirror,
            f"v1.23.2/{fetch_ort_runtime.RUNTIME_LIBRARY_MIRROR_PATH}",
            b"bad",
        )
        self.put(
            self.mirror, "v1.23.2/onnxruntime-linux-x64-1.23.2.tgz", b"bad archive"
        )
        upstream = self.put(self.upstream, "cpu.tgz", b"bad upstream")
        pins = self.cpu_pins(runtime, archive, upstream)
        with (
            pins[0],
            pins[1],
            pins[2],
            pins[3],
            self.assertRaisesRegex(
                fetch_ort_runtime.RuntimeFetchError, "no source provided"
            ),
        ):
            fetch_ort_runtime.fetch_runtime()


class PackagingEntrypointTests(unittest.TestCase):
    def test_disables_bytecode_before_first_python_invocation(self) -> None:
        script = (Path(__file__).parents[1] / "build_cpu_pack.sh").read_text(
            encoding="utf-8"
        )
        self.assertLess(
            script.index("export PYTHONDONTWRITEBYTECODE=1"),
            script.index(
                'python3 "$repo_root/integrations/ort/packaging/fetch_ort_runtime.py"'
            ),
        )

    def test_pack_release_workflow_is_host_only_and_fail_closed(self) -> None:
        workflow = (
            PACKAGING_ROOT.parents[2] / ".github/workflows/publish-ort-packs.yml"
        ).read_text(encoding="utf-8")
        self.assertNotIn("gpu-device-pool", workflow)
        self.assertNotIn("--gpus", workflow)
        self.assertNotIn("self-hosted", workflow)
        self.assertIn("runs-on: ubuntu-22.04", workflow)
        self.assertIn("environment: ort-pack-release", workflow)
        self.assertIn("if: always()", workflow)
        self.assertIn("--draft=false", workflow)

    def test_cuda_runtime_collection_includes_pack_local_zlib_and_license(self) -> None:
        collector = (PACKAGING_ROOT / "collect_cuda_runtime.sh").read_text(
            encoding="utf-8"
        )
        builder = (PACKAGING_ROOT / "build_accelerator_packs.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("/lib/x86_64-linux-gnu/libz.so.1", collector)
        self.assertIn("/usr/share/doc/zlib1g/copyright", collector)
        self.assertIn('--zlib-license "$zlib_license"', builder)


if __name__ == "__main__":
    unittest.main()

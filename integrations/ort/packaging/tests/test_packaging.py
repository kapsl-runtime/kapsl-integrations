from __future__ import annotations

import argparse
import base64
import dataclasses
import gzip
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any, Sequence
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
import native_binary  # noqa: E402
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


def contract_manifest(
    profile: str, pack_platform: package_cpu.CpuPlatform = package_cpu.LINUX_X86_64
) -> dict:
    entries = {
        pack_platform.entrypoint: (b"adapter", 0o755),
        "backend-pack.json": (b"{}", 0o644),
        package_cpu.PROVENANCE_PATH: (b"{}", 0o644),
        "licenses/LICENSE": (b"license", 0o644),
    }
    if profile == "cpu":
        entries[pack_platform.runtime_library] = (b"runtime", 0o755)
        return package_cpu.manifest_template(entries, "0.3.3", pack_platform)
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

    def test_a_renamed_library_gets_its_new_name_and_its_users_follow(self) -> None:
        official = fetch_ort_runtime.RUNTIME_SONAME
        private = package_accelerator.private_runtime_name("cuda12")
        entrypoint = package_accelerator.ENTRYPOINT
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidates = {}
            for name in (official, entrypoint):
                source = root / name
                source.write_bytes(name.encode())
                candidates[name] = package_accelerator.CandidateLibrary(
                    source, "fixture", hashlib.sha256(source.read_bytes()).hexdigest()
                )

            with mock.patch.object(package_accelerator, "run_tool") as run_tool:
                staged = package_accelerator.stage_and_normalize(
                    candidates,
                    set(candidates),
                    root / "staged",
                    renames={official: private},
                )

            self.assertEqual(set(staged), {private, entrypoint})
            self.assertEqual(staged[private].read_bytes(), official.encode())
            commands = [call.args[0] for call in run_tool.call_args_list]
            runtime = str(root / "staged" / private)
            adapter = str(root / "staged" / entrypoint)
            self.assertIn(["patchelf", "--set-soname", private, runtime], commands)
            self.assertIn(
                ["patchelf", "--replace-needed", official, private, adapter], commands
            )
            self.assertNotIn(
                ["patchelf", "--replace-needed", official, private, runtime], commands
            )

    def test_each_gpu_profile_carries_the_official_runtime_under_its_own_name(
        self,
    ) -> None:
        official = fetch_ort_runtime.RUNTIME_SONAME
        for profile, private in (
            ("cuda12", "libonnxruntime_kapsl_cuda12.so.1"),
            ("tensorrt10", "libonnxruntime_kapsl_tensorrt10.so.1"),
        ):
            self.assertEqual(
                package_accelerator.runtime_renames(
                    package_accelerator.PROFILES[profile]
                ),
                {official: private},
            )
        # The source-built runtime has private names already.
        governed = package_accelerator.with_governed_runtime(
            package_accelerator.PROFILES["cuda12"]
        )
        self.assertEqual(package_accelerator.runtime_renames(governed), {})

    def test_the_entrypoint_must_link_the_runtime_under_its_pack_name(self) -> None:
        official = fetch_ort_runtime.RUNTIME_SONAME
        private = package_accelerator.private_runtime_name("cuda12")
        entrypoint = package_accelerator.ENTRYPOINT
        for needed, soname, refusal in (
            (["libc.so.6", private], private, None),
            # Still linked to the official name: that is not in the pack.
            (["libc.so.6", official], private, "incomplete pack-local closure"),
            # Renamed file whose soname was left alone.
            (["libc.so.6", private], official, "own name"),
        ):
            with (
                self.subTest(needed=needed, soname=soname),
                tempfile.TemporaryDirectory() as temporary,
                mock.patch.object(package_accelerator, "inspect_elf_header"),
                mock.patch.object(
                    package_accelerator,
                    "parse_dynamic_contract",
                    side_effect=lambda path, name, needed=needed, soname=soname: (
                        needed if name == entrypoint else ["libc.so.6"],
                        soname if name == private else name,
                        [package_accelerator.RUNPATH],
                    ),
                ),
                mock.patch.object(
                    package_accelerator, "inspect_glibc_contract", return_value="2.35"
                ),
                mock.patch.object(
                    package_accelerator,
                    "run_tool",
                    return_value="0000 T kapsl_backend_v1\n",
                ),
            ):
                paths = {}
                for name in (entrypoint, private):
                    paths[name] = Path(temporary) / name
                    paths[name].write_bytes(name.encode())
                if refusal is None:
                    package_accelerator.inspect_staged_libraries(
                        paths, runtime_name=private
                    )
                    continue
                with self.assertRaisesRegex(package_accelerator.PackageError, refusal):
                    package_accelerator.inspect_staged_libraries(
                        paths, runtime_name=private
                    )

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
        for profile in (
            *package_accelerator.PROFILES.values(),
            *map(
                package_accelerator.with_governed_runtime,
                package_accelerator.PROFILES.values(),
            ),
        ):
            with (
                self.subTest(profile=profile.feature),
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
                with entries["provenance.json"].stream() as stream:
                    provenance = json.load(stream)
                self.assertEqual(
                    provenance["profile"]["cargo_feature"], profile.feature
                )
                runtime = provenance["onnx_runtime"]
                if profile.governed_runtime:
                    self.assertEqual(set(runtime["files"]), set(profile.ort_libraries))
                    self.assertNotIn("distribution_sha256", runtime)
                    continue
                # The engine accepts a pack only with this exact download.
                self.assertEqual(
                    runtime["distribution_url"],
                    fetch_ort_gpu_runtime.GPU_RUNTIME_ARCHIVE_URL,
                )
                self.assertEqual(
                    runtime["distribution_sha256"],
                    fetch_ort_gpu_runtime.GPU_RUNTIME_ARCHIVE_SHA256,
                )
                for name in profile.ort_libraries:
                    self.assertEqual(
                        runtime["official_files"][name]["upstream_sha256"],
                        fetch_ort_gpu_runtime.GPU_RUNTIME_FILES[name].sha256,
                    )

    def test_published_profiles_use_the_official_runtime(self) -> None:
        for profile in package_accelerator.PROFILES.values():
            with self.subTest(profile=profile.name):
                self.assertFalse(profile.governed_runtime)
                self.assertEqual(profile.feature, f"profile-{profile.name}")
                self.assertLessEqual(
                    set(profile.ort_libraries),
                    set(fetch_ort_gpu_runtime.GPU_RUNTIME_FILES),
                )

    def test_official_runtime_must_match_its_pins(self) -> None:
        profile = package_accelerator.PROFILES["cuda12"]
        files = {
            name: fetch_ort_gpu_runtime.RuntimeFile(
                member=name,
                sha256=hashlib.sha256(name.encode()).hexdigest(),
                size=len(name),
            )
            for name in profile.ort_libraries
        }
        with (
            tempfile.TemporaryDirectory() as temporary,
            mock.patch.object(package_accelerator, "GPU_RUNTIME_FILES", files),
        ):
            root = Path(temporary)
            for name in files:
                (root / name).write_bytes(name.encode())
            verified = package_accelerator.verified_ort_libraries(root, profile)
            self.assertEqual(
                [library.path.name for library in verified],
                list(profile.ort_libraries),
            )
            changed = root / profile.ort_libraries[-1]
            changed.write_bytes(b"another build")
            with self.assertRaisesRegex(package_accelerator.PackageError, "pinned"):
                package_accelerator.verified_ort_libraries(root, profile)
            changed.unlink()
            with self.assertRaisesRegex(package_accelerator.PackageError, "missing"):
                package_accelerator.verified_ort_libraries(root, profile)

    def test_entrypoint_links_only_the_runtime_its_pack_uses(self) -> None:
        soname = fetch_ort_runtime.RUNTIME_SONAME
        entrypoint = package_accelerator.ENTRYPOINT
        for governed, needed, accepted in (
            (False, ["libc.so.6", soname], True),
            (False, ["libc.so.6"], False),
            (True, ["libc.so.6"], True),
            (True, ["libc.so.6", soname], False),
        ):
            with (
                self.subTest(governed=governed, needed=needed),
                tempfile.TemporaryDirectory() as temporary,
                mock.patch.object(package_accelerator, "inspect_elf_header"),
                mock.patch.object(
                    package_accelerator,
                    "parse_dynamic_contract",
                    side_effect=lambda path, name, needed=needed: (
                        needed if name == entrypoint else ["libc.so.6"],
                        name,
                        [package_accelerator.RUNPATH],
                    ),
                ),
                mock.patch.object(
                    package_accelerator, "inspect_glibc_contract", return_value="2.35"
                ),
                mock.patch.object(
                    package_accelerator,
                    "run_tool",
                    return_value="0000 T kapsl_backend_v1\n",
                ),
            ):
                paths = {}
                for name in (entrypoint, soname):
                    paths[name] = Path(temporary) / name
                    paths[name].write_bytes(name.encode())
                if accepted:
                    package_accelerator.inspect_staged_libraries(
                        paths, governed_runtime=governed
                    )
                    continue
                with self.assertRaisesRegex(
                    package_accelerator.PackageError, "entrypoint must"
                ):
                    package_accelerator.inspect_staged_libraries(
                        paths, governed_runtime=governed
                    )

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
        self.assertEqual(manifest["memory"]["workspace_weight_ppm"], 500_000)
        self.assertIs(manifest["memory"]["per_run"], True)

    def test_concurrent_runs_match_the_adapter(self) -> None:
        contract = package_cpu.common_pack_contract(True)
        runs = contract["concurrent_runs"]
        setting = contract["settings_schema"]
        for name in runs["setting"].split("."):
            setting = setting["properties"][name]
        self.assertEqual(setting["type"], "integer")
        model = (PACKAGING_ROOT.parent / "src/model.rs").read_text(encoding="utf-8")
        limit = f"const DEFAULT_SESSION_POOL_LIMIT: usize = {runs['default_maximum']};"
        self.assertIn(limit, model)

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


def fake_elf(machine: int = package_cpu.EM_X86_64) -> bytes:
    payload = bytearray(128)
    payload[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<H", payload, 18, machine)
    return bytes(payload)


def with_runtime_digest(
    pack_platform: package_cpu.CpuPlatform, digest: str
) -> package_cpu.CpuPlatform:
    """The platform with its pinned runtime library digest replaced by a fixture's."""
    runtime = pack_platform.runtime
    files = tuple(
        item if item.build_only else dataclasses.replace(item, sha256=digest)
        for item in runtime.files
    )
    return dataclasses.replace(
        pack_platform, runtime=dataclasses.replace(runtime, files=files)
    )


def macho_command(command_id: int, body: bytes) -> bytes:
    size = 8 + len(body)
    size += -size % 8
    return struct.pack("<II", command_id, size) + body.ljust(size - 8, b"\0")


def fake_macho(
    install_name: str,
    dependencies: Sequence[str],
    rpaths: Sequence[str] = (),
    minimum: tuple[int, int] = (13, 4),
    signed: bool = True,
    file_type: int = native_binary.MH_DYLIB,
) -> bytes:
    def dylib(command_id: int, name: str) -> bytes:
        header = struct.pack("<IIII", 24, 2, 0x10000, 0x10000)
        return macho_command(command_id, header + name.encode() + b"\0")

    commands = [dylib(native_binary.LC_ID_DYLIB, install_name)]
    commands += [dylib(native_binary.LC_LOAD_DYLIB, name) for name in dependencies]
    commands += [
        macho_command(
            native_binary.LC_RPATH, struct.pack("<I", 12) + value.encode() + b"\0"
        )
        for value in rpaths
    ]
    version = (minimum[0] << 16) | (minimum[1] << 8)
    commands.append(
        macho_command(
            native_binary.LC_BUILD_VERSION,
            struct.pack("<IIII", native_binary.PLATFORM_MACOS, version, version, 0),
        )
    )
    if signed:
        commands.append(
            macho_command(native_binary.LC_CODE_SIGNATURE, struct.pack("<II", 0, 0))
        )
    body = b"".join(commands)
    header = struct.pack(
        "<IIIIIIII",
        native_binary.MH_MAGIC_64,
        native_binary.CPU_TYPE_ARM64,
        0,
        file_type,
        len(commands),
        len(body),
        0,
        0,
    )
    return header + body


def fake_pe(
    imports: Sequence[str],
    exports: Sequence[str] = (),
    delay_imports: Sequence[str] = (),
    dll: bool = True,
) -> bytes:
    """A minimal PE32+ image: headers plus one section holding every table."""
    section_rva = 0x1000
    data = bytearray()

    def add(blob: bytes) -> int:
        data.extend(b"\0" * (-len(data) % 8))
        offset = len(data)
        data.extend(blob)
        return section_rva + offset

    import_names = [add(name.encode() + b"\0") for name in imports]
    import_rva = add(
        b"".join(struct.pack("<IIIII", 0, 0, 0, rva, 0) for rva in import_names)
        + bytes(20)
    )
    delay_names = [add(name.encode() + b"\0") for name in delay_imports]
    delay_rva = add(
        b"".join(struct.pack("<8I", 1, rva, 0, 0, 0, 0, 0, 0) for rva in delay_names)
        + bytes(32)
    )
    export_names = [add(name.encode() + b"\0") for name in exports]
    names_rva = add(b"".join(struct.pack("<I", rva) for rva in export_names))
    export_rva = add(
        struct.pack(
            "<IIHHIIIIIII",
            0,
            0,
            0,
            0,
            0,
            1,
            len(exports),
            len(exports),
            0,
            names_rva,
            0,
        )
    )
    raw_size = len(data) + (-len(data) % 0x200)
    header = bytearray(0x200)
    header[0:2] = b"MZ"
    struct.pack_into("<I", header, 0x3C, 0x80)
    header[0x80:0x84] = b"PE\0\0"
    optional_size = 112 + 16 * 8
    characteristics = 0x2022 if dll else 0x0022
    struct.pack_into(
        "<HHIIIHH",
        header,
        0x84,
        native_binary.IMAGE_FILE_MACHINE_AMD64,
        1,
        0,
        0,
        0,
        optional_size,
        characteristics,
    )
    optional = 0x84 + 20
    struct.pack_into("<H", header, optional, native_binary.PE32_PLUS_MAGIC)
    struct.pack_into("<Q", header, optional + 24, 0x180000000)
    struct.pack_into("<I", header, optional + 60, 0x200)
    struct.pack_into("<I", header, optional + 108, 16)
    for index, rva, size in (
        (native_binary.EXPORT_DIRECTORY, export_rva, 40),
        (native_binary.IMPORT_DIRECTORY, import_rva, 20 * (len(imports) + 1)),
        (native_binary.DELAY_IMPORT_DIRECTORY, delay_rva, 32),
    ):
        struct.pack_into("<II", header, optional + 112 + 8 * index, rva, size)
    struct.pack_into(
        "<8sIIIIIIHHI",
        header,
        optional + optional_size,
        b".rdata",
        raw_size,
        section_rva,
        raw_size,
        0x200,
        0,
        0,
        0,
        0,
        0x40000040,
    )
    return bytes(header) + bytes(data) + bytes(raw_size - len(data))


def macos_tools(arguments: Sequence[str], label: str) -> str:
    """run_tool stand-in for a macOS host: valid signatures, exported entrypoint."""
    if arguments[0] == "nm":
        return "0000000000001000 T _kapsl_backend_v1\n"
    return ""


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
        for name, pack_platform in package_cpu.CPU_PLATFORMS.items():
            with self.subTest(platform=name):
                manifest = contract_manifest("cpu", pack_platform)
                self.assertEqual(manifest["platform"], name)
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
                "pack_platform": with_runtime_digest(
                    package_cpu.LINUX_X86_64,
                    package_cpu.sha256_file(inputs["runtime_library"]),
                ),
            }
            with mock.patch.object(package_cpu, "validate_notice"):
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
            with mock.patch.object(
                package_cpu,
                "run_tool",
                side_effect=[
                    "\n".join(
                        [
                            " 0x1 (NEEDED) Shared library: [libc.so.6]",
                            " 0xe (SONAME) Library soname: [libonnxruntime.so.1]",
                            " 0x1d (RUNPATH) Library runpath: [$ORIGIN]",
                        ]
                    ),
                    "Name: GLIBC_2.2.5\nName: GLIBC_2.27\n",
                    " 1: 0000000000000000 0 FUNC GLOBAL DEFAULT UND malloc@GLIBC_2.2.5\n",
                ],
            ):
                self.assertEqual(
                    package_cpu.inspect_linux_runtime(
                        library, with_runtime_digest(package_cpu.LINUX_X86_64, digest)
                    ),
                    {
                        "needed_libraries": ["libc.so.6"],
                        "soname": fetch_ort_runtime.RUNTIME_SONAME,
                        "sha256": digest,
                        "maximum_required_glibc": "2.27",
                    },
                )
            with self.assertRaisesRegex(package_cpu.PackageError, "SHA-256"):
                package_cpu.inspect_linux_runtime(library)


class NativePlatformPackTests(unittest.TestCase):
    """linux-aarch64, macos-aarch64 and windows-x86_64 CPU packs, inspected without
    their hosts through fixture binaries and stand-ins for the host tools."""

    def test_platforms_name_their_target_files(self) -> None:
        expected = {
            "linux-x86_64": (
                "x86_64",
                "x86_64-unknown-linux-gnu",
                "libkapsl_backend_ort.so",
                "libonnxruntime.so.1",
            ),
            "linux-aarch64": (
                "aarch64",
                "aarch64-unknown-linux-gnu",
                "libkapsl_backend_ort.so",
                "libonnxruntime.so.1",
            ),
            "macos-aarch64": (
                "aarch64",
                "aarch64-apple-darwin",
                "libkapsl_backend_ort.dylib",
                "libonnxruntime.1.23.2.dylib",
            ),
            "windows-x86_64": (
                "x86_64",
                "x86_64-pc-windows-msvc",
                "kapsl_backend_ort.dll",
                "onnxruntime.dll",
            ),
        }
        self.assertEqual(set(package_cpu.CPU_PLATFORMS), set(expected))
        for name, (architecture, target, entrypoint, runtime) in expected.items():
            pack_platform = package_cpu.CPU_PLATFORMS[name]
            self.assertEqual(
                (
                    pack_platform.architecture,
                    pack_platform.target,
                    pack_platform.entrypoint,
                    pack_platform.runtime_library,
                ),
                (architecture, target, entrypoint, runtime),
                name,
            )
        self.assertEqual(package_cpu.LINUX_X86_64.target, package_cpu.TARGET)
        self.assertEqual(package_cpu.LINUX_X86_64.entrypoint, package_cpu.ENTRYPOINT)
        self.assertEqual(
            package_cpu.LINUX_X86_64.runtime_sha256,
            fetch_ort_runtime.RUNTIME_LIBRARY_SHA256,
        )

    def test_linux_aarch64_adapter_uses_the_aarch64_loader_and_machine(self) -> None:
        dynamic = "\n".join(
            [
                " 0x1 (NEEDED) Shared library: [ld-linux-aarch64.so.1]",
                " 0x1 (NEEDED) Shared library: [libc.so.6]",
                " 0x1 (NEEDED) Shared library: [libonnxruntime.so.1]",
                " 0x1d (RUNPATH) Library runpath: [$ORIGIN]",
            ]
        )
        with tempfile.TemporaryDirectory() as temporary:
            library = Path(temporary) / "adapter.so"
            library.write_bytes(fake_elf(package_cpu.EM_AARCH64))
            with mock.patch.object(
                package_cpu,
                "run_tool",
                side_effect=[
                    "0000000000001000 T kapsl_backend_v1\n",
                    dynamic,
                    "Name: GLIBC_2.17\nName: GLIBC_2.34\n",
                    "",
                ],
            ):
                self.assertEqual(
                    package_cpu.inspect_linux_adapter(
                        library, package_cpu.LINUX_AARCH64
                    ),
                    {
                        "needed_libraries": [
                            "ld-linux-aarch64.so.1",
                            "libc.so.6",
                            "libonnxruntime.so.1",
                        ],
                        "maximum_required_glibc": "2.34",
                    },
                )
            with self.assertRaisesRegex(package_cpu.PackageError, "expected x86_64"):
                package_cpu.inspect_linux_adapter(library)

            library.write_bytes(fake_elf())
            with self.assertRaisesRegex(package_cpu.PackageError, "expected aarch64"):
                package_cpu.inspect_linux_adapter(library, package_cpu.LINUX_AARCH64)

    def test_macho_reader_reports_the_load_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            library = Path(temporary) / "libexample.dylib"
            library.write_bytes(
                fake_macho(
                    "@rpath/libexample.dylib",
                    ["/usr/lib/libSystem.B.dylib", "@rpath/libdep.dylib"],
                    ["@loader_path"],
                    minimum=(13, 4),
                )
            )
            self.assertEqual(
                native_binary.read_macho(library),
                native_binary.MachOLibrary(
                    cpu_type=native_binary.CPU_TYPE_ARM64,
                    install_name="@rpath/libexample.dylib",
                    dependencies=("/usr/lib/libSystem.B.dylib", "@rpath/libdep.dylib"),
                    rpaths=("@loader_path",),
                    minimum_macos="13.4",
                    code_signed=True,
                ),
            )
            library.write_bytes(fake_macho("@rpath/x", [], file_type=2))
            with self.assertRaisesRegex(native_binary.BinaryFormatError, "not a dylib"):
                native_binary.read_macho(library)
            library.write_bytes(struct.pack(">I", 0xCAFEBABE) + bytes(60))
            with self.assertRaisesRegex(native_binary.BinaryFormatError, "universal"):
                native_binary.read_macho(library)
            truncated = fake_macho("@rpath/x", [])
            library.write_bytes(truncated[:40])
            with self.assertRaisesRegex(native_binary.BinaryFormatError, "truncated"):
                native_binary.read_macho(library)

    def test_pe_reader_reports_imports_and_exports(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            library = Path(temporary) / "example.dll"
            library.write_bytes(
                fake_pe(
                    ["KERNEL32.dll", "onnxruntime.dll"],
                    exports=["kapsl_backend_v1"],
                    delay_imports=["dbghelp.dll"],
                )
            )
            self.assertEqual(
                native_binary.read_pe(library),
                native_binary.PeLibrary(
                    machine=native_binary.IMAGE_FILE_MACHINE_AMD64,
                    imports=("KERNEL32.dll", "onnxruntime.dll"),
                    delay_imports=("dbghelp.dll",),
                    exports=("kapsl_backend_v1",),
                ),
            )
            library.write_bytes(fake_pe(["KERNEL32.dll"], dll=False))
            with self.assertRaisesRegex(native_binary.BinaryFormatError, "not a DLL"):
                native_binary.read_pe(library)
            library.write_bytes(b"MZ" + bytes(10))
            with self.assertRaisesRegex(native_binary.BinaryFormatError, "PE"):
                native_binary.read_pe(library)

    def test_macos_adapter_contract(self) -> None:
        system = [
            "/usr/lib/libSystem.B.dylib",
            "/System/Library/Frameworks/Security.framework/Versions/A/Security",
        ]
        runtime = "@rpath/libonnxruntime.1.23.2.dylib"
        install_name = "@rpath/libkapsl_backend_ort.dylib"
        cases = {
            "accepted": (
                fake_macho(install_name, [*system, runtime], ["@loader_path"]),
                None,
            ),
            "foreign dependency": (
                fake_macho(
                    install_name,
                    [*system, runtime, "/opt/homebrew/lib/libssl.3.dylib"],
                    ["@loader_path"],
                ),
                "unpackaged non-system dependencies",
            ),
            "missing runtime": (
                fake_macho(install_name, system, ["@loader_path"]),
                "must dynamically link the pack-local",
            ),
            "absolute run path": (
                fake_macho(
                    install_name, [*system, runtime], ["@loader_path", "/opt/ort"]
                ),
                "non-pack-local run path",
            ),
            "no loader path": (
                fake_macho(install_name, [*system, runtime]),
                "through @loader_path",
            ),
            "install name": (
                fake_macho(
                    "/tmp/libkapsl_backend_ort.dylib", [runtime], ["@loader_path"]
                ),
                "install name",
            ),
            "newer macOS": (
                fake_macho(install_name, [runtime], ["@loader_path"], minimum=(14, 0)),
                "requires macOS 14.0",
            ),
            "unsigned": (
                fake_macho(install_name, [runtime], ["@loader_path"], signed=False),
                "no code signature",
            ),
        }
        with tempfile.TemporaryDirectory() as temporary:
            library = Path(temporary) / "libkapsl_backend_ort.dylib"
            for name, (payload, error) in cases.items():
                library.write_bytes(payload)
                with (
                    self.subTest(name),
                    mock.patch.object(package_cpu, "run_tool", side_effect=macos_tools),
                ):
                    if error is None:
                        self.assertEqual(
                            package_cpu.inspect_macos_adapter(library),
                            {
                                "install_name": install_name,
                                "needed_libraries": sorted([*system, runtime]),
                                "run_paths": ["@loader_path"],
                                "minimum_macos": "13.4",
                                "code_signing": "as-built",
                            },
                        )
                    else:
                        with self.assertRaisesRegex(package_cpu.PackageError, error):
                            package_cpu.inspect_macos_adapter(library)

    def test_windows_adapter_contract(self) -> None:
        system = ["KERNEL32.dll", "VCRUNTIME140.dll", "api-ms-win-crt-heap-l1-1-0.dll"]
        cases = {
            "accepted": (
                fake_pe([*system, "onnxruntime.dll"], ["kapsl_backend_v1"]),
                None,
            ),
            "foreign import": (
                fake_pe(
                    [*system, "onnxruntime.dll", "libssl-3-x64.dll"],
                    ["kapsl_backend_v1"],
                ),
                "unpackaged non-system dependencies",
            ),
            "foreign delay import": (
                fake_pe(
                    [*system, "onnxruntime.dll"],
                    ["kapsl_backend_v1"],
                    delay_imports=["DirectML.dll"],
                ),
                "unpackaged non-system dependencies",
            ),
            "runtime only delay-loaded": (
                fake_pe(
                    system, ["kapsl_backend_v1"], delay_imports=["onnxruntime.dll"]
                ),
                "at load time",
            ),
            "no entrypoint export": (
                fake_pe([*system, "onnxruntime.dll"], ["something_else"]),
                "does not export kapsl_backend_v1",
            ),
        }
        with tempfile.TemporaryDirectory() as temporary:
            library = Path(temporary) / "kapsl_backend_ort.dll"
            for name, (payload, error) in cases.items():
                library.write_bytes(payload)
                with self.subTest(name):
                    if error is None:
                        self.assertEqual(
                            package_cpu.inspect_windows_adapter(library),
                            {
                                "needed_libraries": sorted(
                                    [*system, "onnxruntime.dll"]
                                ),
                                "delay_load_libraries": [],
                            },
                        )
                    else:
                        with self.assertRaisesRegex(package_cpu.PackageError, error):
                            package_cpu.inspect_windows_adapter(library)

    def test_windows_runtime_contract_requires_the_pinned_digest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            library = Path(temporary) / "onnxruntime.dll"
            library.write_bytes(
                fake_pe(["KERNEL32.dll", "MSVCP140.dll"], ["OrtGetApiBase"])
            )
            digest = package_cpu.sha256_file(library)
            pinned = with_runtime_digest(package_cpu.WINDOWS_X86_64, digest)
            self.assertEqual(
                package_cpu.inspect_windows_runtime(library, pinned),
                {
                    "needed_libraries": ["KERNEL32.dll", "MSVCP140.dll"],
                    "delay_load_libraries": [],
                    "sha256": digest,
                },
            )
            with self.assertRaisesRegex(package_cpu.PackageError, "SHA-256"):
                package_cpu.inspect_windows_runtime(library)

    def native_pack(
        self,
        root: Path,
        pack_platform: package_cpu.CpuPlatform,
        adapter: bytes,
        runtime: bytes,
    ) -> dict[str, Any]:
        inputs = write_pack_inputs(root)
        inputs["library"].write_bytes(adapter)
        inputs["runtime_library"].write_bytes(runtime)
        digest = package_cpu.sha256_file(inputs["runtime_library"])
        with mock.patch.object(package_cpu, "validate_notice"):
            paths = package_cpu.create_pack(
                library_path=inputs["library"],
                runtime_library_path=inputs["runtime_library"],
                output_dir=root / "out",
                kapsl_version="0.3.2",
                source_commit="1" * 40,
                source_date_epoch=1_700_000_000,
                cargo_lock_path=inputs["cargo_lock"],
                rust_toolchain_path=inputs["rust_toolchain"],
                kapsl_license_path=inputs["kapsl_license"],
                kapsl_notice_path=inputs["kapsl_notice"],
                ort_license_path=inputs["ort_license"],
                ort_notices_path=inputs["ort_notices"],
                cargo_notices_path=inputs["cargo_notices"],
                adapter_inspection={"needed_libraries": ["fixture"]},
                runtime_inspection={"needed_libraries": [], "sha256": digest},
                pack_platform=with_runtime_digest(pack_platform, digest),
            )
        self.assertEqual(
            paths["archive"].name,
            f"kapsl-backend-onnx-cpu-0.3.2-{pack_platform.name}.tar.gz",
        )
        with tarfile.open(paths["archive"], "r:gz") as archive:
            names = {member.name for member in archive.getmembers()}
            provenance = json.load(archive.extractfile("provenance.json"))
        self.assertIn(pack_platform.entrypoint, names)
        self.assertIn(pack_platform.runtime_library, names)
        self.assertFalse(any(name.endswith(".lib") for name in names))
        return {
            "manifest": json.loads(paths["manifest"].read_text(encoding="utf-8")),
            "provenance": provenance,
        }

    def test_macos_and_windows_packs_carry_their_platform_contract(self) -> None:
        for pack_platform in (package_cpu.MACOS_AARCH64, package_cpu.WINDOWS_X86_64):
            with (
                self.subTest(pack_platform.name),
                tempfile.TemporaryDirectory() as temporary,
            ):
                result = self.native_pack(
                    Path(temporary), pack_platform, b"adapter", b"runtime"
                )
                manifest, provenance = result["manifest"], result["provenance"]
                self.assertEqual(manifest["platform"], pack_platform.name)
                self.assertEqual(manifest["architecture"], pack_platform.architecture)
                self.assertEqual(manifest["entrypoint"], pack_platform.entrypoint)
                self.assertEqual(manifest["accelerator_profile"], "cpu")
                self.assertEqual(provenance["build"]["target"], pack_platform.target)
                self.assertNotIn("maximum_permitted_glibc", provenance["build"])
                self.assertEqual(
                    provenance["onnx_runtime"]["distribution_url"],
                    pack_platform.runtime.url,
                )
                self.assertEqual(
                    provenance["onnx_runtime"]["library"]["path"],
                    pack_platform.runtime_library,
                )
                self.assertEqual(
                    provenance["entrypoint"]["path"], pack_platform.entrypoint
                )
        self.assertEqual(package_cpu.MAX_MACOS_VERSION, (13, 4))

    @unittest.skipIf(os.name == "nt", "the fixture hook is a POSIX executable script")
    def test_macos_signing_hook_archives_the_re_signed_dylibs(self) -> None:
        install_name = "@rpath/libkapsl_backend_ort.dylib"
        runtime_name = "@rpath/libonnxruntime.1.23.2.dylib"
        adapter = fake_macho(install_name, [runtime_name], ["@loader_path"])
        runtime = fake_macho(runtime_name, ["/usr/lib/libSystem.B.dylib"])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            adapter_path = root / "libkapsl_backend_ort.dylib"
            runtime_path = root / "libonnxruntime.1.23.2.dylib"
            adapter_path.write_bytes(adapter)
            runtime_path.write_bytes(runtime)
            digest = package_cpu.sha256_file(runtime_path)
            pinned = with_runtime_digest(package_cpu.MACOS_AARCH64, digest)
            hook = root / "sign.py"
            # Appending bytes stands in for a new signature blob at the file's end.
            hook.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "for path in sys.argv[1:]:\n"
                "    with open(path, 'ab') as stream:\n"
                "        stream.write(b'signature')\n",
                encoding="utf-8",
            )
            hook.chmod(0o755)
            staging = root / "staging"
            staging.mkdir()
            with mock.patch.object(package_cpu, "run_tool", side_effect=macos_tools):
                adapter_inspection = package_cpu.inspect_macos_adapter(
                    adapter_path, pinned
                )
                runtime_inspection = package_cpu.inspect_macos_runtime(
                    runtime_path, pinned
                )
                signed = package_cpu.apply_macos_signing_hook(
                    hook,
                    staging,
                    adapter_path,
                    runtime_path,
                    adapter_inspection,
                    runtime_inspection,
                    pinned,
                )
            signed_adapter, signed_runtime, adapter_result, runtime_result = signed
            self.assertEqual(signed_adapter.read_bytes(), adapter + b"signature")
            self.assertEqual(signed_runtime.read_bytes(), runtime + b"signature")
            self.assertEqual(adapter_path.read_bytes(), adapter)
            self.assertEqual(runtime_result["upstream_sha256"], digest)
            self.assertEqual(
                runtime_result["sha256"], package_cpu.sha256_file(signed_runtime)
            )
            self.assertEqual(runtime_result["code_signing"], "release-signing-hook")
            self.assertEqual(adapter_result["code_signing"], "release-signing-hook")

            # The archived bytes are the signed ones; the lock still names upstream.
            with mock.patch.object(package_cpu, "validate_notice"):
                entries = package_cpu.build_entries(
                    library=signed_adapter.read_bytes(),
                    runtime_library=signed_runtime.read_bytes(),
                    kapsl_license=b"license",
                    kapsl_notice=b"notice",
                    ort_license=b"license",
                    ort_notices=b"notices",
                    cargo_notices=b"KAPSL ORT ADAPTER RUST DEPENDENCY NOTICES\n",
                    source_commit="1" * 40,
                    source_date_epoch=1_700_000_000,
                    cargo_lock_sha256="0" * 64,
                    rust_toolchain_sha256="0" * 64,
                    adapter_inspection=adapter_result,
                    runtime_inspection=runtime_result,
                    pack_platform=pinned,
                )
            provenance = json.loads(entries["provenance.json"][0])
            library = provenance["onnx_runtime"]["library"]
            self.assertEqual(library["upstream_sha256"], digest)
            self.assertEqual(library["sha256"], runtime_result["sha256"])
            self.assertEqual(provenance["build"]["maximum_permitted_macos"], "13.4")

            # A hook that rewrites the load contract is refused.
            hook.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                f"open(sys.argv[1], 'wb').write({fake_macho('@rpath/other.dylib', [runtime_name], ['@loader_path'])!r})\n",
                encoding="utf-8",
            )
            with (
                mock.patch.object(package_cpu, "run_tool", side_effect=macos_tools),
                self.assertRaisesRegex(package_cpu.PackageError, "install name"),
            ):
                package_cpu.apply_macos_signing_hook(
                    hook,
                    staging,
                    adapter_path,
                    runtime_path,
                    adapter_inspection,
                    runtime_inspection,
                    pinned,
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
            script.index('"$python_bin" "$packaging/'),
        )
        self.assertEqual(script.count('python3 "'), 0)

    def test_cpu_pack_script_builds_each_platform_natively(self) -> None:
        script = (PACKAGING_ROOT / "build_cpu_pack.sh").read_text(encoding="utf-8")
        for host, pack_platform in (
            ("Linux-x86_64)", "linux-x86_64"),
            ("Linux-aarch64)", "linux-aarch64"),
            ("Darwin-arm64)", "macos-aarch64"),
            ("MINGW64_NT*-x86_64 | MSYS_NT*-x86_64)", "windows-x86_64"),
        ):
            self.assertIn(host, script)
            target = package_cpu.CPU_PLATFORMS[pack_platform].target
            self.assertIn(f"target={target}", script)
            entrypoint = package_cpu.CPU_PLATFORMS[pack_platform].entrypoint
            self.assertIn(f"library_name={entrypoint}", script)
        self.assertIn('--platform "$pack_platform"', script)
        self.assertIn("link-arg=-Wl,--build-id=none", script)
        self.assertIn("link-arg=/Brepro", script)
        self.assertIn("export MACOSX_DEPLOYMENT_TARGET=13.4", script)
        self.assertIn("KAPSL_ORT_PACK_MACOS_SIGNING_HOOK", script)
        # bash 3.2 (macOS) rejects "${empty[@]}" under `set -u`.
        self.assertNotIn('"${optional_args[@]}"\n', script.replace("\r\n", "\n"))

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

    def test_releases_fetch_the_official_gpu_runtime(self) -> None:
        builder = (PACKAGING_ROOT / "build_accelerator_packs.sh").read_text(
            encoding="utf-8"
        )
        release = (PACKAGING_ROOT / "build_release_profile.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("packaging/fetch_ort_gpu_runtime.py", builder)
        self.assertIn('feature="${feature},scoped-provider-runtime"', builder)
        self.assertNotIn("fetch_governed_runtime.py", release)
        self.assertRegex(release, r"(?m)^ *KAPSL_ORT_GOVERNED_RUNTIME_ROOT=$")


if __name__ == "__main__":
    unittest.main()

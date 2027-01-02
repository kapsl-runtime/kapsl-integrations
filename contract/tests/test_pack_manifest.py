"""Contract v1 pack manifest and index checks: python -m unittest discover -s contract/tests"""
import copy
import json
import pathlib
import sys
import unittest

CONTRACT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CONTRACT / "tools"))

import check_pack_manifest as checker  # noqa: E402


def example(name):
    return json.loads((CONTRACT / "examples" / name).read_text(encoding="utf-8"))


class ExamplesPass(unittest.TestCase):
    def test_native_example(self):
        self.assertEqual(checker.check_pack(example("native-pack.json")), [])

    def test_managed_example(self):
        self.assertEqual(checker.check_pack(example("managed-pack.json")), [])

    def test_container_example(self):
        self.assertEqual(checker.check_pack(example("container-pack.json")), [])

    def test_index_example(self):
        self.assertEqual(checker.check_index(example("index.json")), [])

    def test_cli_reports_ok(self):
        status = checker.main([str(CONTRACT / "examples" / "native-pack.json")])
        self.assertEqual(status, 0)


class PackRejected(unittest.TestCase):
    """Each case breaks one rule of a valid manifest and expects that rule's error."""

    def assert_rejected(self, base, change, expected):
        pack = copy.deepcopy(example(base))
        change(pack)
        errors = checker.check_pack(pack)
        self.assertTrue(
            any(expected in message for message in errors),
            f"expected an error containing {expected!r}, got {errors}",
        )

    def test_external_execution_mode_is_gone(self):
        self.assert_rejected("managed-pack.json", lambda p: p.update(execution_mode="external"), "execution_mode")

    def test_transport_matches_execution_mode(self):
        self.assert_rejected("native-pack.json", lambda p: p.update(adapter_abi="kapsl-managed-v1"), "adapter_abi")
        self.assert_rejected("managed-pack.json", lambda p: p.update(adapter_abi="kapsl-backend-v1"), "adapter_abi")

    def test_managed_pack_has_no_device_allocator(self):
        self.assert_rejected(
            "managed-pack.json",
            lambda p: p["capabilities"].update(governed_device_allocator=True),
            "governed_device_allocator",
        )

    def test_native_pack_has_no_openai_wire(self):
        self.assert_rejected(
            "native-pack.json", lambda p: p["capabilities"].update(openai_wire=True), "openai_wire"
        )

    def test_only_a_managed_pack_has_elastic_memory(self):
        self.assert_rejected(
            "native-pack.json", lambda p: p["capabilities"].update(elastic_memory=True), "elastic_memory"
        )
        manifest = example("managed-pack.json")
        manifest["capabilities"]["elastic_memory"] = True
        self.assertEqual(checker.check_pack(manifest), [])

    def test_streaming_requires_cancellation(self):
        self.assert_rejected(
            "managed-pack.json", lambda p: p["capabilities"].update(cancellation=False), "cancellation"
        )

    def test_memory_reporting_is_required(self):
        self.assert_rejected(
            "native-pack.json", lambda p: p["capabilities"].update(memory_reporting=False), "memory_reporting"
        )

    def test_every_pack_declares_what_it_serves(self):
        self.assert_rejected("managed-pack.json", lambda p: p.update(formats=[]), "formats")
        self.assert_rejected("managed-pack.json", lambda p: p.pop("tasks"), "tasks")
        self.assert_rejected("native-pack.json", lambda p: p.update(formats=["GGUF"]), "formats/0")

    def test_unknown_fields_are_refused(self):
        self.assert_rejected("native-pack.json", lambda p: p.update(auto_rank=3), "auto_rank")

    def test_backend_id_is_lower_case(self):
        self.assert_rejected("native-pack.json", lambda p: p.update(backend="Example"), "backend")

    def test_paths_stay_inside_the_pack(self):
        self.assert_rejected("native-pack.json", lambda p: p.update(entrypoint="../lib/x.so"), "entrypoint")
        self.assert_rejected("native-pack.json", lambda p: p.update(entrypoint="/usr/lib/x.so"), "entrypoint")

    def test_native_pack_refuses_cpu_fallback(self):
        self.assert_rejected(
            "native-pack.json",
            lambda p: p["accelerator_requirements"].update(implicit_cpu_fallback=True),
            "implicit_cpu_fallback",
        )

    def test_accelerator_kind_matches_profile(self):
        self.assert_rejected(
            "native-pack.json", lambda p: p["accelerator_requirements"].update(kind="tensorrt"), "accelerator_requirements.kind"
        )

    def test_native_accelerator_pack_is_governed(self):
        def change(pack):
            pack["capabilities"]["governed_device_allocator"] = False
            pack["memory_behavior"]["synchronize_before_free"] = False
        self.assert_rejected("native-pack.json", change, "governed device allocator")

    def test_native_accelerator_pack_may_own_its_device_memory(self):
        pack = example("native-pack.json")
        pack["capabilities"]["governed_device_allocator"] = False
        pack["memory_behavior"]["synchronize_before_free"] = False
        pack["memory_behavior"]["device_allocation"] = "backend"
        self.assertEqual(checker.check_pack(pack), [])

    def test_governed_pack_does_not_own_its_device_memory(self):
        self.assert_rejected(
            "native-pack.json",
            lambda p: p["memory_behavior"].update(device_allocation="backend"),
            "does not allocate its device memory itself",
        )

    def test_entrypoint_and_licenses_are_signed(self):
        self.assert_rejected(
            "native-pack.json", lambda p: p["files"].pop("lib/libexample_native.so"), "entrypoint"
        )
        self.assert_rejected("native-pack.json", lambda p: p["files"].pop("LICENSE"), "license LICENSE")

    def test_blake3_lists_the_same_files(self):
        self.assert_rejected("native-pack.json", lambda p: p["files_blake3"].pop("LICENSE"), "files_blake3")

    def test_alias_is_not_the_id(self):
        self.assert_rejected("native-pack.json", lambda p: p.update(aliases=["example-native"]), "aliases")

    def test_limits_are_positive(self):
        self.assert_rejected("managed-pack.json", lambda p: p["limits"].update(replicas=0), "limits/replicas")

    def test_a_pack_may_say_how_many_runs_it_has_at_once(self):
        pack = example("native-pack.json")
        pack["concurrent_runs"] = {"setting": "tuning.max-sessions", "default_maximum": 4}
        pack["memory"]["per_run"] = True
        self.assertEqual(checker.check_pack(pack), [])
        pack["concurrent_runs"] = {"default_maximum": 1}
        self.assertEqual(checker.check_pack(pack), [])

    def test_concurrent_runs_are_well_formed(self):
        def with_runs(**runs):
            return lambda pack: pack.update(concurrent_runs=runs)

        self.assert_rejected("native-pack.json", with_runs(default_maximum=0), "default_maximum")
        self.assert_rejected("native-pack.json", with_runs(setting="sessions"), "default_maximum")
        for setting in ["", ".sessions", "tuning.", "tuning..sessions", "a b"]:
            with self.subTest(setting=setting):
                self.assert_rejected(
                    "native-pack.json",
                    with_runs(setting=setting, default_maximum=4),
                    "concurrent_runs/setting",
                )

        def one_at_a_time(pack):
            pack["concurrent_runs"] = {"default_maximum": 4}
            pack["capabilities"]["concurrent_inference"] = False

        self.assert_rejected("native-pack.json", one_at_a_time, "concurrent_inference")

    def test_the_memory_estimate_is_optional(self):
        pack = example("native-pack.json")
        del pack["memory"]
        self.assertEqual(checker.check_pack(pack), [])

    def test_memory_for_each_run_needs_the_number_of_runs(self):
        self.assert_rejected(
            "native-pack.json", lambda p: p["memory"].update(per_run=True), "memory.per_run"
        )

    def test_settings_schema_is_a_schema(self):
        self.assert_rejected(
            "managed-pack.json", lambda p: p.update(settings_schema={"type": 5}), "settings_schema"
        )


DIGEST = "sha256:" + "4" * 64


class ContainerPack(unittest.TestCase):
    """A managed pack whose entrypoint runs in an image pinned by digest (0.3.4)."""

    def check(self, change):
        pack = copy.deepcopy(example("container-pack.json"))
        change(pack)
        return checker.check_pack(pack)

    def assert_rejected(self, change, expected):
        errors = self.check(change)
        self.assertTrue(
            any(expected in message for message in errors),
            f"expected an error containing {expected!r}, got {errors}",
        )

    def set_image(self, image):
        return lambda p: p["container"].update(image=image)

    def test_image_references_that_pin_a_digest(self):
        for image in (
            f"example-server@{DIGEST}",
            f"docker.io/library/example-server@{DIGEST}",
            f"localhost:5000/kapsl/example_server@{DIGEST}",
            f"ghcr.io/kapsl-runtime/example.server-cu130@{DIGEST}",
        ):
            with self.subTest(image=image):
                self.assertEqual(self.check(self.set_image(image)), [])

    def test_image_is_never_chosen_by_tag(self):
        for image in (
            "registry.example.com/backends/example-server:latest",
            f"registry.example.com/backends/example-server:1.0@{DIGEST}",
            "registry.example.com/backends/example-server@sha256:" + "A" * 64,
            "registry.example.com/backends/example-server@sha256:" + "4" * 63,
            f"Registry.example.com/Backends/example-server@{DIGEST}",
        ):
            with self.subTest(image=image):
                self.assert_rejected(self.set_image(image), "container/image")

    def test_only_managed_packs_run_in_a_container(self):
        def change(pack):
            pack["container"] = copy.deepcopy(example("container-pack.json")["container"])
        native = copy.deepcopy(example("native-pack.json"))
        change(native)
        self.assertTrue(any("execution_mode" in m for m in checker.check_pack(native)))

    def test_linux_only(self):
        self.assert_rejected(lambda p: p.update(platform="macos-aarch64"), "platform")
        self.assert_rejected(lambda p: p.update(platform="windows-x86_64"), "platform")

    def test_no_bootstrap_installer(self):
        def change(pack):
            pack["installer"] = {"kind": "bootstrap", "path": "bin/bootstrap.sh"}
            pack["files"]["bin/bootstrap.sh"] = "2" * 64
        self.assert_rejected(change, "no bootstrap installer")

    def test_a_container_pack_can_take_part_in_kv_memory(self):
        self.assertEqual(self.check(lambda p: p["capabilities"].update(kv_participation=True)), [])
        self.assertEqual(self.check(lambda p: p.update(kv_mode="shared_pool")), [])
        self.assertEqual(self.check(lambda p: p.update(kv_mode="native")), [])

    def test_container_fields(self):
        self.assert_rejected(lambda p: p["container"].pop("image_bytes"), "image_bytes")
        self.assert_rejected(lambda p: p["container"].update(shm_bytes=0), "container/shm_bytes")
        self.assert_rejected(lambda p: p["container"].update(network="host"), "network")
        self.assertEqual(self.check(lambda p: p["container"].pop("shm_bytes")), [])

    def test_entrypoint_is_still_a_signed_file_of_the_pack(self):
        self.assert_rejected(lambda p: p["files"].pop("bin/kapsl-example-adapter"), "entrypoint")
        self.assert_rejected(lambda p: p.update(entrypoint="/opt/adapter"), "entrypoint")


class IndexRejected(unittest.TestCase):
    def test_entry_needs_its_signature(self):
        index = example("index.json")
        del index["packs"][0]["signature"]
        self.assertTrue(any("signature" in m for m in checker.check_index(index)))

    def test_entry_refuses_unknown_fields(self):
        index = example("index.json")
        index["packs"][1]["mirror"] = "x"
        self.assertTrue(any("mirror" in m for m in checker.check_index(index)))

    def test_alias_cannot_name_another_backend(self):
        index = example("index.json")
        index["packs"][1]["aliases"] = ["example_native"]
        self.assertTrue(any("already names backend" in m for m in checker.check_index(index)))

    def test_duplicate_identity(self):
        index = example("index.json")
        index["packs"].append(copy.deepcopy(index["packs"][0]))
        self.assertTrue(any("appear twice" in m for m in checker.check_index(index)))

    def test_pack_rules_apply_to_entries(self):
        index = example("index.json")
        index["packs"][0]["files"].pop("LICENSE")
        self.assertTrue(any("packs/0" in m and "license" in m for m in checker.check_index(index)))


if __name__ == "__main__":
    unittest.main()

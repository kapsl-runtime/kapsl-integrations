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

    def test_settings_schema_is_a_schema(self):
        self.assert_rejected(
            "managed-pack.json", lambda p: p.update(settings_schema={"type": 5}), "settings_schema"
        )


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

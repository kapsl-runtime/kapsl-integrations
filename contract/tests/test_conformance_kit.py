"""The conformance kit against the fake packs, honest and broken on purpose.

Needs the kit and both fakes built:

    cargo build -p kapsl-backend-conformance -p kapsl-fake-native-pack -p kapsl-fake-managed-pack
    KAPSL_CONFORMANCE_TARGET_DIR=target/debug python -m unittest discover -s contract/tests

Without KAPSL_CONFORMANCE_TARGET_DIR these tests are skipped. The container tests
also need Linux, Docker, and KAPSL_CONFORMANCE_CONTAINER_IMAGE: an image Docker
already has, pinned by digest, with a C library as new as this machine's.
"""
import base64
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

CONTRACT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CONTRACT / "tools"))
sys.path.insert(0, str(CONTRACT / "fakes"))

import check_pack_manifest as checker  # noqa: E402
import package_fakes  # noqa: E402

TARGET = os.environ.get("KAPSL_CONFORMANCE_TARGET_DIR")
IMAGE = os.environ.get("KAPSL_CONFORMANCE_CONTAINER_IMAGE")
CASE = CONTRACT / "fakes" / "case.json"
PACKS = ("fake-native", "fake-managed")

# Each deliberate fault, and the check that must catch it.
FAULTS = {
    "describe-mismatch": "describe",
    "infer-before-load": "infer.before-load-fails",
    "stream-order": "infer-stream",
    "ignore-cancel": "cancel.stream",
    "leak-after-unload": "unload.releases-memory",
    "accept-unknown-settings": "initialize.rejects-unknown-settings",
}
# Faults in what only the in-process transport has.
NATIVE_FAULTS = {"early-report": "infer-stream"}
# Faults in elastic memory, which only the managed transport has.
MANAGED_FAULTS = {
    "ignore-elastic-switch": "elastic.load",
    "refuse-to-wait": "elastic.waits-for-growth",
    "keep-shrunk-memory": "elastic.shrink",
    "accept-any-grant": "elastic.too-small-fails",
    "keep-grown-memory": "elastic.reload",
}


def kit() -> pathlib.Path:
    name = "kapsl-conformance.exe" if os.name == "nt" else "kapsl-conformance"
    return pathlib.Path(TARGET).resolve() / name


@unittest.skipUnless(TARGET, "set KAPSL_CONFORMANCE_TARGET_DIR to cargo's output directory")
class ConformanceKit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = pathlib.Path(tempfile.mkdtemp(prefix="kapsl-conformance-"))
        status = subprocess.run(
            [sys.executable, str(CONTRACT / "fakes" / "package_fakes.py"),
             "--target-dir", TARGET, "--out", str(cls.work / "packs")],
            capture_output=True, text=True,
        )
        if status.returncode != 0:
            raise RuntimeError(status.stderr)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.work, ignore_errors=True)

    def run_kit(self, pack, root=None, fault=None):
        """Run the kit; return its exit status and {check id: passed}."""
        report = self.work / f"{pack}-{fault or 'honest'}.json"
        environment = dict(os.environ)
        environment.pop("KAPSL_FAKE_PACK_FAULT", None)
        if fault:
            environment["KAPSL_FAKE_PACK_FAULT"] = fault
        completed = subprocess.run(
            [str(kit()),
             "--manifest", str(self.work / "packs" / pack / "manifest.json"),
             "--root", str(root or self.work / "packs" / pack / "root"),
             "--case", str(CASE),
             "--json", str(report)],
            capture_output=True, text=True, env=environment, timeout=300,
        )
        self.assertTrue(report.exists(), completed.stdout + completed.stderr)
        checks = json.loads(report.read_text(encoding="utf-8"))["checks"]
        return completed.returncode, {check["id"]: check["passed"] for check in checks}, completed.stdout

    def test_honest_fakes_pass(self):
        for pack in PACKS:
            with self.subTest(pack=pack):
                status, checks, output = self.run_kit(pack)
                self.assertEqual(status, 0, output)
                self.assertGreaterEqual(len(checks), 30, output)
                elastic = [check for check in checks if check.startswith("elastic.")]
                self.assertEqual(len(elastic), 0 if pack == "fake-native" else 12, output)

    def test_each_fault_is_caught_by_its_check(self):
        for pack in PACKS:
            faults = FAULTS | (NATIVE_FAULTS if pack == "fake-native" else MANAGED_FAULTS)
            for fault, check in faults.items():
                with self.subTest(pack=pack, fault=fault):
                    status, checks, output = self.run_kit(pack, fault=fault)
                    self.assertEqual(status, 1, output)
                    self.assertIn(check, checks, output)
                    self.assertFalse(checks[check], output)

    def test_a_changed_file_fails_the_file_check(self):
        for pack in PACKS:
            with self.subTest(pack=pack):
                root = self.work / f"{pack}-tampered"
                shutil.copytree(self.work / "packs" / pack / "root", root)
                with open(root / "LICENSE", "ab") as license_file:
                    license_file.write(b"\nchanged\n")
                status, checks, output = self.run_kit(pack, root=root)
                self.assertEqual(status, 1, output)
                self.assertFalse(checks["manifest.files"], output)

    def test_packaged_manifests_pass_the_schema(self):
        for pack in PACKS:
            with self.subTest(pack=pack):
                manifest = json.loads((self.work / "packs" / pack / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(checker.check_pack(manifest), [])


@unittest.skipUnless(TARGET and IMAGE, "set KAPSL_CONFORMANCE_TARGET_DIR and KAPSL_CONFORMANCE_CONTAINER_IMAGE")
class ContainerPack(unittest.TestCase):
    def run_kit(self, image):
        """Run the kit on the managed fake in `image`; as `ConformanceKit.run_kit`."""
        with tempfile.TemporaryDirectory(prefix="kapsl-container-pack-") as temporary:
            work = pathlib.Path(temporary)
            subprocess.run(
                [sys.executable, str(CONTRACT / "fakes" / "package_fakes.py"), "--target-dir", TARGET,
                 "--out", str(work), "--kapsl-version", "0.3.4", "--container-image", image],
                check=True, capture_output=True,
            )
            pack = work / "fake-managed"
            manifest = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(checker.check_pack(manifest), [])
            completed = subprocess.run(
                [str(kit()), "--manifest", str(pack / "manifest.json"), "--root", str(pack / "root"),
                 "--case", str(CASE), "--json", str(work / "report.json")],
                capture_output=True, text=True, timeout=600,
            )
            output = completed.stdout + completed.stderr
            self.assertTrue((work / "report.json").exists(), output)
            checks = json.loads((work / "report.json").read_text(encoding="utf-8"))["checks"]
        return completed.returncode, {check["id"]: check["passed"] for check in checks}, output

    def test_the_fake_passes_in_a_container_and_leaves_none_behind(self):
        status, checks, output = self.run_kit(IMAGE)
        self.assertEqual(status, 0, output)
        for check in ("container.image", "infer-stream", "elastic.shutdown", "shutdown", "container.stop-during-request"):
            self.assertTrue(checks.get(check), f"{check}\n{output}")
        left = subprocess.run(
            ["docker", "ps", "--all", "--quiet", "--filter", "label=ai.kapsl.conformance"],
            check=True, capture_output=True, text=True,
        ).stdout
        self.assertEqual(left, "", output)

    def test_an_image_docker_does_not_have_is_not_pulled(self):
        status, checks, output = self.run_kit(IMAGE.split("@")[0] + "@sha256:" + "0" * 64)
        self.assertEqual(status, 1, output)
        self.assertFalse(checks["container.image"], output)
        self.assertNotIn("describe", checks, output)


def openssl_signs_ed25519() -> bool:
    try:
        version = subprocess.run(["openssl", "version"], capture_output=True, text=True).stdout
    except OSError:
        return False
    return version.startswith("OpenSSL 3")


@unittest.skipUnless(TARGET, "set KAPSL_CONFORMANCE_TARGET_DIR to cargo's output directory")
@unittest.skipUnless(openssl_signs_ed25519(), "signing needs OpenSSL 3")
class SignedFakes(unittest.TestCase):
    def test_signed_index_lists_both_fakes_and_passes_the_schema(self):
        with tempfile.TemporaryDirectory(prefix="kapsl-signed-fakes-") as temporary:
            work = pathlib.Path(temporary)
            key = work / "key.pem"
            subprocess.run(["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(key)], check=True)
            der = subprocess.run(["openssl", "pkey", "-in", str(key), "-pubout", "-outform", "DER"],
                                 check=True, capture_output=True).stdout
            public_key = base64.b64encode(der[-32:]).decode("ascii")
            subprocess.run(
                [sys.executable, str(CONTRACT / "fakes" / "package_fakes.py"), "--target-dir", TARGET,
                 "--out", str(work / "out"), "--signing-key", str(key), "--public-key", public_key],
                check=True, capture_output=True,
            )
            index = json.loads((work / "out" / "backend-index.json").read_text(encoding="utf-8"))
            self.assertEqual(sorted(entry["backend"] for entry in index["packs"]), sorted(PACKS))
            self.assertEqual(checker.check_index(index), [])
            for entry in index["packs"]:
                self.assertTrue(entry["signature"].startswith("ed25519:"))
            self.assertTrue((work / "out" / "backend-index.json.sig").read_text().startswith("ed25519:"))


class PackageFakesHelpers(unittest.TestCase):
    def test_host_platform_names_a_kapsl_platform(self):
        name, architecture = package_fakes.host_platform()
        self.assertIn(name.split("-")[0], {"linux", "macos", "windows"})
        self.assertTrue(name.endswith(architecture))

    def test_fake_version_matches_the_crate(self):
        self.assertRegex(package_fakes.fake_version(), r"^\d+\.\d+\.\d+$")


if __name__ == "__main__":
    unittest.main()

"""The contract conformance kit against the fake Python pack.

Packages examples/fake_pack the way a release would, checks its manifest,
and runs the kit on it with the fake packs' own case and model. The pack
gets no PYTHONPATH, so it must import the copy of kapsl_managed_adapter it
carries.

    cargo build -p kapsl-backend-conformance
    KAPSL_CONFORMANCE_TARGET_DIR=target/debug PYTHONPATH=integrations/managed-adapter/python/src \\
        python3 -m unittest discover -s integrations/managed-adapter/python/tests -v

Without KAPSL_CONFORMANCE_TARGET_DIR these tests are skipped. The pack's
entrypoint is a shell script, so they are skipped on Windows too.
"""

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
FAKE_PACK = HERE.parent / "examples" / "fake_pack"
CONTRACT = HERE.parents[3] / "contract"
TARGET = os.environ.get("KAPSL_CONFORMANCE_TARGET_DIR")


def manifest_checker():
    """contract/tools/check_pack_manifest.py, or None without jsonschema 4.18."""
    sys.path.insert(0, str(CONTRACT / "tools"))
    try:
        import check_pack_manifest
    except ImportError:
        return None
    finally:
        sys.path.pop(0)
    return check_pack_manifest


@unittest.skipUnless(TARGET, "set KAPSL_CONFORMANCE_TARGET_DIR to cargo's output directory")
@unittest.skipIf(os.name == "nt", "the pack's entrypoint is a shell script")
class FakePythonPackConformance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = pathlib.Path(tempfile.mkdtemp(prefix="kapsl-python-conformance-"))
        completed = subprocess.run(
            [sys.executable, str(FAKE_PACK / "package.py"), "--out", str(cls.work / "pack")],
            capture_output=True, text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stdout + completed.stderr)
        cls.manifest = cls.work / "pack" / "manifest.json"

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.work, ignore_errors=True)

    def test_the_manifest_meets_the_contract(self):
        checker = manifest_checker()
        if checker is None:
            self.skipTest("needs jsonschema 4.18 or later")
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(checker.check_pack(manifest), [])

    def test_the_pack_carries_the_base_package(self):
        files = json.loads(self.manifest.read_text(encoding="utf-8"))["files"]
        self.assertIn("bin/kapsl-fake-python-pack", files)
        for module in ("__init__", "backend", "protocol", "server"):
            self.assertIn(f"lib/kapsl_managed_adapter/{module}.py", files)

    def test_the_conformance_kit_passes(self):
        report = self.work / "report.json"
        environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        environment["KAPSL_FAKE_PYTHON"] = sys.executable
        completed = subprocess.run(
            [str(pathlib.Path(TARGET).resolve() / "kapsl-conformance"),
             "--manifest", str(self.manifest),
             "--root", str(self.work / "pack" / "root"),
             "--case", str(CONTRACT / "fakes" / "case.json"),
             "--json", str(report)],
            capture_output=True, text=True, env=environment, timeout=600,
        )
        output = completed.stdout + completed.stderr
        self.assertTrue(report.exists(), output)
        checks = json.loads(report.read_text(encoding="utf-8"))["checks"]
        failed = [check for check in checks if not check["passed"]]
        self.assertEqual(failed, [], output)
        self.assertEqual(completed.returncode, 0, output)
        ran = {check["id"] for check in checks}
        self.assertGreaterEqual(len(ran), 30, output)
        for expected in ("describe", "initialize.rejects-unknown-settings", "load", "infer", "infer.concurrent",
                         "infer-batch", "infer-stream", "cancel.stream", "cancel.unknown-fails",
                         "admission.foreign-grant-fails", "unload.releases-memory", "reload", "shutdown",
                         "protocol.clean", "elastic.waits-for-growth", "elastic.shrink", "elastic.reload"):
            self.assertIn(expected, ran)
        # The pack ran from its own files only.
        self.assertFalse(list((self.work / "pack" / "root").rglob("__pycache__")))


if __name__ == "__main__":
    unittest.main()

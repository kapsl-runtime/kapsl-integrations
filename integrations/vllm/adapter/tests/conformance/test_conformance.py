"""The contract conformance kit against the vLLM pack, with a stub Python.

Packages the adapter the way a release does (pack/package.py), with
stub_python.py as the pack's Python, checks the manifest, and runs the kit
on a tiny model directory. No GPU, no vLLM. Linux only: the adapter tracks
its children through /proc.

    cargo build -p kapsl-backend-conformance -p kapsl-vllm-adapter
    KAPSL_CONFORMANCE_TARGET_DIR=target/debug \
        python3 -m unittest discover -s integrations/vllm/adapter/tests/conformance -v

Without KAPSL_CONFORMANCE_TARGET_DIR these tests are skipped.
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
ADAPTER = HERE.parents[1]
REPOSITORY = ADAPTER.parents[2]
CONTRACT = REPOSITORY / "contract"
TARGET = os.environ.get("KAPSL_CONFORMANCE_TARGET_DIR")

# Checks this pack cannot run: batching is delegated to vLLM.
NOT_DECLARED = {"infer-batch"}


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
@unittest.skipUnless(sys.platform.startswith("linux"), "the adapter's process handling is Linux only")
class VllmPackConformance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = pathlib.Path(TARGET).resolve()
        cls.work = pathlib.Path(tempfile.mkdtemp(prefix="kapsl-vllm-conformance-"))
        completed = subprocess.run(
            [sys.executable, str(ADAPTER / "pack" / "package.py"),
             "--adapter", str(cls.target / "kapsl-vllm-adapter"),
             "--python", str(HERE / "stub_python.py"),
             "--out", str(cls.work / "pack")],
            capture_output=True, text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stdout + completed.stderr)
        cls.manifest = cls.work / "pack" / "manifest.json"
        # The case's model: a config.json and one small weight shard.
        model = cls.work / "model"
        model.mkdir()
        (model / "config.json").write_text(json.dumps(
            {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "num_hidden_layers": 2}
        ))
        (model / "model.safetensors").write_bytes(bytes(1 << 20))
        shutil.copy(HERE / "case.json", cls.work / "case.json")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.work, ignore_errors=True)

    def test_manifest_meets_the_contract(self):
        checker = manifest_checker()
        if checker is None:
            self.skipTest("needs jsonschema 4.18 or later")
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(checker.check_pack(manifest), [])

    def test_conformance_kit_passes(self):
        report = self.work / "report.json"
        environment = {key: value for key, value in os.environ.items() if key != "KAPSL_VLLM_PYTHON"}
        runtime = self.work / "runtime"
        runtime.mkdir(exist_ok=True)
        completed = subprocess.run(
            [str(self.target / "kapsl-conformance"),
             "--manifest", str(self.manifest),
             "--root", str(self.work / "pack" / "root"),
             "--case", str(self.work / "case.json"),
             "--json", str(report)],
            capture_output=True, text=True, env=environment, cwd=runtime, timeout=600,
        )
        output = completed.stdout + completed.stderr
        self.assertTrue(report.exists(), output)
        checks = json.loads(report.read_text(encoding="utf-8"))["checks"]
        failed = [check for check in checks if not check["passed"]]
        self.assertEqual(failed, [], output)
        self.assertEqual(completed.returncode, 0, output)
        ran = {check["id"] for check in checks}
        for expected in ("describe", "load", "infer", "infer.concurrent", "infer-stream",
                         "cancel.stream", "admission.foreign-grant-fails", "unload.releases-memory",
                         "reload", "shutdown", "protocol.clean"):
            self.assertIn(expected, ran)
        self.assertFalse(NOT_DECLARED & ran)


if __name__ == "__main__":
    unittest.main()

"""The contract conformance kit against the managed packs, with a stub Python.

Packages each adapter the way a release does (its pack/package.py), with
stub_python.py as the pack's Python, checks the manifest, and runs the kit
on a tiny model directory with the pack's tests/conformance/case.json. No
GPU, no vLLM, no SGLang. Linux only: the adapters track their children
through /proc.

    cargo build -p kapsl-backend-conformance -p kapsl-vllm-adapter -p kapsl-sglang-managed
    KAPSL_CONFORMANCE_TARGET_DIR=target/debug \\
        python3 -m unittest discover -s integrations/managed-adapter/tests/conformance -v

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
INTEGRATIONS = HERE.parents[2]
CONTRACT = INTEGRATIONS.parent / "contract"
TARGET = os.environ.get("KAPSL_CONFORMANCE_TARGET_DIR")

# Each pack: its crate, its adapter binary, and the environment variable
# that would point it at another Python.
PACKS = {
    "vllm": (INTEGRATIONS / "vllm" / "adapter", "kapsl-vllm-adapter", "KAPSL_VLLM_PYTHON"),
    "sglang": (INTEGRATIONS / "sglang" / "adapter", "kapsl-sglang-managed", "KAPSL_SGLANG_PYTHON"),
}
# Checks no managed pack runs: batching is delegated to the server.
NOT_DECLARED = {"infer-batch"}
# A model config both servers can size: Qwen2.5-0.5B's attention shape.
MODEL_CONFIG = {
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "hidden_size": 896,
}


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
@unittest.skipUnless(sys.platform.startswith("linux"), "the adapters' process handling is Linux only")
class ManagedPackConformance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = pathlib.Path(TARGET).resolve()
        cls.work = pathlib.Path(tempfile.mkdtemp(prefix="kapsl-managed-conformance-"))
        model = cls.work / "model"
        model.mkdir()
        (model / "config.json").write_text(json.dumps(MODEL_CONFIG))
        (model / "model.safetensors").write_bytes(bytes(1 << 20))
        for name, (crate, binary, _) in PACKS.items():
            completed = subprocess.run(
                [sys.executable, str(crate / "pack" / "package.py"),
                 "--adapter", str(cls.target / binary),
                 "--python", str(HERE / "stub_python.py"),
                 "--out", str(cls.work / name / "pack")],
                capture_output=True, text=True,
            )
            if completed.returncode != 0:
                raise RuntimeError(completed.stdout + completed.stderr)
            # The case's paths are relative to it, so it sits beside the model.
            shutil.copy(crate / "tests" / "conformance" / "case.json", cls.work / f"{name}-case.json")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.work, ignore_errors=True)

    def manifest(self, name):
        return self.work / name / "pack" / "manifest.json"

    def test_manifests_meet_the_contract(self):
        checker = manifest_checker()
        if checker is None:
            self.skipTest("needs jsonschema 4.18 or later")
        for name in PACKS:
            with self.subTest(pack=name):
                manifest = json.loads(self.manifest(name).read_text(encoding="utf-8"))
                self.assertEqual(checker.check_pack(manifest), [])

    def test_conformance_kit_passes(self):
        for name, (_, _, python_env) in PACKS.items():
            with self.subTest(pack=name):
                self.run_kit(name, python_env)

    def run_kit(self, name, python_env):
        report = self.work / f"{name}-report.json"
        environment = {key: value for key, value in os.environ.items() if key != python_env}
        runtime = self.work / name / "runtime"
        runtime.mkdir(exist_ok=True)
        completed = subprocess.run(
            [str(self.target / "kapsl-conformance"),
             "--manifest", str(self.manifest(name)),
             "--root", str(self.work / name / "pack" / "root"),
             "--case", str(self.work / f"{name}-case.json"),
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
        for expected in ("describe", "load", "kv.capabilities", "kv.topology", "infer",
                         "infer.concurrent", "infer-stream", "cancel.stream",
                         "admission.foreign-grant-fails", "unload.releases-memory",
                         "reload", "shutdown", "protocol.clean"):
            self.assertIn(expected, ran)
        self.assertFalse(NOT_DECLARED & ran)


if __name__ == "__main__":
    unittest.main()

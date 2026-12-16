"""The packaged backend: its manifest, and the contract's conformance kit.

The kit starts the pack as the engine does, on a tiny model for each task.
The pack gets no PYTHONPATH, so it must run from the files it carries; its
Python environment is the one that runs the tests.

    cargo build -p kapsl-backend-conformance
    KAPSL_CONFORMANCE_TARGET_DIR=target/debug \\
    PYTHONPATH=integrations/transformers/src:integrations/managed-adapter/python/src \\
        python3 -m unittest discover -s integrations/transformers/tests -v

Without KAPSL_CONFORMANCE_TARGET_DIR, and on Windows, the kit is skipped.
"""

import base64
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

from kapsl_transformers_adapter import identity

INTEGRATION = pathlib.Path(__file__).resolve().parents[1]
CONTRACT = INTEGRATION.parents[1] / "contract"
TARGET = os.environ.get("KAPSL_CONFORMANCE_TARGET_DIR")


def package(out, profile="cpu"):
    completed = subprocess.run(
        [sys.executable, "-B", str(INTEGRATION / "pack" / "package.py"), "--profile", profile, "--out", str(out)],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stdout + completed.stderr)
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def utf8(text):
    data = text.encode()
    return {"shape": [len(data)], "dtype": "utf8", "data_base64": base64.b64encode(data).decode()}


class PackTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = pathlib.Path(folder.name).resolve()

    def test_the_manifest_of_every_profile(self):
        sys.path.insert(0, str(CONTRACT / "tools"))
        try:
            import check_pack_manifest
        except ImportError:
            self.skipTest("needs jsonschema 4.18 or later")
        finally:
            sys.path.pop(0)
        for profile, device in identity.PROFILES.items():
            with self.subTest(profile):
                manifest = package(self.work / profile, profile)
                self.assertEqual(check_pack_manifest.check_pack(manifest), [])
                self.assertEqual(manifest["accelerator_requirements"], {"kind": device})
                self.assertEqual("minimum_driver" in manifest, device == "cuda")
                for module in ("kapsl_transformers_adapter/__main__", "kapsl_managed_adapter/server"):
                    self.assertIn(f"lib/{module}.py", manifest["files"])

    @unittest.skipUnless(TARGET, "set KAPSL_CONFORMANCE_TARGET_DIR to cargo's output directory")
    @unittest.skipIf(os.name == "nt", "the pack's entrypoint is a shell script")
    def test_the_conformance_kit_passes_for_every_task(self):
        import tiny

        package(self.work / "pack")
        (self.work / "invalid.safetensors").write_bytes(b"not a model")
        requests = {
            "embed": (tiny.embedder, {"input": utf8("w1 w2")}),
            "classify": (tiny.classifier, {"input": utf8("w1 w2")}),
            "rerank": (
                lambda path: tiny.classifier(path, labels=1),
                {"input": utf8("w1"), "additional_inputs": [{"name": "document.0", "tensor": utf8("w2 w3")}]},
            ),
        }
        self.assertEqual(set(requests), set(identity.TASKS))
        for task, (build, request) in requests.items():
            with self.subTest(task):
                build(self.work / task)
                case = self.work / f"{task}.json"
                case.write_text(
                    json.dumps(
                        {
                            "model": f"{task}/model.safetensors",
                            "invalid_model": "invalid.safetensors",
                            "devices": [{"kind": "cpu", "device_id": 0}],
                            "settings": {"max_batch_tokens": 64},
                            "model_manifest": {"format": "safetensors", "task": task},
                            "request": request,
                        }
                    ),
                    encoding="utf-8",
                )
                self.conforms(case)
        self.assertFalse(list((self.work / "pack" / "root").rglob("__pycache__")))

    def conforms(self, case):
        report = case.with_suffix(".report.json")
        environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        environment["KAPSL_TRANSFORMERS_PYTHON"] = sys.executable
        completed = subprocess.run(
            [
                str(pathlib.Path(TARGET).resolve() / "kapsl-conformance"),
                *("--manifest", str(self.work / "pack" / "manifest.json")),
                *("--root", str(self.work / "pack" / "root")),
                *("--case", str(case)),
                *("--json", str(report)),
            ],
            capture_output=True,
            text=True,
            env=environment,
            timeout=600,
        )
        output = completed.stdout + completed.stderr
        self.assertTrue(report.exists(), output)
        checks = json.loads(report.read_text(encoding="utf-8"))["checks"]
        self.assertEqual([check for check in checks if not check["passed"]], [], output)
        self.assertEqual(completed.returncode, 0, output)
        ran = {check["id"] for check in checks}
        for expected in (
            "describe",
            "initialize.rejects-unknown-settings",
            "load.invalid-model-fails",
            "planned-memory.allocates-nothing",
            "infer",
            "infer.concurrent",
            "cancel.finished-succeeds",
            "cancel.unknown-fails",
            "unload.releases-memory",
            "reload",
            "shutdown",
            "protocol.clean",
        ):
            self.assertIn(expected, ran)


if __name__ == "__main__":
    unittest.main()

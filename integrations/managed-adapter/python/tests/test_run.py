"""`run` as the engine starts it: a process with the protocol on its stdin
and stdout."""

import json
import os
import pathlib
import subprocess
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
PYTHON = HERE.parent
FAKE = PYTHON / "examples" / "fake_pack" / "kapsl_fake_python_pack.py"
OWNER = {"instance_id": "run-1", "model_id": 3, "replica_id": 1}
INITIALIZE = {
    "method": "initialize",
    "config": {
        "backend": "fake-python",
        "profile": "cpu",
        "pack_version": "0.1.0",
        "devices": [{"kind": "cpu", "device_id": 0}],
        "manifest": {},
        "options": {},
        "kv_connection": None,
    },
}


def frames(*bodies):
    lines = [
        json.dumps({"protocol_version": 1, "owner": OWNER, "id": index + 1, "body": body})
        for index, body in enumerate(bodies)
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def start(script=FAKE, arguments=("--kapsl-managed-protocol=1",), data=b""):
    environment = {**os.environ, "PYTHONPATH": str(PYTHON / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run(
        [sys.executable, str(script), *arguments], input=data, capture_output=True, env=environment, timeout=60
    )


def bodies(completed):
    return [json.loads(line)["body"] for line in completed.stdout.splitlines()]


class Run(unittest.TestCase):
    def test_any_other_command_line_is_refused(self):
        for arguments in (
            (),
            ("--kapsl-managed-protocol=2",),
            ("--kapsl-managed-protocol=1", "extra"),
            # A launcher puts the profile first.
            ("--kapsl-managed-protocol=1", "--kapsl-pack-profile=cpu-container"),
            ("--kapsl-pack-profile=cpu-container",),
            ("--kapsl-pack-profile=", "--kapsl-managed-protocol=1"),
            ("--kapsl-pack-profile=cpu container", "--kapsl-managed-protocol=1"),
            ("--kapsl-pack-profile=" + "a" * 129, "--kapsl-managed-protocol=1"),
        ):
            with self.subTest(arguments=arguments):
                completed = start(arguments=arguments)
                self.assertEqual(completed.returncode, 2)
                self.assertEqual(completed.stdout, b"")
                self.assertIn(b"usage:", completed.stderr)

    def test_a_launcher_names_the_pack_that_starts_the_backend(self):
        # The pack that runs this one in its container image starts this
        # backend, and the engine knows it by that pack's profile.
        arguments = ("--kapsl-pack-profile=cpu-container", "--kapsl-managed-protocol=1")
        named = {**INITIALIZE, "config": {**INITIALIZE["config"], "profile": "cpu-container"}}
        completed = start(arguments=arguments, data=frames({"method": "describe"}, named, {"method": "shutdown"}))
        self.assertEqual(completed.returncode, 0, completed.stderr)
        answered = bodies(completed)
        self.assertEqual([body["kind"] for body in answered], ["descriptor", "ack", "ack"])
        self.assertEqual(answered[0]["descriptor"]["profile"], "cpu-container")
        # It is no longer the pack it was installed from.
        completed = start(arguments=arguments, data=frames({"method": "describe"}, INITIALIZE))
        refused = bodies(completed)[1]
        self.assertEqual(refused["kind"], "error", refused)
        self.assertIn("fake-python/cpu-container", json.dumps(refused))

    def test_shutdown_is_acknowledged_and_the_process_exits_cleanly(self):
        completed = start(data=frames({"method": "describe"}, INITIALIZE, {"method": "shutdown"}))
        self.assertEqual(completed.returncode, 0, completed.stderr)
        answered = bodies(completed)
        self.assertEqual([body["kind"] for body in answered], ["descriptor", "ack", "ack"])
        self.assertEqual(answered[0]["descriptor"]["backend"], "fake-python")
        for line in completed.stdout.splitlines():
            self.assertEqual(json.loads(line)["owner"], OWNER)

    def test_the_end_of_input_ends_the_process_cleanly(self):
        completed = start(data=frames({"method": "describe"}))
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual([body["kind"] for body in bodies(completed)], ["descriptor"])

    def test_a_frame_that_cannot_be_read_ends_the_process_with_status_4(self):
        completed = start(data=frames({"method": "describe"}) + b"not a frame\n")
        self.assertEqual(completed.returncode, 4)
        self.assertEqual([body["kind"] for body in bodies(completed)], ["descriptor"])
        self.assertIn(b"malformed managed frame", completed.stderr)

    def test_what_the_backend_writes_to_stdout_goes_to_stderr(self):
        completed = start(HERE / "noisy_pack.py", data=frames(INITIALIZE, {"method": "shutdown"}))
        self.assertEqual(completed.returncode, 0, completed.stderr)
        # Every line on stdout is a frame.
        self.assertEqual([body["kind"] for body in bodies(completed)], ["ack", "ack"])
        self.assertIn(b"printed to stdout", completed.stderr)
        self.assertIn(b"written to descriptor 1", completed.stderr)

    def test_an_unknown_setting_is_refused(self):
        unknown = json.loads(json.dumps(INITIALIZE))
        unknown["config"]["options"] = {"chunk_delay_ms": 1, "surprise": True}
        completed = start(data=frames(unknown, {"method": "shutdown"}))
        (refused, acknowledged) = bodies(completed)
        self.assertEqual(refused["error"]["code"], "invalid_argument")
        self.assertIn("surprise", refused["error"]["message"])
        self.assertEqual(acknowledged, {"kind": "ack"})


if __name__ == "__main__":
    unittest.main()

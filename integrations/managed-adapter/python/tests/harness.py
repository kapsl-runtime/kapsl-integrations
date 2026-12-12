"""Runs `serve` on a thread and talks to it over pipes, as the engine does.

Also a small backend whose behaviour a test picks through the request's
text: `hello` echoes, `wait` runs until cancelled, and so on. Loading the
model `slow` never finishes by itself.
"""

import asyncio
import json
import os
import threading
import time

from kapsl_managed_adapter import (
    BatchingMode,
    BatchingPolicy,
    Capabilities,
    Descriptor,
    Failure,
    Health,
    ManagedBackend,
    MemoryClass,
    MemoryDomain,
    MemoryReport,
    Metrics,
    ModelInfo,
    ResultItem,
    TensorDtype,
    TensorPacket,
    serve,
)
from kapsl_managed_adapter.server import _FdReader

OWNER = {"instance_id": "test-1", "model_id": 1, "replica_id": 0}
TIMEOUT = 10.0


def tensor(text):
    return TensorPacket.utf8(text).to_json()


def request(request_id, text="hello", max_new_tokens=None):
    metadata = None if max_new_tokens is None else {"max_new_tokens": max_new_tokens}
    return {
        "request_id": request_id,
        "input": {"kind": "tensors", "request": {"input": tensor(text), "metadata": metadata}},
    }


def grant(*request_ids, name="grant"):
    return {"grant_id": name, "request_ids": list(request_ids), "limits": {"allocations": []}}


def infer(request_id, text="hello", method="infer", **options):
    return {"method": method, "request": request(request_id, text, **options), "admission": grant(request_id)}


INITIALIZE = {
    "method": "initialize",
    "config": {
        "backend": "test",
        "profile": "cpu",
        "pack_version": "0.0.1",
        "devices": [{"kind": "cpu", "device_id": 0}],
        "manifest": {},
        "options": {},
        "kv_connection": None,
    },
}
LOAD = {"method": "load", "model_path": "model", "admission": grant()}


class TestBackend(ManagedBackend):
    """Echoes, with the faults and delays the loop's tests need."""

    __test__ = False  # not a test case

    def __init__(self, **capabilities):
        declared = {"batching": True, "streaming": True, "cancellation": True, "concurrent_inference": True}
        declared.update(capabilities)
        self.capabilities = Capabilities(**declared)
        self.calls = []
        self.loaded = False
        self.sinks = {}
        self.release = threading.Event()
        self.loading = threading.Event()

    def descriptor(self):
        return Descriptor.for_pack(
            backend="test",
            profile="cpu",
            pack_version="0.0.1",
            formats=["test"],
            tasks=["generate"],
            capabilities=self.capabilities,
        )

    async def initialize(self, owner, config):
        self.calls.append("initialize")
        self.owner = owner
        if config.options.get("fail"):
            raise Failure.invalid_argument("told to fail")

    async def planned_memory(self, model_path):
        if model_path == "bad-report":
            return {"allocations": []}
        if model_path == "duplicate":
            row = MemoryReport.single("a", MemoryDomain.host(), MemoryClass.PERSISTENT_WEIGHTS, 1).allocations[0]
            return MemoryReport((row, row))
        return MemoryReport.single("weights", MemoryDomain.host(), MemoryClass.PERSISTENT_WEIGHTS, 4096)

    async def planned_request_memory(self, request):
        return MemoryReport()

    async def load(self, model_path, admission):
        self.calls.append("load")
        if model_path == "missing":
            raise Failure.invalid_argument("no such model")
        if model_path == "slow":
            # Until the loop stops it.
            self.loading.set()
            await asyncio.Event().wait()
        self.loaded = True

    async def _run(self, request, cancel):
        text = request.tensors().input.text()
        if text == "wait":
            # Until the engine cancels.
            await cancel.wait()
            raise Failure.cancelled()
        if text == "held":
            # Until the test releases it; ignores cancellation.
            await asyncio.get_running_loop().run_in_executor(None, self.release.wait)
        if text == "stuck":
            # Ignores cancellation and the backend's shutdown.
            await asyncio.Event().wait()
        if text == "boom":
            raise RuntimeError("the model exploded")
        if text == "wrong-type":
            return "not a tensor"
        if text == "bad-tensor":
            return TensorPacket((3,), TensorDtype.UTF8, b"toolong")
        if text == "huge":
            return TensorPacket((7 << 20,), TensorDtype.UINT8, bytes(7 << 20))
        return request.tensors().input

    async def infer(self, request, admission, cancel):
        self.calls.append(f"infer:{request.request_id}")
        return await self._run(request, cancel)

    async def infer_batch(self, requests, admission, cancel):
        results = [ResultItem(item.request_id, await self._run(item, token)) for item, token in zip(requests, cancel)]
        if requests[0].tensors().input.text() == "reversed":
            results.reverse()
        return results

    async def infer_stream(self, request, admission, sink, cancel):
        self.sinks[request.request_id] = sink
        tensors = request.tensors()
        text = tensors.input.text()
        chunks = 3
        if tensors.metadata is not None and tensors.metadata.max_new_tokens is not None:
            chunks = tensors.metadata.max_new_tokens
        for index in range(chunks):
            if cancel.is_cancelled:
                raise Failure.cancelled()
            if text == "fail-after-two" and index == 2:
                raise Failure.backend_error("the stream broke")
            if text == "wrong-chunk":
                sink.send("not a tensor")
            sink.send(tensors.input)
            await asyncio.sleep(0.01)

    async def actual_memory(self):
        if not self.loaded:
            return MemoryReport()
        return MemoryReport.single("weights", MemoryDomain.host(), MemoryClass.PERSISTENT_WEIGHTS, 4096)

    async def metrics(self):
        return Metrics()

    async def model_info(self):
        return ModelInfo(("input",), ("output",), ((-1,),), ((-1,),))

    def batching_policy(self):
        return BatchingPolicy(BatchingMode.REQUEST_COALESCING, 8)

    async def health(self):
        return Health(True)

    async def unload(self):
        self.calls.append("unload")
        self.loaded = False

    async def shutdown(self):
        self.calls.append("shutdown")
        self.release.set()


class Adapter:
    """`serve(backend)` on a thread, with a pipe in each direction."""

    def __init__(self, backend):
        self.backend = backend
        command_read, command_write = os.pipe()
        response_read, response_write = os.pipe()
        self._commands = os.fdopen(command_write, "wb")
        self._responses = os.fdopen(response_read, "rb")
        self._next_id = 0
        self._arrived = []
        self._ready = threading.Condition()
        self._closed = False
        self.end = None

        self._command_read = command_read

        def run():
            # The reader `run` uses: a buffered file's lock would be held by
            # the loop's reader thread while it waits for the next command.
            writer = os.fdopen(response_write, "wb")
            try:
                self.end = serve(backend, _FdReader(command_read), writer)
            finally:
                writer.close()

        def collect():
            for line in self._responses:
                with self._ready:
                    self._arrived.append(json.loads(line))
                    self._ready.notify_all()
            with self._ready:
                self._closed = True
                self._ready.notify_all()

        self._thread = threading.Thread(target=run, daemon=True)
        self._collector = threading.Thread(target=collect, daemon=True)
        self._thread.start()
        self._collector.start()

    def write(self, data):
        self._commands.write(data)
        self._commands.flush()

    def send(self, body, owner=OWNER, command_id=None, protocol_version=1):
        """Writes one command; returns its id."""
        if command_id is None:
            self._next_id += 1
            command_id = self._next_id
        frame = {"protocol_version": protocol_version, "owner": owner, "id": command_id, "body": body}
        self.write((json.dumps(frame) + "\n").encode("utf-8"))
        return command_id

    def frames(self):
        """Every response so far, in arrival order."""
        with self._ready:
            return list(self._arrived)

    def receive(self, command_id, count=1, timeout=TIMEOUT):
        """The first `count` response bodies to `command_id`."""
        deadline = time.monotonic() + timeout
        with self._ready:
            while True:
                found = [frame["body"] for frame in self._arrived if frame["id"] == command_id]
                if len(found) >= count:
                    return found[:count]
                left = deadline - time.monotonic()
                if left <= 0 or self._closed:
                    raise AssertionError(
                        f"{len(found)} of {count} responses to command {command_id}; arrived: {self._arrived}"
                    )
                self._ready.wait(left)

    def call(self, body, **options):
        return self.receive(self.send(body, **options))[0]

    def position(self, command_id, kind=None):
        """Where the (last) response to `command_id` sits in arrival order."""
        for index, frame in reversed(list(enumerate(self.frames()))):
            if frame["id"] == command_id and (kind is None or frame["body"]["kind"] == kind):
                return index
        raise AssertionError(f"no response to command {command_id}")

    def ready(self):
        """Initializes and loads; returns self."""
        assert self.call(INITIALIZE) == {"kind": "ack"}
        assert self.call(LOAD) == {"kind": "ack"}
        return self

    def close(self):
        """Closes the adapter's stdin and waits for the loop to end."""
        self._commands.close()
        end = self.join()
        if self._command_read is not None:
            os.close(self._command_read)
            self._command_read = None
        self._responses.close()
        return end

    def join(self):
        self._thread.join(TIMEOUT)
        assert not self._thread.is_alive(), "serve did not return"
        self._collector.join(TIMEOUT)
        return self.end

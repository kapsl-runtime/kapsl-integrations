"""A complete managed backend on kapsl_managed_adapter: the fake echo model.

It serves the same fake model as the Rust fake packs in contract/fakes: the
"model" is a small JSON file, inference echoes the input tensor, and a
stream sends copies of it. The conformance kit checks it in CI, so it is
also the shortest working example of a Python pack.

The engine starts the pack's entrypoint (launcher.sh, installed as
bin/kapsl-fake-python-pack), which starts this file.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Optional, Sequence

from kapsl_managed_adapter import (
    Admission,
    BatchingMode,
    BatchingPolicy,
    Cancellation,
    Capabilities,
    Descriptor,
    Failure,
    Health,
    Initialize,
    InstanceIdentity,
    ManagedBackend,
    MemoryClass,
    MemoryDomain,
    MemoryReport,
    Metrics,
    ModelInfo,
    Output,
    Request,
    ResultItem,
    StreamSink,
    pack_profile,
    run,
)

BACKEND = "fake-python"
PROFILE = "cpu"
PACK_VERSION = "0.1.0"
FORMATS = ("kapsl-fake",)
MODEL_TYPES = ("fake-echo",)
TASKS = ("generate",)
CAPABILITIES = Capabilities(
    batching=True,
    streaming=True,
    cancellation=True,
    memory_reporting=True,
    concurrent_inference=True,
)
MAX_BATCH = 8

# The pack's settings and their defaults. The manifest's settings schema
# (package.py) declares the same two.
DEFAULT_SETTINGS = {
    # Pause after each streamed chunk.
    "chunk_delay_ms": 5,
    # Chunks per stream when the request does not set `max_new_tokens`.
    "stream_chunks": 3,
}


def read_model(model_path: str) -> Dict[str, Any]:
    """The fake model file: {"kapsl_fake_model": 1, "output_name", "weight_bytes"}."""
    try:
        with open(model_path, "rb") as file:
            model = json.load(file)
    except OSError as error:
        raise Failure.invalid_argument(f"read model {model_path}: {error}") from None
    except ValueError as error:
        raise Failure.invalid_argument(f"{model_path} is not a fake model: {error}") from None
    weight_bytes = model.get("weight_bytes") if isinstance(model, dict) else None
    if (
        not isinstance(model, dict)
        or set(model) != {"kapsl_fake_model", "output_name", "weight_bytes"}
        or model["kapsl_fake_model"] != 1
        or not isinstance(model["output_name"], str)
        or not model["output_name"]
        or isinstance(weight_bytes, bool)
        or not isinstance(weight_bytes, int)
        or weight_bytes < 0
    ):
        raise Failure.invalid_argument(f"{model_path} is not a version 1 fake model")
    return model


class FakeBackend(ManagedBackend):
    def __init__(self, profile: str = PROFILE) -> None:
        # The profile of the pack that started this process. Another pack may
        # start this backend: the one that runs it in its container image.
        self._profile = profile
        self._owner: Optional[InstanceIdentity] = None
        self._settings = dict(DEFAULT_SETTINGS)
        self._model: Optional[Dict[str, Any]] = None
        self._running = 0
        self._requests_total = 0
        self._errors_total = 0

    def descriptor(self) -> Descriptor:
        return Descriptor.for_pack(
            backend=BACKEND,
            profile=self._profile,
            pack_version=PACK_VERSION,
            formats=FORMATS,
            model_types=MODEL_TYPES,
            tasks=TASKS,
            capabilities=CAPABILITIES,
        )

    async def initialize(self, owner: InstanceIdentity, config: Initialize) -> None:
        if (config.backend, config.profile, config.pack_version) != (BACKEND, self._profile, PACK_VERSION):
            raise Failure.invalid_argument(f"this adapter is {BACKEND}/{self._profile} {PACK_VERSION}")
        if any(device.kind != "cpu" for device in config.devices):
            raise Failure.invalid_argument("this pack runs on cpu only")
        settings = dict(DEFAULT_SETTINGS)
        for key, value in config.options.items():
            # A setting the pack does not declare is refused, never ignored.
            if key not in settings:
                raise Failure.invalid_argument(f"pack settings: unknown setting `{key}`")
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise Failure.invalid_argument(f"pack settings: {key} must be a non-negative integer")
            settings[key] = value
        self._owner = owner
        self._settings = settings

    def _allocation_id(self, part: str) -> str:
        owner = self._owner
        assert owner is not None, "the loop calls initialize first"
        return f"{BACKEND}:{owner.model_id}:{owner.replica_id}:{part}"

    def _weights(self, model: Dict[str, Any]) -> MemoryReport:
        return MemoryReport.single(
            self._allocation_id("weights"), MemoryDomain.host(), MemoryClass.PERSISTENT_WEIGHTS, model["weight_bytes"]
        )

    async def planned_memory(self, model_path: str) -> MemoryReport:
        return self._weights(read_model(model_path))

    async def planned_request_memory(self, request: Request) -> MemoryReport:
        tensors = request.tensors()
        size = len(tensors.input.data) + sum(len(extra.tensor.data) for extra in tensors.additional_inputs)
        return MemoryReport.single(
            self._allocation_id(f"request:{request.request_id}"),
            MemoryDomain.host(),
            MemoryClass.REQUEST_TRANSIENT,
            size,
        )

    async def load(self, model_path: str, admission: Admission) -> None:
        model = read_model(model_path)
        if self._weights(model).total_bytes() > admission.limits.total_bytes():
            raise Failure.resource_exhausted("the model needs more memory than the grant admits")
        self._model = model

    def _begin(self, cancel: Cancellation) -> None:
        self._requests_total += 1
        if cancel.is_cancelled:
            self._errors_total += 1
            raise Failure.cancelled()

    async def infer(self, request: Request, admission: Admission, cancel: Cancellation) -> Output:
        tensors = request.tensors()
        self._begin(cancel)
        return tensors.input

    async def infer_batch(
        self, requests: Sequence[Request], admission: Admission, cancel: Sequence[Cancellation]
    ) -> Sequence[ResultItem]:
        results = []
        for request, cancelled in zip(requests, cancel):
            tensors = request.tensors()
            self._begin(cancelled)
            results.append(ResultItem(request.request_id, tensors.input))
        return results

    async def infer_stream(
        self, request: Request, admission: Admission, sink: StreamSink, cancel: Cancellation
    ) -> None:
        tensors = request.tensors()
        metadata = tensors.metadata
        chunks = self._settings["stream_chunks"]
        if metadata is not None and metadata.max_new_tokens is not None:
            chunks = metadata.max_new_tokens
        self._requests_total += 1
        self._running += 1
        try:
            for _ in range(chunks):
                if cancel.is_cancelled:
                    self._errors_total += 1
                    raise Failure.cancelled()
                sink.send(tensors.input)
                await asyncio.sleep(self._settings["chunk_delay_ms"] / 1000)
        finally:
            self._running -= 1

    async def actual_memory(self) -> MemoryReport:
        return MemoryReport() if self._model is None else self._weights(self._model)

    async def metrics(self) -> Metrics:
        return Metrics(
            memory_usage=0 if self._model is None else self._model["weight_bytes"],
            queue_depth=self._running,
            error_rate=self._errors_total / self._requests_total if self._requests_total else 0.0,
        )

    async def model_info(self) -> ModelInfo:
        if self._model is None:
            raise Failure.not_ready("no model is loaded")
        return ModelInfo(
            input_names=("input",),
            output_names=(self._model["output_name"],),
            input_shapes=((-1,),),
            output_shapes=((-1,),),
            framework="kapsl-fake",
            model_version=PACK_VERSION,
            peak_concurrency=MAX_BATCH,
        )

    def batching_policy(self) -> BatchingPolicy:
        return BatchingPolicy(BatchingMode.REQUEST_COALESCING, max_requests=MAX_BATCH)

    async def health(self) -> Health:
        return Health(True)

    async def unload(self) -> None:
        self._model = None

    async def shutdown(self) -> None:
        self._model = None


if __name__ == "__main__":
    run(FakeBackend(pack_profile(PROFILE)))

"""The abstract class every Python managed backend implements."""

from __future__ import annotations

import abc
import asyncio
import threading
from typing import Any, Awaitable, List, Mapping, Sequence, Tuple, TypeVar

from ._out import StreamSink
from .memory import Admission, ElasticAllocation, MemoryReport
from .protocol import Descriptor, Failure, Initialize, InstanceIdentity, Output, Request, ResultItem
from .reports import BatchingPolicy, Health, Metrics, ModelInfo

T = TypeVar("T")


class Cancellation:
    """Set when the engine cancels a request, and on shutdown.

    `is_cancelled` is safe to read from any thread, so blocking work on an
    executor can poll it. Coroutines can await `wait`, or run a call under
    `until_cancelled`.
    """

    def __init__(self) -> None:
        self._flag = threading.Event()
        self._lock = threading.Lock()
        self._waiters: List[Tuple[asyncio.AbstractEventLoop, "asyncio.Future[None]"]] = []

    @property
    def is_cancelled(self) -> bool:
        return self._flag.is_set()

    def raise_if_cancelled(self) -> None:
        """Raises the `cancelled` failure once the request is cancelled."""
        if self._flag.is_set():
            raise Failure.cancelled()

    async def wait(self) -> None:
        """Returns once the request is cancelled."""
        loop = asyncio.get_running_loop()
        future: "asyncio.Future[None]" = loop.create_future()
        entry = (loop, future)
        with self._lock:
            if self._flag.is_set():
                return
            self._waiters.append(entry)
        try:
            await future
        finally:
            with self._lock:
                if entry in self._waiters:
                    self._waiters.remove(entry)

    async def until_cancelled(self, call: Awaitable[T]) -> T:
        """Awaits `call`. If the request is cancelled first, stops `call` and
        raises the `cancelled` failure."""
        work = asyncio.ensure_future(call)
        watch = asyncio.ensure_future(self.wait())
        try:
            await asyncio.wait((work, watch), return_when=asyncio.FIRST_COMPLETED)
            if work.done():
                return work.result()
            raise Failure.cancelled()
        finally:
            for task in (work, watch):
                if not task.done():
                    task.cancel()

    def cancel(self) -> None:
        """Called by the loop."""
        with self._lock:
            self._flag.set()
            waiters, self._waiters = self._waiters, []
        for loop, future in waiters:
            try:
                loop.call_soon_threadsafe(_resolve, future)
            except RuntimeError:
                # The waiter's loop is closed.
                pass


def _resolve(future: "asyncio.Future[None]") -> None:
    if not future.done():
        future.set_result(None)


class ManagedBackend(abc.ABC):
    """What one managed backend does.

    Subclass it, implement every abstract method, and pass an instance to
    `run`. The loop refuses to start a backend whose descriptor is invalid,
    whose methods are not coroutines, or that declares a capability without
    implementing its method.

    The loop calls a method only in a state where the contract allows it,
    and only after the command validated. A method fails a call by raising
    `Failure` with the code to report; any other exception is reported as
    `backend_error` and logged to stderr. What a method returns is checked:
    a value of the wrong type is reported as `backend_error`.

    Methods are coroutines so the loop keeps reading commands, cancellation
    above all, while a load or an inference runs. Run blocking work on an
    executor (`loop.run_in_executor`), never directly in a method.

    Methods for optional capabilities have defaults that answer
    `unsupported`; a backend that declares the capability overrides them.
    """

    @abc.abstractmethod
    def descriptor(self) -> Descriptor:
        """What the pack is. Must agree with its signed manifest."""

    @abc.abstractmethod
    async def initialize(self, owner: InstanceIdentity, config: Initialize) -> None:
        """Binds devices, the model package's manifest and the pack settings.

        `owner` is the model, replica and instance this process serves;
        memory report allocation ids should include it. Refuse a setting the
        pack does not declare. Must not allocate model or device memory.
        """

    @abc.abstractmethod
    async def planned_memory(self, model_path: str) -> MemoryReport:
        """What loading the model needs. Must not allocate it."""

    @abc.abstractmethod
    async def planned_request_memory(self, request: Request) -> MemoryReport:
        """What serving one request needs. Must not allocate it."""

    @abc.abstractmethod
    async def load(self, model_path: str, admission: Admission) -> None:
        """Loads the model inside the admitted memory."""

    @abc.abstractmethod
    async def infer(self, request: Request, admission: Admission, cancel: Cancellation) -> Output:
        """One request. Raises the `cancelled` failure promptly once `cancel`
        is set. Returns a TensorPacket for a tensor request and an
        OpenAiWireResponse for an OpenAI wire request."""

    async def infer_batch(
        self, requests: Sequence[Request], admission: Admission, cancel: Sequence[Cancellation]
    ) -> Sequence[ResultItem]:
        """A batch; results keep the input order and request ids. Needs the
        `batching` capability."""
        raise Failure.unsupported("this backend does not implement infer_batch")

    async def infer_stream(
        self, request: Request, admission: Admission, sink: StreamSink, cancel: Cancellation
    ) -> None:
        """A streamed request. Outputs go to `sink`; the loop numbers them
        and sends the end event when this returns or raises. Raises the
        `cancelled` failure promptly once `cancel` is set. Needs the
        `streaming` capability."""
        raise Failure.unsupported("this backend does not implement infer_stream")

    @abc.abstractmethod
    async def actual_memory(self) -> MemoryReport:
        """The memory held now. Empty once the model is unloaded."""

    async def memory_demand(self) -> Sequence[ElasticAllocation]:
        """What the loaded model's elastic allocations hold and could use.
        Must answer at once, also while inference runs. Called only while a
        model is loaded and the model package turned elastic memory on; the
        loop answers the other cases. Needs the `elastic_memory` capability."""
        raise Failure.unsupported("this backend does not implement memory_demand")

    async def resize_memory(self, admission: Admission) -> MemoryReport:
        """Replaces the loaded model's grant and returns the memory held
        then, which must be inside it. May run beside inference, and no
        request may fail because of it.

        A larger grant is a permission: prove that a step fits before work
        relies on it. For a smaller one, wait for the device work that uses
        the memory, and release it. Raise the `resource_exhausted` failure,
        keeping what is held, when the backend cannot follow. Called like
        `memory_demand`, one call at a time, and never beside `unload`. Needs
        the `elastic_memory` capability."""
        raise Failure.unsupported("this backend does not implement resize_memory")

    @abc.abstractmethod
    async def metrics(self) -> Metrics:
        ...

    @abc.abstractmethod
    async def model_info(self) -> ModelInfo:
        ...

    @abc.abstractmethod
    def batching_policy(self) -> BatchingPolicy:
        """Who batches. Not a coroutine: it must not block."""

    async def kv_capabilities(self) -> Mapping[str, Any]:
        """The backend's KV capabilities, as kapsl-kv-abi's JSON. Needs the
        `kv_participation` capability."""
        raise Failure.unsupported("this backend does not implement kv_capabilities")

    async def kv_topology(self) -> Mapping[str, Any]:
        """The loaded model's KV topology, as kapsl-kv-abi's JSON. Needs the
        `kv_participation` capability. Keep this answer, unsupported, for a
        pool that is opaque to the engine and for a backend whose KV
        participant registers the layout itself."""
        raise Failure.unsupported("this backend does not implement kv_topology")

    @abc.abstractmethod
    async def health(self) -> Health:
        """Whether the backend serves, and why not."""

    @abc.abstractmethod
    async def unload(self) -> None:
        """Releases the model's memory. Called after running inference
        finished. A failure must leave the memory reported."""

    @abc.abstractmethod
    async def shutdown(self) -> None:
        """Releases everything, including child processes. Called once, in
        any state, after running requests were cancelled."""

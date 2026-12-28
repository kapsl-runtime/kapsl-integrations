"""The command loop: reading frames, checking them, running the backend's
methods as tasks and writing the responses.

The loop keeps the protocol's rules, so a backend never sees a command that
breaks them:

- the first command binds the process to one owner; commands for another
  owner are refused;
- a command id is used once;
- commands are checked against the lifecycle (`initialize`, `load`,
  inference, `unload`, `shutdown`) before the backend is called;
- request ids are engine-issued and never reused; `cancel` returns once the
  named requests have sent their terminal response; cancelling a finished
  request succeeds and an unknown one fails;
- stream chunks are numbered from zero and followed by exactly one end
  event;
- `unload` waits until running inference has finished;
- `shutdown`, or the engine closing stdin, cancels running requests and then
  shuts the backend down.

A frame that cannot be read ends the loop: the protocol has no way to
answer a message it cannot attribute.
"""

from __future__ import annotations

import asyncio
import enum
import inspect
import os
import re
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from typing import Any, Awaitable, BinaryIO, Callable, Dict, List, Mapping, NoReturn, Optional, Sequence, Set

from ._json import ProtocolError
from ._out import Out, StreamSink, log
from ._state import ID_WINDOW, IdWindow, Lifecycle, Requests
from .backend import ManagedBackend
from .memory import Admission, ElasticAllocation, MemoryReport
from .openai import OpenAiWireRequest, OpenAiWireResponse
from .protocol import (
    MAX_FRAME_BYTES,
    Command,
    Descriptor,
    Envelope,
    ErrorCode,
    Failure,
    InstanceIdentity,
    Method,
    Output,
    Request,
    Response,
    ResultItem,
    decode_command,
)
from .reports import BatchingPolicy, Health, Metrics, ModelInfo
from .tensor import TensorPacket

# The only argument the engine starts a managed adapter with.
PROTOCOL_ARGUMENT = "--kapsl-managed-protocol=1"
# What a pack's launcher may put before it, followed by a profile: the profile
# of the pack that starts the adapter, when that is another pack than the one
# the adapter was installed from. A pack that runs a pack in its container
# image starts that pack's adapter, and the engine knows the adapter by the
# profile of the pack it started.
PACK_PROFILE_ARGUMENT = "--kapsl-pack-profile="
# What the pack manifest's schema takes as a profile.
_PROFILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/+-]{0,127}")

# How long shutdown waits for cancelled requests to send their terminal
# responses after the backend shut down.
SHUTDOWN_DRAIN_SECONDS = 5.0
# How long a command that is still running after that has to answer once it
# was stopped.
SETTLE_SECONDS = 1.0
# How long the process may take to exit once the loop has ended.
EXIT_GRACE_SECONDS = 5.0

# The backend methods that must be coroutine functions.
_COROUTINES = (
    "initialize",
    "planned_memory",
    "planned_request_memory",
    "load",
    "infer",
    "infer_batch",
    "infer_stream",
    "actual_memory",
    "memory_demand",
    "resize_memory",
    "metrics",
    "model_info",
    "kv_capabilities",
    "kv_topology",
    "health",
    "unload",
    "shutdown",
)
# The method each optional capability needs.
_CAPABILITY_METHODS = (
    ("batching", "infer_batch"),
    ("streaming", "infer_stream"),
    ("kv_participation", "kv_capabilities"),
    ("kv_participation", "kv_topology"),
    ("elastic_memory", "memory_demand"),
    ("elastic_memory", "resize_memory"),
)


class ServeEndKind(enum.Enum):
    # The engine sent `shutdown`.
    SHUTDOWN = "shutdown"
    # The engine closed stdin.
    HOST_CLOSED = "host_closed"
    # A frame could not be read, or the backend is not a valid one.
    PROTOCOL_ERROR = "protocol_error"


@dataclass(frozen=True)
class ServeEnd:
    """Why `serve` returned."""

    kind: ServeEndKind
    message: str = ""

    @property
    def exit_code(self) -> int:
        return 4 if self.kind is ServeEndKind.PROTOCOL_ERROR else 0


def check_backend(backend: Any) -> Descriptor:
    """The backend's descriptor, once the backend passed the checks `serve`
    makes before it reads a command. Raises TypeError or ValueError."""
    if not isinstance(backend, ManagedBackend):
        raise TypeError(f"{type(backend).__name__} does not subclass ManagedBackend")
    name = type(backend).__name__
    for method in _COROUTINES:
        if not inspect.iscoroutinefunction(getattr(backend, method)):
            raise TypeError(f"{name}.{method} must be a coroutine function (async def)")
    for method in ("descriptor", "batching_policy"):
        if inspect.iscoroutinefunction(getattr(backend, method)):
            raise TypeError(f"{name}.{method} must not be a coroutine function")
    descriptor = backend.descriptor()
    if not isinstance(descriptor, Descriptor):
        raise TypeError(f"{name}.descriptor returned {type(descriptor).__name__}, not Descriptor")
    descriptor.validate()
    for capability, method in _CAPABILITY_METHODS:
        declared = getattr(descriptor.capabilities, capability)
        if declared and getattr(type(backend), method) is getattr(ManagedBackend, method):
            raise ValueError(f"the descriptor declares {capability} but {name} does not implement {method}")
    return descriptor


def _named_profile(arguments: Sequence[str]) -> Optional[str]:
    """The profile a launcher named on a command line that starts the
    protocol, or None if it named none. Raises ValueError for a command line
    that does not start the protocol."""
    arguments = list(arguments)
    if arguments == [PROTOCOL_ARGUMENT]:
        return None
    if len(arguments) == 2 and arguments[1] == PROTOCOL_ARGUMENT and arguments[0].startswith(PACK_PROFILE_ARGUMENT):
        profile = arguments[0][len(PACK_PROFILE_ARGUMENT):]
        if _PROFILE.fullmatch(profile):
            return profile
    raise ValueError("the command line does not start the protocol")


def pack_profile(own: str, argv: Optional[Sequence[str]] = None) -> str:
    """The profile of the pack that started this process: the one its
    launcher named with `--kapsl-pack-profile=`, and `own`, the profile the
    adapter was installed with, when it named none. The backend describes
    itself with it and expects it at initialize."""
    try:
        named = _named_profile(sys.argv[1:] if argv is None else argv)
    except ValueError:
        # `run` refuses a command line that does not start the protocol.
        return own
    return own if named is None else named


def run(backend: ManagedBackend, argv: Optional[Sequence[str]] = None) -> NoReturn:
    """Checks the command line, serves the protocol on stdin and stdout, and
    exits the process. Call it last in `main`.

    Anything else the process writes to stdout (a `print`, a C library's
    banner) is sent to stderr, where logs belong, so it cannot corrupt a
    frame.
    """
    try:
        _named_profile(sys.argv[1:] if argv is None else argv)
    except ValueError:
        print(f"usage: {sys.argv[0]} {PROTOCOL_ARGUMENT}", file=sys.stderr)
        raise SystemExit(2) from None
    writer = _claim_stdout()
    end = serve(backend, _FdReader(_binary(os.dup(0))), writer)
    if end.kind is ServeEndKind.PROTOCOL_ERROR:
        log(f"stopped: {end.message}")
    _exit(end.exit_code)


def serve(backend: ManagedBackend, reader: Any, writer: BinaryIO) -> ServeEnd:
    """Serves the protocol until shutdown, the end of input or a protocol
    error. Blocks the calling thread.

    `reader` needs `readline(limit)` returning bytes, empty at the end of
    input; `writer` needs `write` and `flush`.
    """
    try:
        descriptor = check_backend(backend)
    except Exception as error:  # noqa: BLE001 - whatever the backend's descriptor() raises
        return ServeEnd(ServeEndKind.PROTOCOL_ERROR, f"the adapter's backend is invalid: {error}")
    out = Out(writer)
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(_Loop(backend, descriptor, out).run(reader))
    finally:
        # Nothing may follow the loop's last response.
        out.close()
        _stop_leftovers(loop)
        loop.close()


def _stop_leftovers(loop: asyncio.AbstractEventLoop) -> None:
    """Cancels tasks still running and gives them a moment to end."""
    tasks = [task for task in asyncio.all_tasks(loop) if not task.done()]
    for task in tasks:
        task.cancel()
    if tasks:
        loop.run_until_complete(asyncio.wait(tasks, timeout=1.0))
    loop.run_until_complete(loop.shutdown_asyncgens())


def _claim_stdout() -> BinaryIO:
    """A private writer on the process's stdout, with file descriptor 1
    pointed at stderr from then on."""
    if sys.stdout is not None:
        sys.stdout.flush()
    frames = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return frames


def _binary(descriptor: int) -> int:
    """`descriptor`, read without Windows' text-mode translation."""
    if os.name == "nt":
        import msvcrt

        msvcrt.setmode(descriptor, os.O_BINARY)
    return descriptor


def _exit(code: int) -> NoReturn:
    """Exits, even if a thread the backend left behind never ends."""
    sys.stderr.flush()

    def force() -> None:
        time.sleep(EXIT_GRACE_SECONDS)
        os._exit(code)

    threading.Thread(target=force, name="managed-adapter-exit", daemon=True).start()
    raise SystemExit(code)


class _FdReader:
    """Reads lines from a file descriptor with `os.read`.

    The loop's reader thread is blocked in a read when the process exits. A
    read on `sys.stdin` would hold that stream's lock, which the interpreter
    needs to shut down; a plain descriptor has none.
    """

    def __init__(self, descriptor: int) -> None:
        self._descriptor = descriptor
        self._buffer = bytearray()
        self._scanned = 0

    def readline(self, limit: int) -> bytes:
        """The next line with its line feed; at most `limit` bytes of a
        longer one; what is left at the end of input."""
        while True:
            end = self._buffer.find(b"\n", self._scanned, limit)
            if end != -1:
                return self._take(end + 1)
            if len(self._buffer) >= limit:
                return self._take(limit)
            self._scanned = len(self._buffer)
            chunk = os.read(self._descriptor, 1 << 16)
            if not chunk:
                return self._take(len(self._buffer))
            self._buffer += chunk

    def _take(self, count: int) -> bytes:
        line = bytes(self._buffer[:count])
        del self._buffer[:count]
        self._scanned = 0
        return line


def _read_frames(reader: Any, loop: asyncio.AbstractEventLoop, frames: "asyncio.Queue[Any]") -> None:
    """The reader thread: one decoded command, or the reason reading ended,
    per queue item. `None` is the end of input."""
    while True:
        item: Any
        try:
            line = reader.readline(MAX_FRAME_BYTES + 1)
            item = decode_command(line) if line else None
        except ProtocolError as error:
            item = error
        except Exception as error:  # noqa: BLE001 - a read error or a decoder bug ends the loop the same way
            item = ProtocolError(f"cannot read a managed frame: {error}")
        try:
            loop.call_soon_threadsafe(frames.put_nowait, item)
        except RuntimeError:
            # The loop is closed.
            return
        if not isinstance(item, Envelope):
            return


class _BadReturn(Exception):
    """A backend method returned a value of the wrong type."""


def _expect(kind: type, label: str) -> Callable[[Any], Any]:
    def check(value: Any) -> Any:
        if not isinstance(value, kind):
            raise _BadReturn(f"returned {type(value).__name__}, not {label}")
        validate = getattr(value, "validate", None)
        if validate is not None:
            try:
                validate()
            except ValueError as error:
                raise _BadReturn(f"returned an invalid {label}: {error}") from None
        return value

    return check


_memory = _expect(MemoryReport, "MemoryReport")
_metrics = _expect(Metrics, "Metrics")
_model_info = _expect(ModelInfo, "ModelInfo")
_policy = _expect(BatchingPolicy, "BatchingPolicy")
_mapping = _expect(Mapping, "a mapping")  # type: ignore[type-abstract]


def _demand(value: Any) -> Sequence[ElasticAllocation]:
    if not isinstance(value, (list, tuple)) or not all(isinstance(row, ElasticAllocation) for row in value):
        raise _BadReturn("did not return a list of ElasticAllocation")
    try:
        for row in value:
            row.validate()
    except ValueError as error:
        raise _BadReturn(f"returned an invalid ElasticAllocation: {error}") from None
    if len({(row.domain, row.allocation_id) for row in value}) != len(value):
        raise _BadReturn("returned the same elastic allocation twice")
    return value


def _inside(admission: Admission) -> Callable[[Any], MemoryReport]:
    """Checks the memory held after a resize to `admission`."""

    def check(value: Any) -> MemoryReport:
        report = _memory(value)
        for domain in {row.domain for row in report.allocations}:
            held, admitted = report.bytes_for_domain(domain), admission.limits.bytes_for_domain(domain)
            if held > admitted:
                raise _BadReturn(f"holds {held} bytes of {domain.kind} memory after a resize to {admitted}")
        return report

    return check


def _health(value: Any) -> Health:
    if not isinstance(value, Health) or not isinstance(value.healthy, bool) or not isinstance(value.details, str):
        raise _BadReturn(f"returned {type(value).__name__}, not a Health of a bool and a string")
    return value


def _output_for(request: Request, value: Any) -> Output:
    """`value` as the result of `request`: a tensor for a tensor request, a
    whole OpenAI response for an OpenAI wire request."""
    if isinstance(request.input, OpenAiWireRequest):
        if not isinstance(value, OpenAiWireResponse) or not isinstance(value.body, (bytes, bytearray)):
            raise _BadReturn(f"returned {type(value).__name__} for an OpenAI wire request, not OpenAiWireResponse")
        invalid, label = value.head.validate, "OpenAiWireResponse"
    elif not isinstance(value, TensorPacket):
        raise _BadReturn(f"returned {type(value).__name__} for a tensor request, not TensorPacket")
    else:
        invalid, label = value.validate, "TensorPacket"
    try:
        invalid()
    except ValueError as error:
        raise _BadReturn(f"returned an invalid {label}: {error}") from None
    return value


class _Loop:
    def __init__(self, backend: ManagedBackend, descriptor: Descriptor, out: Out) -> None:
        self.backend = backend
        self.descriptor = descriptor
        self.out = out
        self.lifecycle = Lifecycle()
        self.requests: Requests
        # The model package turned elastic memory on.
        self.elastic = False
        # Held by `resize_memory` and `unload`, so they never overlap.
        self.resizing: asyncio.Lock
        self.tasks: Set["asyncio.Task[None]"] = set()

    async def run(self, reader: Any) -> ServeEnd:
        loop = asyncio.get_running_loop()
        self.requests = Requests()
        self.resizing = asyncio.Lock()
        frames: "asyncio.Queue[Any]" = asyncio.Queue()
        threading.Thread(
            target=_read_frames, args=(reader, loop, frames), name="managed-adapter-reader", daemon=True
        ).start()
        owner: Optional[InstanceIdentity] = None
        command_ids = IdWindow(ID_WINDOW)
        while True:
            item = await frames.get()
            if item is None:
                await self.stop()
                return ServeEnd(ServeEndKind.HOST_CLOSED)
            if isinstance(item, ProtocolError):
                await self.stop()
                return ServeEnd(ServeEndKind.PROTOCOL_ERROR, str(item))
            envelope: Envelope = item
            if owner is None:
                owner = envelope.owner
                self.out.bind(owner)
            elif envelope.owner != owner:
                self.out.reply(
                    envelope.id,
                    Response.error(
                        Failure.invalid_argument("this process belongs to another model, replica or instance")
                    ),
                    owner=envelope.owner,
                )
                continue
            if not command_ids.insert(envelope.id):
                self.fail(envelope.id, Failure.invalid_argument(f"command id {envelope.id} was already used"))
                continue
            command = envelope.body
            try:
                command.validate()
            except ValueError as error:
                self.fail(envelope.id, Failure.invalid_argument(str(error)))
                continue
            if command.method is Method.SHUTDOWN:
                await self.stop()
                self.out.reply(envelope.id, Response.ack())
                return ServeEnd(ServeEndKind.SHUTDOWN)
            self.dispatch(owner, envelope.id, command)

    def fail(self, command_id: int, failure: Failure) -> None:
        self.out.reply(command_id, Response.error(failure))

    def spawn(self, work: Awaitable[None]) -> None:
        task = asyncio.ensure_future(work)
        self.tasks.add(task)
        task.add_done_callback(self._ended)

    def _ended(self, task: "asyncio.Task[None]") -> None:
        self.tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            log(f"a loop task failed: {task.exception()!r}")

    async def call(
        self, name: str, call: Callable[[], Awaitable[Any]], check: Optional[Callable[[Any], Any]] = None
    ) -> Any:
        """Runs one backend method. Whatever goes wrong becomes the Failure
        to answer with: an exception or a wrong return value is a
        `backend_error`, so a response is never lost."""
        try:
            value = await call()
            return value if check is None else check(value)
        except Failure as failure:
            if not isinstance(failure.code, ErrorCode) or not isinstance(failure.message, str):
                raise Failure.backend_error(f"{name} raised a Failure without an ErrorCode and a message") from None
            raise
        except asyncio.CancelledError:
            raise Failure.cancelled("the backend call was stopped") from None
        except _BadReturn as error:
            raise Failure.backend_error(f"{name} {error}") from None
        except Exception as error:  # noqa: BLE001 - every backend error must become a response
            log(f"{name} failed:\n{''.join(traceback.format_exception(type(error), error, error.__traceback__))}")
            raise Failure.backend_error(f"{name} failed: {type(error).__name__}: {error}") from None

    async def stop(self) -> None:
        """Cancels running requests, shuts the backend down and gives the
        cancelled requests a bounded time to send their terminal responses.
        Every command read before this point is answered before it returns,
        so the loop's last response is the last frame."""
        self.lifecycle.shut_down()
        self.requests.cancel_all()
        # A command read just before this one may not have started: let it,
        # so a call that returns at once answers with its own result.
        await asyncio.sleep(0)
        try:
            await self.call("shutdown", self.backend.shutdown)
        except Failure as failure:
            log(f"shutdown failed: {failure.message}")
        try:
            await asyncio.wait_for(self.requests.idle.wait(), SHUTDOWN_DRAIN_SECONDS)
        except asyncio.TimeoutError:
            log("requests were still running when the loop ended")
        await self.settle()

    async def settle(self) -> None:
        """Stops what is still running (a load, a report, a request that
        ignored its cancellation) and waits a moment for its answer, which
        is `cancelled`."""
        tasks = [task for task in self.tasks if not task.done()]
        for task in tasks:
            task.cancel()
        if not tasks:
            return
        _, running = await asyncio.wait(tasks, timeout=SETTLE_SECONDS)
        if running:
            log(f"{len(running)} commands did not stop when the loop ended; they are not answered")

    def dispatch(self, owner: InstanceIdentity, command_id: int, command: Command) -> None:
        method = command.method
        if method not in self.descriptor.methods:
            self.fail(command_id, Failure.unsupported(f"this backend does not declare {method.value}"))
            return
        requests = command.requests or ((command.request,) if command.request is not None else ())
        if not self.descriptor.capabilities.openai_wire and any(
            isinstance(request.input, OpenAiWireRequest) for request in requests
        ):
            self.fail(command_id, Failure.unsupported("this backend does not declare openai_wire"))
            return
        config = command.config
        if config is not None and config.elastic_memory and not self.descriptor.capabilities.elastic_memory:
            self.fail(command_id, Failure.unsupported("this backend does not declare elastic_memory"))
            return
        try:
            self.lifecycle.begin(method)
        except Failure as failure:
            self.fail(command_id, failure)
            return
        backend = self.backend
        if method is Method.DESCRIBE:
            self.out.reply(command_id, Response.descriptor(self.descriptor))
        elif method is Method.BATCHING_POLICY:
            self.batching_policy(command_id)
        elif method is Method.INITIALIZE:

            async def initialize() -> None:
                await backend.initialize(owner, config)  # type: ignore[arg-type]
                self.elastic = config.elastic_memory  # type: ignore[union-attr]

            self.lifecycle_call(command_id, method, initialize)
        elif method is Method.LOAD:
            self.lifecycle_call(command_id, method, lambda: backend.load(command.model_path, command.admission))
        elif method is Method.UNLOAD:

            async def unload() -> None:
                await self.requests.idle.wait()
                async with self.resizing:
                    await backend.unload()

            self.lifecycle_call(command_id, method, unload)
        elif method is Method.PLANNED_MEMORY:
            self.report(
                command_id, method, lambda: backend.planned_memory(command.model_path), _memory, Response.memory
            )
        elif method is Method.PLANNED_REQUEST_MEMORY:
            self.report(
                command_id,
                method,
                lambda: backend.planned_request_memory(command.request),
                _memory,
                Response.memory,
            )
        elif method is Method.ACTUAL_MEMORY:
            self.report(command_id, method, backend.actual_memory, _memory, Response.memory)
        elif method is Method.MEMORY_DEMAND:
            if self.elastic and self.lifecycle.loaded:
                self.report(command_id, method, backend.memory_demand, _demand, Response.memory_demand)
            else:
                self.out.reply(command_id, Response.memory_demand(()))
        elif method is Method.RESIZE_MEMORY:
            self.resize_memory(command_id, command.admission)  # type: ignore[arg-type]
        elif method is Method.METRICS:
            self.report(command_id, method, backend.metrics, _metrics, Response.metrics)
        elif method is Method.MODEL_INFO:
            self.report(command_id, method, backend.model_info, _model_info, Response.model_info)
        elif method is Method.KV_CAPABILITIES:
            self.report(command_id, method, backend.kv_capabilities, _mapping, Response.kv_capabilities)
        elif method is Method.KV_TOPOLOGY:
            self.report(command_id, method, backend.kv_topology, _mapping, Response.kv_topology)
        elif method is Method.HEALTH:
            self.report(command_id, method, backend.health, _health, Response.health)
        elif method is Method.CANCEL:
            self.cancel(command_id, command.request_ids)
        elif method is Method.INFER:
            self.infer(command_id, command)
        elif method is Method.INFER_BATCH:
            self.infer_batch(command_id, command)
        elif method is Method.INFER_STREAM:
            self.infer_stream(command_id, command)

    def batching_policy(self, command_id: int) -> None:
        try:
            policy = _policy(self.backend.batching_policy())
        except Failure as failure:
            self.fail(command_id, failure)
        except Exception as error:  # noqa: BLE001 - every backend error must become a response
            log(f"batching_policy failed: {error!r}")
            self.fail(command_id, Failure.backend_error(f"batching_policy failed: {type(error).__name__}: {error}"))
        else:
            self.out.reply(command_id, Response.batching_policy(policy))

    def lifecycle_call(self, command_id: int, method: Method, call: Callable[[], Awaitable[Any]]) -> None:
        """`initialize`, `load` or `unload`: ends the phase `begin` entered."""

        async def work() -> None:
            try:
                await self.call(method.value, call)
            except Failure as failure:
                self.lifecycle.finish(method, False)
                self.fail(command_id, failure)
            else:
                self.lifecycle.finish(method, True)
                self.out.reply(command_id, Response.ack())

        self.spawn(work())

    def report(
        self,
        command_id: int,
        method: Method,
        call: Callable[[], Awaitable[Any]],
        check: Callable[[Any], Any],
        build: Callable[[Any], Dict[str, Any]],
    ) -> None:
        async def work() -> None:
            try:
                value = await self.call(method.value, call, check)
            except Failure as failure:
                self.fail(command_id, failure)
            else:
                self.out.reply(command_id, build(value))

        self.spawn(work())

    def resize_memory(self, command_id: int, admission: Admission) -> None:
        if not self.elastic:
            self.fail(command_id, Failure.invalid_argument("the model package did not turn elastic memory on"))
            return

        async def resize() -> MemoryReport:
            async with self.resizing:
                return await self.backend.resize_memory(admission)

        self.report(command_id, Method.RESIZE_MEMORY, resize, _inside(admission), Response.memory)

    def start(self, command_id: int, ids: Sequence[int]) -> Optional[Any]:
        try:
            return self.requests.start(ids)
        except Failure as failure:
            self.fail(command_id, failure)
            return None

    def infer(self, command_id: int, command: Command) -> None:
        request: Request = command.request  # type: ignore[assignment]
        ids = [request.request_id]
        started = self.start(command_id, ids)
        if started is None:
            return
        cancels, done = started

        async def work() -> None:
            try:
                output = await self.call(
                    "infer",
                    lambda: self.backend.infer(request, command.admission, cancels[0]),
                    lambda value: _output_for(request, value),
                )
                body = Response.result(ResultItem(request.request_id, output))
            except Failure as failure:
                body = Response.error(failure)
            # The requests count as finished only after their terminal
            # response was written; `cancel` and `unload` wait for that.
            try:
                self.out.reply(command_id, body)
            finally:
                self.requests.finish(ids, done)

        self.spawn(work())

    def infer_batch(self, command_id: int, command: Command) -> None:
        requests = command.requests
        ids = [request.request_id for request in requests]
        started = self.start(command_id, ids)
        if started is None:
            return
        cancels, done = started

        def check(value: Any) -> List[ResultItem]:
            if not isinstance(value, (list, tuple)) or not all(isinstance(item, ResultItem) for item in value):
                raise _BadReturn("did not return a list of ResultItem")
            if [item.request_id for item in value] != ids:
                raise _BadReturn("returned batch results that do not match the requests")
            return [
                ResultItem(item.request_id, _output_for(request, item.output))
                for request, item in zip(requests, value)
            ]

        async def work() -> None:
            try:
                results = await self.call(
                    "infer_batch",
                    lambda: self.backend.infer_batch(requests, command.admission, cancels),
                    check,
                )
                body = Response.batch_result(results)
            except Failure as failure:
                body = Response.error(failure)
            try:
                self.out.reply(command_id, body)
            finally:
                self.requests.finish(ids, done)

        self.spawn(work())

    def infer_stream(self, command_id: int, command: Command) -> None:
        request: Request = command.request  # type: ignore[assignment]
        ids = [request.request_id]
        started = self.start(command_id, ids)
        if started is None:
            return
        cancels, done = started
        sink = StreamSink(self.out, command_id, request)

        async def work() -> None:
            failure: Optional[Failure] = None
            try:
                await self.call(
                    "infer_stream",
                    lambda: self.backend.infer_stream(request, command.admission, sink, cancels[0]),
                )
            except Failure as error:
                failure = error
            try:
                sink.finish(failure)
            finally:
                self.requests.finish(ids, done)

        self.spawn(work())

    def cancel(self, command_id: int, request_ids: Sequence[int]) -> None:
        try:
            waiting = self.requests.cancel(request_ids)
        except Failure as failure:
            self.fail(command_id, failure)
            return

        async def work() -> None:
            try:
                for done in waiting:
                    await done.wait()
            except asyncio.CancelledError:
                self.fail(command_id, Failure.cancelled("the loop ended before the requests stopped"))
                return
            self.out.reply(command_id, Response.cancelled(request_ids))

        self.spawn(work())


"""The messages of `kapsl-managed-v1` and their framing.

This mirrors the Rust crate kapsl-managed-abi 0.1.1, which defines the
protocol: the same fields, the same refusals. Commands are parsed into the
classes here; responses are built by `Response`. One frame is one JSON
object and a line feed, at most 8 MiB.
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, Mapping, Optional, Sequence, Tuple, Union

from . import _json
from ._json import ProtocolError
from .memory import Admission, ElasticAllocation, MemoryReport
from .openai import OpenAiChunk, OpenAiWireRequest, OpenAiWireResponse, OpenAiWireResponseHead
from .reports import BatchingPolicy, Health, Metrics, ModelInfo
from .tensor import InferenceRequest, TensorPacket

PROTOCOL_VERSION = 1
PROTOCOL_ID = "kapsl-managed-v1"
# Includes the line feed.
MAX_FRAME_BYTES = 8 * 1024 * 1024
# A longer failure message is cut on the wire.
MAX_FAILURE_MESSAGE_CHARS = 16 * 1024


class ErrorCode(enum.Enum):
    """Why a command failed. The value is the name on the wire."""

    INVALID_ARGUMENT = "invalid_argument"
    INCOMPATIBLE_PROTOCOL = "incompatible_protocol"
    UNSUPPORTED = "unsupported"
    NOT_READY = "not_ready"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    CANCELLED = "cancelled"
    BACKEND_ERROR = "backend_error"


class Failure(Exception):
    """A command's error response. A backend raises it to fail a call with
    a chosen code; any other exception becomes `backend_error`."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def to_json(self) -> Dict[str, Any]:
        # Bounded, so an error always fits in a frame.
        return {"code": self.code.value, "message": self.message[:MAX_FAILURE_MESSAGE_CHARS]}

    @classmethod
    def invalid_argument(cls, message: str) -> "Failure":
        return cls(ErrorCode.INVALID_ARGUMENT, message)

    @classmethod
    def unsupported(cls, message: str) -> "Failure":
        return cls(ErrorCode.UNSUPPORTED, message)

    @classmethod
    def not_ready(cls, message: str) -> "Failure":
        return cls(ErrorCode.NOT_READY, message)

    @classmethod
    def resource_exhausted(cls, message: str) -> "Failure":
        return cls(ErrorCode.RESOURCE_EXHAUSTED, message)

    @classmethod
    def cancelled(cls, message: str = "request cancelled") -> "Failure":
        return cls(ErrorCode.CANCELLED, message)

    @classmethod
    def backend_error(cls, message: str) -> "Failure":
        return cls(ErrorCode.BACKEND_ERROR, message)


class Method(enum.Enum):
    """The protocol's commands, in the order the wire sorts them."""

    DESCRIBE = "describe"
    INITIALIZE = "initialize"
    PLANNED_MEMORY = "planned_memory"
    LOAD = "load"
    PLANNED_REQUEST_MEMORY = "planned_request_memory"
    INFER = "infer"
    INFER_BATCH = "infer_batch"
    INFER_STREAM = "infer_stream"
    CANCEL = "cancel"
    ACTUAL_MEMORY = "actual_memory"
    MEMORY_DEMAND = "memory_demand"
    RESIZE_MEMORY = "resize_memory"
    METRICS = "metrics"
    MODEL_INFO = "model_info"
    BATCHING_POLICY = "batching_policy"
    KV_CAPABILITIES = "kv_capabilities"
    KV_TOPOLOGY = "kv_topology"
    HEALTH = "health"
    UNLOAD = "unload"
    SHUTDOWN = "shutdown"


_METHOD_ORDER = {method: index for index, method in enumerate(Method)}

REQUIRED_METHODS: FrozenSet[Method] = frozenset(
    (
        Method.DESCRIBE,
        Method.INITIALIZE,
        Method.PLANNED_MEMORY,
        Method.LOAD,
        Method.PLANNED_REQUEST_MEMORY,
        Method.INFER,
        Method.ACTUAL_MEMORY,
        Method.METRICS,
        Method.MODEL_INFO,
        Method.BATCHING_POLICY,
        Method.HEALTH,
        Method.UNLOAD,
        Method.SHUTDOWN,
    )
)


@dataclass(frozen=True)
class InstanceIdentity:
    """The model, replica and process start an adapter process serves. The
    engine issues it; every message repeats it."""

    instance_id: str
    model_id: int
    replica_id: int

    def validate(self) -> None:
        name = self.instance_id.encode("utf-8")
        if not name or len(name) > 128 or not all(_is_identifier_byte(byte) for byte in name):
            raise ProtocolError("instance_id must be a nonempty ASCII identifier of at most 128 bytes")

    @classmethod
    def from_json(cls, value: Any, what: str = "owner") -> "InstanceIdentity":
        source = _json.obj(value, what, ("instance_id", "model_id", "replica_id"))
        return cls(
            instance_id=_json.string(_json.field(source, "instance_id", what), f"{what} instance_id"),
            model_id=_json.uint(_json.field(source, "model_id", what), f"{what} model_id", _json.U32),
            replica_id=_json.uint(_json.field(source, "replica_id", what), f"{what} replica_id", _json.U32),
        )

    def to_json(self) -> Dict[str, Any]:
        return {"instance_id": self.instance_id, "model_id": self.model_id, "replica_id": self.replica_id}


def _is_identifier_byte(byte: int) -> bool:
    return (
        ord("0") <= byte <= ord("9")
        or ord("a") <= byte <= ord("z")
        or ord("A") <= byte <= ord("Z")
        or byte in (ord("-"), ord("_"))
    )


@dataclass(frozen=True)
class Capabilities:
    """What a pack can do. Must agree with its manifest."""

    batching: bool = False
    streaming: bool = False
    cancellation: bool = False
    memory_reporting: bool = True
    concurrent_inference: bool = False
    openai_wire: bool = False
    kv_participation: bool = False
    elastic_memory: bool = False

    def to_json(self) -> Dict[str, Any]:
        value = {
            "batching": self.batching,
            "streaming": self.streaming,
            "cancellation": self.cancellation,
            "memory_reporting": self.memory_reporting,
            "concurrent_inference": self.concurrent_inference,
            "openai_wire": self.openai_wire,
            "kv_participation": self.kv_participation,
        }
        # Left out when false, so other packs read as they always did.
        if self.elastic_memory:
            value["elastic_memory"] = self.elastic_memory
        return value


@dataclass(frozen=True)
class Descriptor:
    """What `describe` answers. Build it with `Descriptor.for_pack`, which
    lists the methods the capabilities call for."""

    backend: str
    profile: str
    pack_version: str
    formats: Tuple[str, ...]
    model_types: Tuple[str, ...]
    tasks: Tuple[str, ...]
    capabilities: Capabilities
    methods: FrozenSet[Method]
    schema_version: int = 1
    protocol_version: int = PROTOCOL_VERSION
    execution_mode: str = "managed"

    @classmethod
    def for_pack(
        cls,
        *,
        backend: str,
        profile: str,
        pack_version: str,
        formats: Iterable[str],
        tasks: Iterable[str],
        model_types: Iterable[str] = (),
        capabilities: Capabilities,
    ) -> "Descriptor":
        methods = set(REQUIRED_METHODS)
        if capabilities.batching:
            methods.add(Method.INFER_BATCH)
        if capabilities.streaming:
            methods.add(Method.INFER_STREAM)
        if capabilities.cancellation:
            methods.add(Method.CANCEL)
        if capabilities.kv_participation:
            methods.update((Method.KV_CAPABILITIES, Method.KV_TOPOLOGY))
        if capabilities.elastic_memory:
            methods.update((Method.MEMORY_DEMAND, Method.RESIZE_MEMORY))
        return cls(
            backend=backend,
            profile=profile,
            pack_version=pack_version,
            formats=tuple(formats),
            model_types=tuple(model_types),
            tasks=tuple(tasks),
            capabilities=capabilities,
            methods=frozenset(methods),
        )

    def validate(self) -> None:
        """Raises ValueError unless the engine would accept the descriptor."""
        if not isinstance(self.capabilities, Capabilities) or not all(
            isinstance(value, bool) for value in self.capabilities.to_json().values()
        ):
            raise ValueError("managed descriptor capabilities must be a Capabilities of booleans")
        if not all(isinstance(method, Method) for method in self.methods):
            raise ValueError("managed descriptor methods must be Method values")
        if self.schema_version != 1 or self.protocol_version != PROTOCOL_VERSION or self.execution_mode != "managed":
            raise ValueError("incompatible managed descriptor schema, protocol or execution mode")
        for value in (self.backend, self.profile, self.pack_version):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("managed descriptor identity must not be empty")
        for label, values, required in (
            ("formats", self.formats, True),
            ("model_types", self.model_types, False),
            ("tasks", self.tasks, True),
        ):
            if not all(isinstance(value, str) for value in values):
                raise ValueError(f"managed descriptor {label} must be strings")
            normalized = {value.strip().lower() for value in values}
            if (required and not values) or "" in normalized or len(normalized) != len(values):
                raise ValueError(f"managed descriptor {label} contains empty or duplicate values")
        if not self.capabilities.memory_reporting or not REQUIRED_METHODS <= self.methods:
            raise ValueError("managed descriptor is missing required lifecycle, inference or memory methods")
        for enabled, method in (
            (self.capabilities.batching, Method.INFER_BATCH),
            (self.capabilities.streaming, Method.INFER_STREAM),
            (self.capabilities.cancellation, Method.CANCEL),
            (self.capabilities.kv_participation, Method.KV_CAPABILITIES),
            (self.capabilities.kv_participation, Method.KV_TOPOLOGY),
            (self.capabilities.elastic_memory, Method.MEMORY_DEMAND),
            (self.capabilities.elastic_memory, Method.RESIZE_MEMORY),
        ):
            if enabled != (method in self.methods):
                raise ValueError(f"managed capability and {method.value} declaration disagree")
        if self.capabilities.streaming and not self.capabilities.cancellation:
            raise ValueError("managed streaming requires cancellation")

    def to_json(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "protocol_version": self.protocol_version,
            "execution_mode": self.execution_mode,
            "backend": self.backend,
            "profile": self.profile,
            "pack_version": self.pack_version,
            "formats": list(self.formats),
            "model_types": list(self.model_types),
            "tasks": list(self.tasks),
            "capabilities": self.capabilities.to_json(),
            "methods": [method.value for method in sorted(self.methods, key=_METHOD_ORDER.__getitem__)],
        }


@dataclass(frozen=True)
class DeviceAssignment:
    """A device the engine assigned: `cpu` or `cuda` and its index."""

    kind: str
    device_id: int

    @classmethod
    def from_json(cls, value: Any, what: str = "device") -> "DeviceAssignment":
        source = _json.obj(value, what, ("kind", "device_id"))
        return cls(
            kind=_json.string(_json.field(source, "kind", what), f"{what} kind"),
            device_id=_json.uint(_json.field(source, "device_id", what), f"{what} device_id", _json.U32),
        )

    def to_json(self) -> Dict[str, Any]:
        return {"kind": self.kind, "device_id": self.device_id}


@dataclass(frozen=True)
class Initialize:
    """What `initialize` binds: the pack's signed identity, the assigned
    devices, the model package's manifest and the pack's settings.

    `options` holds the pack settings. A backend must refuse a key it does
    not declare in its manifest's settings schema. `kv_connection` is the
    engine's endpoint for the separate KV contract, or None. When it has a
    `live_resize` entry, the model package turned elastic KV on: the
    backend registers a KV pool the engine can resize, or answers
    `unsupported`. `elastic_memory` is true when the model package turned
    elastic memory on: the backend plans each elastic allocation at its
    smallest step.
    """

    backend: str
    profile: str
    pack_version: str
    devices: Tuple[DeviceAssignment, ...]
    manifest: Mapping[str, Any]
    options: Mapping[str, Any]
    kv_connection: Optional[Any] = None
    elastic_memory: bool = False

    def validate(self) -> None:
        if (
            any(not value.strip() for value in (self.backend, self.profile, self.pack_version))
            or not isinstance(self.manifest, dict)
            or not self.devices
        ):
            raise ValueError("initialization requires signed identity, a manifest object and assigned devices")
        seen = set()
        for device in self.devices:
            key = (device.kind, device.device_id)
            if not device.kind.strip() or key in seen:
                raise ValueError("initialization contains empty or duplicate device assignments")
            seen.add(key)

    @classmethod
    def from_json(cls, value: Any, what: str = "initialize config") -> "Initialize":
        source = _json.obj(
            value,
            what,
            (
                "backend",
                "profile",
                "pack_version",
                "devices",
                "manifest",
                "options",
                "kv_connection",
                "elastic_memory",
            ),
        )
        return cls(
            backend=_json.string(_json.field(source, "backend", what), f"{what} backend"),
            profile=_json.string(_json.field(source, "profile", what), f"{what} profile"),
            pack_version=_json.string(_json.field(source, "pack_version", what), f"{what} pack_version"),
            devices=tuple(
                DeviceAssignment.from_json(item, f"{what} device")
                for item in _json.array(_json.field(source, "devices", what), f"{what} devices")
            ),
            manifest=_json.field(source, "manifest", what),
            options=_json.obj(_json.field(source, "options", what), f"{what} options"),
            kv_connection=source.get("kv_connection"),
            elastic_memory=_json.boolean(source.get("elastic_memory", False), f"{what} elastic_memory"),
        )

    def to_json(self) -> Dict[str, Any]:
        value = {
            "backend": self.backend,
            "profile": self.profile,
            "pack_version": self.pack_version,
            "devices": [device.to_json() for device in self.devices],
            "manifest": self.manifest,
            "options": dict(self.options),
            "kv_connection": self.kv_connection,
        }
        if self.elastic_memory:
            value["elastic_memory"] = True
        return value


@dataclass(frozen=True)
class Request:
    """One inference request. The engine issues `request_id`; results, stream
    events and cancellation name it."""

    request_id: int
    input: Union[InferenceRequest, OpenAiWireRequest]

    def tensors(self) -> InferenceRequest:
        """The tensor request, or an `unsupported` failure for an OpenAI one."""
        if not isinstance(self.input, InferenceRequest):
            raise Failure.unsupported("this request is an OpenAI wire request, not tensors")
        return self.input

    def openai_wire(self) -> OpenAiWireRequest:
        """The OpenAI request, or an `unsupported` failure for a tensor one."""
        if not isinstance(self.input, OpenAiWireRequest):
            raise Failure.unsupported("this request is a tensor request, not an OpenAI wire request")
        return self.input

    def validate(self) -> None:
        if self.request_id == 0:
            raise ValueError("managed requests require a nonzero engine request ID")
        if isinstance(self.input, InferenceRequest):
            self.input.validate()
        else:
            self.input.validate(MAX_FRAME_BYTES)

    @classmethod
    def from_json(cls, value: Any, what: str = "request") -> "Request":
        source = _json.obj(value, what, ("request_id", "input"))
        tagged = _json.obj(_json.field(source, "input", what), f"{what} input", ("kind", "request"))
        kind = _json.string(_json.field(tagged, "kind", f"{what} input"), f"{what} input kind")
        body = _json.field(tagged, "request", f"{what} input")
        parsed: Union[InferenceRequest, OpenAiWireRequest]
        if kind == "tensors":
            parsed = InferenceRequest.from_json(body, f"{what} tensors")
        elif kind == "openai_wire":
            parsed = OpenAiWireRequest.from_json(body, f"{what} OpenAI wire request")
        else:
            raise ProtocolError(f"{what} input kind `{kind}` is not known")
        return cls(_json.uint(_json.field(source, "request_id", what), f"{what} request_id"), parsed)

    def to_json(self) -> Dict[str, Any]:
        kind = "tensors" if isinstance(self.input, InferenceRequest) else "openai_wire"
        return {"request_id": self.request_id, "input": {"kind": kind, "request": self.input.to_json()}}


# The fields each command carries besides `method`.
_COMMAND_FIELDS: Dict[Method, Tuple[str, ...]] = {
    Method.INITIALIZE: ("config",),
    Method.PLANNED_MEMORY: ("model_path",),
    Method.LOAD: ("model_path", "admission"),
    Method.PLANNED_REQUEST_MEMORY: ("request",),
    Method.INFER: ("request", "admission"),
    Method.INFER_BATCH: ("requests", "admission"),
    Method.INFER_STREAM: ("request", "admission"),
    Method.CANCEL: ("request_ids",),
    Method.RESIZE_MEMORY: ("admission",),
}


@dataclass(frozen=True)
class Command:
    """One command. Which fields are set depends on `method`."""

    method: Method
    config: Optional[Initialize] = None
    model_path: Optional[str] = None
    admission: Optional[Admission] = None
    request: Optional[Request] = None
    requests: Tuple[Request, ...] = field(default_factory=tuple)
    request_ids: Tuple[int, ...] = field(default_factory=tuple)

    def validate(self) -> None:
        """Raises ValueError for a command the protocol does not allow."""
        method = self.method
        if method is Method.INITIALIZE:
            _present(self.config).validate()
        elif method in (Method.INFER, Method.INFER_STREAM):
            request = _present(self.request)
            request.validate()
            _present(self.admission).validate_for([request.request_id])
        elif method is Method.INFER_BATCH:
            if not self.requests:
                raise ValueError("managed inference batches must not be empty")
            for request in self.requests:
                request.validate()
            _present(self.admission).validate_for([request.request_id for request in self.requests])
        elif method is Method.LOAD:
            if not self.model_path:
                raise ValueError("model path must not be empty")
            _present(self.admission).validate_for([])
        elif method is Method.RESIZE_MEMORY:
            _present(self.admission).validate_for([])
        elif method is Method.CANCEL:
            ids = self.request_ids
            if not ids or 0 in ids or len(set(ids)) != len(ids):
                raise ValueError("cancellation requires distinct nonzero request IDs")
        elif method is Method.PLANNED_REQUEST_MEMORY:
            _present(self.request).validate()
        elif method is Method.PLANNED_MEMORY and not self.model_path:
            raise ValueError("model path must not be empty")

    @classmethod
    def from_json(cls, value: Any, what: str = "command") -> "Command":
        source = _json.obj(value, what)
        name = _json.string(_json.field(source, "method", what), f"{what} method")
        try:
            method = Method(name)
        except ValueError:
            raise ProtocolError(f"{what} method `{name}` is not known") from None
        names = _COMMAND_FIELDS.get(method, ())
        _json.obj(source, f"`{name}`", ("method",) + names)
        parsed: Dict[str, Any] = {}
        for key in names:
            item = _json.field(source, key, f"`{name}`")
            label = f"`{name}` {key}"
            if key == "config":
                parsed[key] = Initialize.from_json(item, label)
            elif key == "model_path":
                parsed[key] = _json.string(item, label)
            elif key == "admission":
                parsed[key] = Admission.from_json(item, label)
            elif key == "request":
                parsed[key] = Request.from_json(item, label)
            elif key == "requests":
                parsed[key] = tuple(Request.from_json(entry, f"`{name}` request") for entry in _json.array(item, label))
            else:
                parsed[key] = tuple(_json.uint(entry, f"`{name}` request id") for entry in _json.array(item, label))
        return cls(method, **parsed)

    def to_json(self) -> Dict[str, Any]:
        value: Dict[str, Any] = {"method": self.method.value}
        for key in _COMMAND_FIELDS.get(self.method, ()):
            item = getattr(self, key)
            if key in ("config", "admission", "request"):
                value[key] = _present(item).to_json()
            elif key == "requests":
                value[key] = [request.to_json() for request in item]
            elif key == "request_ids":
                value[key] = list(item)
            else:
                value[key] = item
        return value


def _present(value: Optional[Any]) -> Any:
    if value is None:
        raise ValueError("the command is missing a field its method requires")
    return value


@dataclass(frozen=True)
class Envelope:
    """One command frame: the protocol version, the owner, a command id that
    is never reused, and the command."""

    owner: InstanceIdentity
    id: int
    body: Command
    protocol_version: int = PROTOCOL_VERSION

    def validate(self) -> None:
        if self.protocol_version != PROTOCOL_VERSION:
            raise ProtocolError(f"unsupported managed backend protocol version {self.protocol_version}")
        if self.id == 0:
            raise ProtocolError("managed command IDs must be nonzero")
        self.owner.validate()

    @classmethod
    def from_json(cls, value: Any) -> "Envelope":
        source = _json.obj(value, "frame", ("protocol_version", "owner", "id", "body"))
        return cls(
            protocol_version=_json.uint(
                _json.field(source, "protocol_version", "frame"), "protocol_version", _json.U32
            ),
            owner=InstanceIdentity.from_json(_json.field(source, "owner", "frame")),
            id=_json.uint(_json.field(source, "id", "frame"), "command id"),
            body=Command.from_json(_json.field(source, "body", "frame")),
        )

    def to_json(self) -> Dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "owner": self.owner.to_json(),
            "id": self.id,
            "body": self.body.to_json(),
        }


# What inference returns: a tensor for a tensor request; for an OpenAI wire
# request a whole response, or, streamed, one head and then chunks.
Output = Union[TensorPacket, OpenAiWireResponse, OpenAiWireResponseHead, OpenAiChunk]


def output_to_json(output: Output) -> Dict[str, Any]:
    if isinstance(output, TensorPacket):
        return {"kind": "tensor", "value": output.to_json()}
    if isinstance(output, OpenAiWireResponse):
        return {"kind": "openai_wire", "value": output.to_json()}
    if isinstance(output, OpenAiWireResponseHead):
        return {"kind": "openai_head", "value": output.to_json()}
    if isinstance(output, OpenAiChunk):
        return {"kind": "openai_chunk", "value": list(output.data)}
    raise TypeError(f"{type(output).__name__} is not an inference output")


@dataclass(frozen=True)
class ResultItem:
    """One request's result in a batch."""

    request_id: int
    output: Output

    def to_json(self) -> Dict[str, Any]:
        return {"request_id": self.request_id, "output": output_to_json(self.output)}


class Response:
    """Builds the body of each response kind."""

    @staticmethod
    def descriptor(descriptor: Descriptor) -> Dict[str, Any]:
        return {"kind": "descriptor", "descriptor": descriptor.to_json()}

    @staticmethod
    def ack() -> Dict[str, Any]:
        return {"kind": "ack"}

    @staticmethod
    def memory(report: MemoryReport) -> Dict[str, Any]:
        return {"kind": "memory", "report": report.to_json()}

    @staticmethod
    def memory_demand(allocations: Sequence[ElasticAllocation]) -> Dict[str, Any]:
        return {"kind": "memory_demand", "allocations": [allocation.to_json() for allocation in allocations]}

    @staticmethod
    def metrics(metrics: Metrics) -> Dict[str, Any]:
        return {"kind": "metrics", "metrics": metrics.to_json()}

    @staticmethod
    def model_info(model_info: ModelInfo) -> Dict[str, Any]:
        return {"kind": "model_info", "model_info": model_info.to_json()}

    @staticmethod
    def batching_policy(policy: BatchingPolicy) -> Dict[str, Any]:
        return {"kind": "batching_policy", "policy": policy.to_json()}

    @staticmethod
    def kv_capabilities(capabilities: Mapping[str, Any]) -> Dict[str, Any]:
        return {"kind": "kv_capabilities", "capabilities": dict(capabilities)}

    @staticmethod
    def kv_topology(topology: Mapping[str, Any]) -> Dict[str, Any]:
        return {"kind": "kv_topology", "topology": dict(topology)}

    @staticmethod
    def health(health: Health) -> Dict[str, Any]:
        return {"kind": "health", "healthy": health.healthy, "details": health.details}

    @staticmethod
    def result(result: ResultItem) -> Dict[str, Any]:
        return {"kind": "result", "result": result.to_json()}

    @staticmethod
    def batch_result(results: Sequence[ResultItem]) -> Dict[str, Any]:
        return {"kind": "batch_result", "results": [result.to_json() for result in results]}

    @staticmethod
    def stream_chunk(request_id: int, sequence: int, output: Output) -> Dict[str, Any]:
        return {
            "kind": "stream_chunk",
            "request_id": request_id,
            "sequence": sequence,
            "output": output_to_json(output),
        }

    @staticmethod
    def stream_end(request_id: int, next_sequence: int, error: Optional[Failure]) -> Dict[str, Any]:
        return {
            "kind": "stream_end",
            "request_id": request_id,
            "next_sequence": next_sequence,
            "error": None if error is None else error.to_json(),
        }

    @staticmethod
    def cancelled(request_ids: Sequence[int]) -> Dict[str, Any]:
        return {"kind": "cancelled", "request_ids": list(request_ids)}

    @staticmethod
    def error(failure: Failure) -> Dict[str, Any]:
        return {"kind": "error", "error": failure.to_json()}


class FrameTooLarge(ValueError):
    """A message that does not fit in one frame."""


def encode_frame(owner: InstanceIdentity, command_id: int, body: Mapping[str, Any]) -> bytes:
    """One response frame, line feed included. Raises FrameTooLarge, or
    ValueError for a body JSON cannot hold (a NaN, a lone surrogate)."""
    text = json.dumps(
        {"protocol_version": PROTOCOL_VERSION, "owner": owner.to_json(), "id": command_id, "body": body},
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    data = text.encode("utf-8")
    if len(data) + 1 > MAX_FRAME_BYTES:
        raise FrameTooLarge(f"a {len(data) + 1} byte message exceeds the {MAX_FRAME_BYTES} byte frame limit")
    return data + b"\n"


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def decode_command(line: bytes) -> Envelope:
    """Parses one command frame. Raises ProtocolError for a frame the
    protocol refuses: oversized, incomplete, malformed, with a wrong type
    or an unknown field, or of another protocol version."""
    if len(line) > MAX_FRAME_BYTES or not line.endswith(b"\n"):
        raise ProtocolError("oversized or incomplete managed frame")
    try:
        value = json.loads(line.decode("utf-8"), parse_constant=_reject_constant)
    except (ValueError, RecursionError) as error:
        raise ProtocolError(f"malformed managed frame: {error}") from None
    envelope = Envelope.from_json(value)
    envelope.validate()
    return envelope

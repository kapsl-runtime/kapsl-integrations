"""The `kapsl-managed-v1` side of a managed backend adapter, for Python.

An adapter subclasses `ManagedBackend` and calls `run` from `main`:

    class MyBackend(ManagedBackend):
        ...

    if __name__ == "__main__":
        run(MyBackend())

The loop reads commands from stdin and writes responses to stdout; logs go
to stderr. It keeps the protocol's rules (see `server`), so the backend's
methods hold only what the backend itself does.
"""

from ._json import ProtocolError
from ._out import StreamSink
from .backend import Cancellation, ManagedBackend
from .memory import (
    Admission,
    ElasticAllocation,
    MemoryAllocation,
    MemoryClass,
    MemoryDomain,
    MemoryReport,
    MemorySource,
)
from .openai import (
    OpenAiChunk,
    OpenAiEndpoint,
    OpenAiFormat,
    OpenAiHeaderName,
    OpenAiWireHeader,
    OpenAiWireMetadata,
    OpenAiWireRequest,
    OpenAiWireResponse,
    OpenAiWireResponseHead,
)
from .protocol import (
    MAX_FRAME_BYTES,
    PROTOCOL_ID,
    PROTOCOL_VERSION,
    Capabilities,
    Command,
    Descriptor,
    DeviceAssignment,
    Envelope,
    ErrorCode,
    Failure,
    Initialize,
    InstanceIdentity,
    Method,
    Output,
    Request,
    Response,
    ResultItem,
)
from .reports import BatchingMode, BatchingPolicy, Health, Metrics, ModelInfo
from .server import (
    PACK_PROFILE_ARGUMENT,
    PROTOCOL_ARGUMENT,
    ServeEnd,
    ServeEndKind,
    check_backend,
    pack_profile,
    run,
    serve,
)
from .tensor import InferenceRequest, NamedTensor, RequestMetadata, TensorDtype, TensorPacket

__version__ = "0.1.0"

__all__ = [
    "MAX_FRAME_BYTES",
    "PACK_PROFILE_ARGUMENT",
    "PROTOCOL_ARGUMENT",
    "PROTOCOL_ID",
    "PROTOCOL_VERSION",
    "Admission",
    "BatchingMode",
    "BatchingPolicy",
    "Cancellation",
    "Capabilities",
    "Command",
    "Descriptor",
    "DeviceAssignment",
    "ElasticAllocation",
    "Envelope",
    "ErrorCode",
    "Failure",
    "Health",
    "InferenceRequest",
    "Initialize",
    "InstanceIdentity",
    "ManagedBackend",
    "MemoryAllocation",
    "MemoryClass",
    "MemoryDomain",
    "MemoryReport",
    "MemorySource",
    "Method",
    "Metrics",
    "ModelInfo",
    "NamedTensor",
    "OpenAiChunk",
    "OpenAiEndpoint",
    "OpenAiFormat",
    "OpenAiHeaderName",
    "OpenAiWireHeader",
    "OpenAiWireMetadata",
    "OpenAiWireRequest",
    "OpenAiWireResponse",
    "OpenAiWireResponseHead",
    "Output",
    "ProtocolError",
    "Request",
    "RequestMetadata",
    "Response",
    "ResultItem",
    "ServeEnd",
    "ServeEndKind",
    "StreamSink",
    "TensorDtype",
    "TensorPacket",
    "check_backend",
    "pack_profile",
    "run",
    "serve",
]

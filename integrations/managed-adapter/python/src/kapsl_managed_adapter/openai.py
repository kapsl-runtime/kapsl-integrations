"""OpenAI wire requests and responses, as kapsl-engine-api 0.3.0 writes them
in JSON. A pack serves them only if it declares the `openai_wire`
capability. Bodies and header values are bytes, sent as arrays of numbers.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from . import _json
from ._json import ProtocolError

OPENAI_WIRE_PROTOCOL_VERSION = 1


class OpenAiEndpoint(enum.Enum):
    """The endpoint the engine chose. The value is the name on the wire."""

    CHAT_COMPLETIONS = "ChatCompletions"
    COMPLETIONS = "Completions"

    @property
    def path(self) -> str:
        return "/v1/chat/completions" if self is OpenAiEndpoint.CHAT_COMPLETIONS else "/v1/completions"


class OpenAiFormat(enum.Enum):
    """The response the engine expects."""

    JSON = "Json"
    SERVER_SENT_EVENTS = "ServerSentEvents"


class OpenAiHeaderName(enum.Enum):
    """The response headers that may cross to the engine."""

    CONTENT_TYPE = "ContentType"
    CACHE_CONTROL = "CacheControl"
    REQUEST_ID = "RequestId"
    RETRY_AFTER = "RetryAfter"
    PROCESSING_MILLISECONDS = "ProcessingMilliseconds"

    @property
    def header(self) -> str:
        return _HEADER_NAMES[self]


_HEADER_NAMES = {
    OpenAiHeaderName.CONTENT_TYPE: "content-type",
    OpenAiHeaderName.CACHE_CONTROL: "cache-control",
    OpenAiHeaderName.REQUEST_ID: "x-request-id",
    OpenAiHeaderName.RETRY_AFTER: "retry-after",
    OpenAiHeaderName.PROCESSING_MILLISECONDS: "openai-processing-ms",
}


def _enum(kind: Any, value: Any, what: str) -> Any:
    name = _json.string(value, what)
    try:
        return kind(name)
    except ValueError:
        raise ProtocolError(f"{what} `{name}` is not known") from None


@dataclass(frozen=True)
class OpenAiWireMetadata:
    request_id: Optional[str] = None
    timeout_ms: Optional[int] = None
    priority: Optional[int] = None

    @classmethod
    def from_json(cls, value: Any, what: str = "OpenAI wire metadata") -> "OpenAiWireMetadata":
        source = _json.obj(value, what)
        return cls(
            request_id=_json.optional(source.get("request_id"), _json.string, f"{what} request_id"),
            timeout_ms=_json.optional(source.get("timeout_ms"), _json.uint, f"{what} timeout_ms"),
            priority=_json.optional(
                source.get("priority"), lambda item, label: _json.uint(item, label, _json.U8), f"{what} priority"
            ),
        )

    def to_json(self) -> Dict[str, Any]:
        return {"request_id": self.request_id, "timeout_ms": self.timeout_ms, "priority": self.priority}


@dataclass(frozen=True)
class OpenAiWireRequest:
    """An OpenAI request the engine already checked. `body` is the JSON the
    adapter forwards; it holds no client credentials."""

    endpoint: OpenAiEndpoint
    format: OpenAiFormat
    body: bytes
    session_id: Optional[str] = None
    metadata: Optional[OpenAiWireMetadata] = None
    version: int = OPENAI_WIRE_PROTOCOL_VERSION

    def validate(self, maximum_body_bytes: int) -> None:
        if self.version != OPENAI_WIRE_PROTOCOL_VERSION:
            raise ValueError(
                f"unsupported OpenAI wire protocol version {self.version}; expected {OPENAI_WIRE_PROTOCOL_VERSION}"
            )
        if not self.body:
            raise ValueError("OpenAI wire request body must not be empty")
        if len(self.body) > maximum_body_bytes:
            raise ValueError(
                f"OpenAI wire request body is {len(self.body)} bytes; maximum is {maximum_body_bytes} bytes"
            )
        if self.session_id is not None and not self.session_id.strip():
            raise ValueError("OpenAI wire session ID must not be empty when present")

    @classmethod
    def from_json(cls, value: Any, what: str = "OpenAI wire request") -> "OpenAiWireRequest":
        source = _json.obj(value, what)
        return cls(
            version=_json.uint(_json.field(source, "version", what), f"{what} version", _json.U16),
            endpoint=_enum(OpenAiEndpoint, _json.field(source, "endpoint", what), f"{what} endpoint"),
            format=_enum(OpenAiFormat, _json.field(source, "format", what), f"{what} format"),
            body=_json.byte_array(_json.field(source, "body", what), f"{what} body"),
            session_id=_json.optional(source.get("session_id"), _json.string, f"{what} session_id"),
            metadata=_json.optional(source.get("metadata"), OpenAiWireMetadata.from_json, f"{what} metadata"),
        )

    def to_json(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "endpoint": self.endpoint.value,
            "format": self.format.value,
            "body": list(self.body),
            "session_id": self.session_id,
            "metadata": None if self.metadata is None else self.metadata.to_json(),
        }


@dataclass(frozen=True)
class OpenAiWireHeader:
    name: OpenAiHeaderName
    value: bytes

    def validate(self) -> None:
        if b"\r" in self.value or b"\n" in self.value:
            raise ValueError(f"OpenAI wire response header '{self.name.header}' contains a line break")

    def to_json(self) -> Dict[str, Any]:
        return {"name": self.name.value, "value": list(self.value)}


@dataclass(frozen=True)
class OpenAiWireResponseHead:
    """The status and headers that precede a JSON body or an SSE stream."""

    status: int
    headers: Tuple[OpenAiWireHeader, ...] = field(default_factory=tuple)
    version: int = OPENAI_WIRE_PROTOCOL_VERSION

    def validate(self) -> None:
        if self.version != OPENAI_WIRE_PROTOCOL_VERSION:
            raise ValueError(
                f"unsupported OpenAI wire response version {self.version}; expected {OPENAI_WIRE_PROTOCOL_VERSION}"
            )
        if isinstance(self.status, bool) or not isinstance(self.status, int) or not 100 <= self.status <= 599:
            raise ValueError(f"OpenAI wire response status {self.status} is outside the HTTP range")
        for header in self.headers:
            if not isinstance(header, OpenAiWireHeader) or not isinstance(header.name, OpenAiHeaderName):
                raise ValueError("OpenAI wire response headers must be OpenAiWireHeader values")
            header.validate()

    def to_json(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "status": self.status,
            "headers": [header.to_json() for header in self.headers],
        }


@dataclass(frozen=True)
class OpenAiWireResponse:
    """A complete response to a request that is not streamed."""

    head: OpenAiWireResponseHead
    body: bytes

    def to_json(self) -> Dict[str, Any]:
        return {"head": self.head.to_json(), "body": list(self.body)}


@dataclass(frozen=True)
class OpenAiChunk:
    """Raw SSE body bytes of a streamed response. The head goes first."""

    data: bytes

"""Tensor requests, as kapsl-engine-api 0.3.0 writes them in JSON."""

from __future__ import annotations

import base64
import binascii
import enum
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from . import _json
from ._json import ProtocolError


class TensorDtype(enum.Enum):
    """Element types. The value is the name on the wire."""

    FLOAT32 = "float32"
    FLOAT64 = "float64"
    FLOAT16 = "float16"
    INT32 = "int32"
    INT64 = "int64"
    UINT8 = "uint8"
    UTF8 = "string"

    @property
    def size_bytes(self) -> int:
        return _DTYPE_SIZES[self]

    @classmethod
    def parse(cls, name: str) -> "TensorDtype":
        try:
            return _DTYPE_NAMES[name.lower()]
        except KeyError:
            raise ProtocolError(f"unsupported dtype: {name}") from None


_DTYPE_SIZES = {
    TensorDtype.FLOAT32: 4,
    TensorDtype.FLOAT64: 8,
    TensorDtype.FLOAT16: 2,
    TensorDtype.INT32: 4,
    TensorDtype.INT64: 8,
    TensorDtype.UINT8: 1,
    TensorDtype.UTF8: 1,
}
_DTYPE_NAMES = {
    "float32": TensorDtype.FLOAT32,
    "fp32": TensorDtype.FLOAT32,
    "float64": TensorDtype.FLOAT64,
    "fp64": TensorDtype.FLOAT64,
    "float16": TensorDtype.FLOAT16,
    "fp16": TensorDtype.FLOAT16,
    "int32": TensorDtype.INT32,
    "i32": TensorDtype.INT32,
    "int64": TensorDtype.INT64,
    "i64": TensorDtype.INT64,
    "uint8": TensorDtype.UINT8,
    "u8": TensorDtype.UINT8,
    "string": TensorDtype.UTF8,
    "utf8": TensorDtype.UTF8,
}


@dataclass(frozen=True)
class TensorPacket:
    """One tensor: a shape, an element type and the elements' bytes.

    An empty shape is a scalar. Every dimension is positive, so a UTF-8
    tensor cannot be empty.
    """

    shape: Tuple[int, ...]
    dtype: TensorDtype
    data: bytes

    @classmethod
    def utf8(cls, text: str) -> "TensorPacket":
        """A one-dimensional UTF-8 tensor holding `text`."""
        data = text.encode("utf-8")
        return cls((len(data),), TensorDtype.UTF8, data)

    def text(self) -> str:
        """The bytes of a UTF-8 tensor as a string."""
        if self.dtype is not TensorDtype.UTF8:
            raise ValueError(f"a {self.dtype.value} tensor is not text")
        return self.data.decode("utf-8")

    def elements(self) -> int:
        count = 1
        for dimension in self.shape:
            if dimension <= 0:
                raise ValueError(f"invalid shape dimension: {dimension}")
            count *= dimension
        if count > _json.U64:
            raise ValueError("shape multiplication overflow")
        return count

    def validate(self) -> None:
        """Raises ValueError unless the bytes fill the shape exactly."""
        elements = self.elements()
        expected = elements * self.dtype.size_bytes
        if len(self.data) != expected:
            raise ValueError(
                f"data length mismatch: expected {expected} bytes ({elements} {self.dtype.value} values) "
                f"but got {len(self.data)} bytes"
            )

    @classmethod
    def from_json(cls, value: Any, what: str = "tensor") -> "TensorPacket":
        source = _json.obj(value, what)
        shape = tuple(
            _json.integer(dimension, f"{what} shape", _json.I64_MIN, _json.I64_MAX)
            for dimension in _json.array(_json.field(source, "shape", what), f"{what} shape")
        )
        dtype = TensorDtype.parse(_json.string(_json.field(source, "dtype", what), f"{what} dtype"))
        raw = source.get("data")
        if "data_base64" in source and "base64" in source:
            raise ProtocolError(f"{what} has both `data_base64` and `base64`")
        encoded = source.get("data_base64", source.get("base64"))
        if raw is not None and encoded is not None:
            raise ProtocolError(f"{what} must include only one of `data` or `data_base64`")
        if raw is not None:
            data = _json.byte_array(raw, f"{what} data")
        elif encoded is not None:
            try:
                data = base64.b64decode(_json.string(encoded, f"{what} data_base64"), validate=True)
            except (binascii.Error, ValueError) as error:
                raise ProtocolError(f"{what} data_base64: {error}") from None
        else:
            raise ProtocolError(f"{what} must include `data` or `data_base64`")
        return cls(shape, dtype, data)

    def to_json(self) -> Dict[str, Any]:
        return {
            "shape": list(self.shape),
            "dtype": self.dtype.value,
            "data": None,
            "data_base64": base64.b64encode(self.data).decode("ascii"),
        }


@dataclass(frozen=True)
class NamedTensor:
    name: str
    tensor: TensorPacket

    @classmethod
    def from_json(cls, value: Any, what: str = "named tensor") -> "NamedTensor":
        source = _json.obj(value, what)
        return cls(
            _json.string(_json.field(source, "name", what), f"{what} name"),
            TensorPacket.from_json(_json.field(source, "tensor", what), f"{what} tensor"),
        )

    def to_json(self) -> Dict[str, Any]:
        return {"name": self.name, "tensor": self.tensor.to_json()}


def _aliased(source: Dict[str, Any], name: str, alias: str, what: str) -> Any:
    if name in source and alias in source:
        raise ProtocolError(f"{what} has both `{name}` and `{alias}`")
    return source.get(name, source.get(alias))


@dataclass(frozen=True)
class RequestMetadata:
    """Per-request options. `auth_token` never reaches an adapter: the loop
    refuses a request that carries one."""

    request_id: Optional[str] = None
    timeout_ms: Optional[int] = None
    priority: Optional[int] = None
    force_cpu: Optional[bool] = None
    model_version: Optional[str] = None
    auth_token: Optional[str] = None
    max_new_tokens: Optional[int] = None
    min_new_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    repetition_penalty: Optional[float] = None
    seed: Optional[int] = None
    stop_token_ids: Optional[Tuple[int, ...]] = None

    @classmethod
    def from_json(cls, value: Any, what: str = "request metadata") -> "RequestMetadata":
        source = _json.obj(value, what)

        def u32(item: Any, label: str) -> int:
            return _json.uint(item, label, _json.U32)

        def u8(item: Any, label: str) -> int:
            return _json.uint(item, label, _json.U8)

        stop = _aliased(source, "stop_token_ids", "stop_ids", what)
        return cls(
            request_id=_json.optional(source.get("request_id"), _json.string, f"{what} request_id"),
            timeout_ms=_json.optional(source.get("timeout_ms"), _json.uint, f"{what} timeout_ms"),
            priority=_json.optional(source.get("priority"), u8, f"{what} priority"),
            force_cpu=_json.optional(source.get("force_cpu"), _json.boolean, f"{what} force_cpu"),
            model_version=_json.optional(source.get("model_version"), _json.string, f"{what} model_version"),
            auth_token=_json.optional(source.get("auth_token"), _json.string, f"{what} auth_token"),
            max_new_tokens=_json.optional(
                _aliased(source, "max_new_tokens", "max_tokens", what), u32, f"{what} max_new_tokens"
            ),
            min_new_tokens=_json.optional(
                _aliased(source, "min_new_tokens", "min_tokens", what), u32, f"{what} min_new_tokens"
            ),
            temperature=_json.optional(source.get("temperature"), _json.number, f"{what} temperature"),
            top_p=_json.optional(source.get("top_p"), _json.number, f"{what} top_p"),
            top_k=_json.optional(source.get("top_k"), u32, f"{what} top_k"),
            repetition_penalty=_json.optional(
                source.get("repetition_penalty"), _json.number, f"{what} repetition_penalty"
            ),
            seed=_json.optional(source.get("seed"), _json.uint, f"{what} seed"),
            stop_token_ids=(
                None
                if stop is None
                else tuple(u32(item, f"{what} stop_token_ids") for item in _json.array(stop, f"{what} stop_token_ids"))
            ),
        )

    def to_json(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "timeout_ms": self.timeout_ms,
            "priority": self.priority,
            "force_cpu": self.force_cpu,
            "model_version": self.model_version,
            "auth_token": self.auth_token,
            "max_new_tokens": self.max_new_tokens,
            "min_new_tokens": self.min_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
            "seed": self.seed,
            "stop_token_ids": None if self.stop_token_ids is None else list(self.stop_token_ids),
        }


@dataclass(frozen=True)
class InferenceRequest:
    """A tensor request: one input, optional named inputs and options."""

    input: TensorPacket
    additional_inputs: Tuple[NamedTensor, ...] = field(default_factory=tuple)
    session_id: Optional[str] = None
    metadata: Optional[RequestMetadata] = None

    def validate(self) -> None:
        if self.metadata is not None and self.metadata.auth_token is not None:
            raise ValueError("public credentials must be removed before managed dispatch")
        self.input.validate()
        names = set()
        for extra in self.additional_inputs:
            if not extra.name.strip() or extra.name in names:
                raise ValueError("managed tensor inputs require distinct nonempty names")
            names.add(extra.name)
            extra.tensor.validate()

    @classmethod
    def from_json(cls, value: Any, what: str = "tensor request") -> "InferenceRequest":
        source = _json.obj(value, what)
        extras: List[NamedTensor] = [
            NamedTensor.from_json(item, f"{what} additional input")
            for item in _json.array(source.get("additional_inputs", []), f"{what} additional_inputs")
        ]
        return cls(
            input=TensorPacket.from_json(_json.field(source, "input", what), f"{what} input"),
            additional_inputs=tuple(extras),
            session_id=_json.optional(source.get("session_id"), _json.string, f"{what} session_id"),
            metadata=_json.optional(source.get("metadata"), RequestMetadata.from_json, f"{what} metadata"),
        )

    def to_json(self) -> Dict[str, Any]:
        return {
            "input": self.input.to_json(),
            "additional_inputs": [extra.to_json() for extra in self.additional_inputs],
            "session_id": self.session_id,
            "metadata": None if self.metadata is None else self.metadata.to_json(),
        }

"""What a backend reports about itself: metrics, model information, its
batching policy and its health."""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field, fields
from typing import Any, Dict, Optional, Tuple

from . import _json


def _now_ms() -> int:
    return int(time.time() * 1000)


@dataclass
class Metrics:
    """The engine's metrics record (kapsl-engine-api's EngineMetrics). Every
    field is sent; leave the ones the backend does not measure at zero."""

    inference_time: float = 0.0
    memory_usage: int = 0
    gpu_utilization: float = 0.0
    throughput: float = 0.0
    batch_size: int = 0
    queue_depth: int = 0
    error_rate: float = 0.0
    collected_at_ms: int = field(default_factory=_now_ms)
    kv_cache_bytes_used: int = 0
    kv_cache_bytes_capacity: int = 0
    kv_cache_blocks_total: int = 0
    kv_cache_blocks_free: int = 0
    kv_cache_sequences: int = 0
    kv_cache_evicted_blocks: int = 0
    kv_cache_evicted_sequences: int = 0
    kv_cache_packed_layers: int = 0
    kv_cache_cpu_offloaded_blocks: int = 0
    prompt_tokens_total: int = 0
    generated_tokens_total: int = 0
    decode_steps_total: int = 0
    decode_tokens_evaluated_total: int = 0
    kv_partial_reuse_hits_total: int = 0
    kv_partial_reuse_tokens_saved_total: int = 0
    # 0 = healthy, 1 = degraded, 2 = dead.
    engine_health: int = 0
    onnx_session_pool_total: int = 0
    onnx_session_pool_idle: int = 0
    onnx_session_pool_waits_total: int = 0
    onnx_session_pool_wait_seconds_total: float = 0.0

    def validate(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name in _FLOAT_METRICS:
                valid = not isinstance(value, bool) and isinstance(value, (int, float)) and value == value
                valid = valid and value not in (float("inf"), float("-inf"))
            else:
                maximum = _json.U8 if item.name == "engine_health" else _json.U64
                valid = not isinstance(value, bool) and isinstance(value, int) and 0 <= value <= maximum
            if not valid:
                raise ValueError(f"metrics field {item.name} has the invalid value {value!r}")

    def to_json(self) -> Dict[str, Any]:
        return {
            item.name: float(getattr(self, item.name)) if item.name in _FLOAT_METRICS else getattr(self, item.name)
            for item in fields(self)
        }


_FLOAT_METRICS = frozenset(
    ("inference_time", "gpu_utilization", "throughput", "error_rate", "onnx_session_pool_wait_seconds_total")
)


@dataclass(frozen=True)
class ModelInfo:
    """The loaded model's inputs and outputs (kapsl-engine-api's
    EngineModelInfo). A dimension of -1 is dynamic."""

    input_names: Tuple[str, ...]
    output_names: Tuple[str, ...]
    input_shapes: Tuple[Tuple[int, ...], ...]
    output_shapes: Tuple[Tuple[int, ...], ...]
    input_dtypes: Tuple[str, ...] = field(default_factory=tuple)
    output_dtypes: Tuple[str, ...] = field(default_factory=tuple)
    framework: Optional[str] = None
    model_version: Optional[str] = None
    peak_concurrency: Optional[int] = None

    def validate(self) -> None:
        for label in ("input_names", "output_names", "input_dtypes", "output_dtypes"):
            if not all(isinstance(name, str) for name in getattr(self, label)):
                raise ValueError(f"model info {label} must be strings")
        for label in ("input_shapes", "output_shapes"):
            for shape in getattr(self, label):
                if not all(
                    isinstance(dimension, int)
                    and not isinstance(dimension, bool)
                    and _json.I64_MIN <= dimension <= _json.I64_MAX
                    for dimension in shape
                ):
                    raise ValueError(f"model info {label} must be lists of integers")
        for label in ("framework", "model_version"):
            value = getattr(self, label)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"model info {label} must be a string")
        peak = self.peak_concurrency
        if peak is not None and (isinstance(peak, bool) or not isinstance(peak, int) or not 0 <= peak <= _json.U32):
            raise ValueError("model info peak_concurrency must be a 32-bit unsigned integer")

    def to_json(self) -> Dict[str, Any]:
        value: Dict[str, Any] = {
            "input_names": list(self.input_names),
            "output_names": list(self.output_names),
            "input_shapes": [list(shape) for shape in self.input_shapes],
            "output_shapes": [list(shape) for shape in self.output_shapes],
        }
        if self.input_dtypes:
            value["input_dtypes"] = list(self.input_dtypes)
        if self.output_dtypes:
            value["output_dtypes"] = list(self.output_dtypes)
        for label in ("framework", "model_version", "peak_concurrency"):
            if getattr(self, label) is not None:
                value[label] = getattr(self, label)
        return value


class BatchingMode(enum.Enum):
    """Who batches. The value is the name on the wire."""

    # The engine does not coalesce requests.
    NONE = "none"
    # The engine stacks compatible requests and calls `infer_batch`.
    REQUEST_COALESCING = "request_coalescing"
    # The backend batches active sequences itself.
    CONTINUOUS = "continuous"
    # A server behind the backend batches.
    DELEGATED = "delegated"


@dataclass(frozen=True)
class BatchingPolicy:
    mode: BatchingMode
    max_requests: int
    queue_delay_ms: Optional[int] = None
    max_batched_tokens: Optional[int] = None
    supports_priority: bool = False

    def validate(self) -> None:
        if not isinstance(self.mode, BatchingMode) or not isinstance(self.supports_priority, bool):
            raise ValueError("batching policy mode and supports_priority have the wrong type")
        for label, optional in (("max_requests", False), ("queue_delay_ms", True), ("max_batched_tokens", True)):
            value = getattr(self, label)
            if value is None and optional:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _json.U64:
                raise ValueError(f"batching policy {label} must be an unsigned integer")
        if self.max_requests == 0 or self.max_batched_tokens == 0:
            raise ValueError("managed batching limits must be positive")

    def to_json(self) -> Dict[str, Any]:
        return {
            "mode": self.mode.value,
            "max_requests": self.max_requests,
            "queue_delay_ms": self.queue_delay_ms,
            "max_batched_tokens": self.max_batched_tokens,
            "supports_priority": self.supports_priority,
        }


@dataclass(frozen=True)
class Health:
    """Whether the backend serves, and why not."""

    healthy: bool
    details: str = ""

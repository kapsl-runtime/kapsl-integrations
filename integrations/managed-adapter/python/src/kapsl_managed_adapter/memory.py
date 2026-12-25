"""Memory reports and admission grants, as kapsl-engine-api 0.3.0 and
kapsl-managed-abi 0.2.0 write them in JSON."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

from . import _json
from ._json import ProtocolError

_DOMAINS_WITH_PROVIDER = ("host-pinned", "host-mapped", "provider")


@dataclass(frozen=True)
class MemoryDomain:
    """Where memory lives. Build one with `host()`, `cuda()` and the other
    constructors."""

    kind: str
    provider: Optional[str] = None
    device_id: Optional[int] = None

    @classmethod
    def host(cls) -> "MemoryDomain":
        return cls("host")

    @classmethod
    def cuda(cls, device_id: int) -> "MemoryDomain":
        return cls("cuda", device_id=device_id)

    @classmethod
    def host_pinned(cls, provider: str, device_id: Optional[int] = None) -> "MemoryDomain":
        return cls("host-pinned", provider, device_id)

    @classmethod
    def host_mapped(cls, provider: str, device_id: Optional[int] = None) -> "MemoryDomain":
        return cls("host-mapped", provider, device_id)

    @classmethod
    def of_provider(cls, provider: str, device_id: Optional[int] = None) -> "MemoryDomain":
        return cls("provider", provider, device_id)

    def validate(self) -> None:
        if self.kind == "host":
            valid = self.provider is None and self.device_id is None
        elif self.kind == "cuda":
            valid = self.provider is None and _is_uint(self.device_id)
        elif self.kind in _DOMAINS_WITH_PROVIDER:
            valid = isinstance(self.provider, str) and (self.device_id is None or _is_uint(self.device_id))
        else:
            valid = False
        if not valid:
            raise ValueError(f"`{self.kind}` is not a complete memory domain")

    @classmethod
    def from_json(cls, value: Any, what: str = "memory domain") -> "MemoryDomain":
        source = _json.obj(value, what)
        kind = _json.string(_json.field(source, "kind", what), f"{what} kind")
        if kind == "host":
            return cls.host()
        if kind == "cuda":
            return cls.cuda(_json.uint(_json.field(source, "device_id", what), f"{what} device_id"))
        if kind in _DOMAINS_WITH_PROVIDER:
            return cls(
                kind,
                _json.string(_json.field(source, "provider", what), f"{what} provider"),
                _json.optional(source.get("device_id"), _json.uint, f"{what} device_id"),
            )
        raise ProtocolError(f"{what} kind `{kind}` is not known")

    def to_json(self) -> Dict[str, Any]:
        value: Dict[str, Any] = {"kind": self.kind}
        if self.provider is not None:
            value["provider"] = self.provider
        if self.device_id is not None:
            value["device_id"] = self.device_id
        return value


def _is_uint(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= _json.U64


class MemoryClass(enum.Enum):
    """What an allocation is for. The value is the name on the wire."""

    PERSISTENT_WEIGHTS = "persistent-weights"
    MODEL_SESSION = "model-session"
    KV_CACHE = "kv-cache"
    TRANSIENT_WORKSPACE = "transient-workspace"
    BLOCK_TABLE = "block-table"
    REQUEST_TRANSIENT = "request-transient"
    EXTERNALLY_OWNED = "externally-owned"


class MemorySource(enum.Enum):
    """Who owns the allocation: the engine's pool or the backend."""

    RUNTIME_MANAGED = "runtime-managed"
    BACKEND_MANAGED = "backend-managed"


def _enum(kind: Any, value: Any, what: str) -> Any:
    name = _json.string(value, what)
    try:
        return kind(name)
    except ValueError:
        raise ProtocolError(f"{what} `{name}` is not known") from None


@dataclass(frozen=True)
class MemoryAllocation:
    """One allocation. `allocation_id` names the physical allocation; include
    the owner in it so two replicas never report the same id by accident."""

    allocation_id: str
    domain: MemoryDomain
    memory_class: MemoryClass
    bytes: int
    source: MemorySource = MemorySource.BACKEND_MANAGED

    @classmethod
    def from_json(cls, value: Any, what: str = "memory allocation") -> "MemoryAllocation":
        source = _json.obj(value, what)
        return cls(
            allocation_id=_json.string(_json.field(source, "allocation_id", what), f"{what} allocation_id"),
            domain=MemoryDomain.from_json(_json.field(source, "domain", what), f"{what} domain"),
            memory_class=_enum(MemoryClass, _json.field(source, "class", what), f"{what} class"),
            bytes=_json.uint(_json.field(source, "bytes", what), f"{what} bytes"),
            source=(
                _enum(MemorySource, source["source"], f"{what} source")
                if "source" in source
                else MemorySource.BACKEND_MANAGED
            ),
        )

    def to_json(self) -> Dict[str, Any]:
        return {
            "allocation_id": self.allocation_id,
            "domain": self.domain.to_json(),
            "class": self.memory_class.value,
            "source": self.source.value,
            "bytes": self.bytes,
        }


@dataclass(frozen=True)
class MemoryReport:
    """Planned or live memory, one row per allocation. Empty means none."""

    allocations: Tuple[MemoryAllocation, ...] = field(default_factory=tuple)

    @classmethod
    def of(cls, allocations: Iterable[MemoryAllocation]) -> "MemoryReport":
        return cls(tuple(allocations))

    @classmethod
    def single(
        cls,
        allocation_id: str,
        domain: MemoryDomain,
        memory_class: MemoryClass,
        bytes: int,  # noqa: A002 - the wire's name
    ) -> "MemoryReport":
        return cls((MemoryAllocation(allocation_id, domain, memory_class, bytes),))

    def total_bytes(self) -> int:
        return sum(allocation.bytes for allocation in self.allocations)

    def bytes_for_domain(self, domain: MemoryDomain) -> int:
        return sum(allocation.bytes for allocation in self.allocations if allocation.domain == domain)

    def validate(self) -> None:
        """Raises ValueError for a blank or repeated allocation id, or a row
        of the wrong type."""
        seen = set()
        total = 0
        for row in self.allocations:
            if (
                not isinstance(row, MemoryAllocation)
                or not isinstance(row.domain, MemoryDomain)
                or not isinstance(row.memory_class, MemoryClass)
                or not isinstance(row.source, MemorySource)
                or not isinstance(row.allocation_id, str)
                or not _is_uint(row.bytes)
            ):
                raise ValueError("a memory report holds MemoryAllocation rows with typed fields")
            row.domain.validate()
            key = (row.domain, row.allocation_id)
            if not row.allocation_id.strip() or key in seen:
                raise ValueError("managed memory report contains invalid allocation identities")
            seen.add(key)
            total += row.bytes
        if total > _json.U64:
            raise ValueError("managed memory report byte count overflow")

    @classmethod
    def from_json(cls, value: Any, what: str = "memory report") -> "MemoryReport":
        source = _json.obj(value, what)
        return cls(
            tuple(
                MemoryAllocation.from_json(row, f"{what} allocation")
                for row in _json.array(source.get("allocations", []), f"{what} allocations")
            )
        )

    def to_json(self) -> Dict[str, Any]:
        return {"allocations": [allocation.to_json() for allocation in self.allocations]}


@dataclass(frozen=True)
class ElasticAllocation:
    """An allocation of the loaded model that the engine can grow and shrink.

    `allocation_id` and `domain` name its row in the memory reports. `steps`
    are the sizes in bytes it can have, ascending; they stay the same while
    the model is loaded. `held`, `required` and `wanted` are each one of
    them: the step it has now, the smallest one that serves the waiting work,
    and the one that would have served the work since the last demand report
    best.
    """

    allocation_id: str
    domain: MemoryDomain
    steps: Tuple[int, ...]
    held: int
    required: int
    wanted: int

    def validate(self) -> None:
        """Raises ValueError for a row the engine would refuse."""
        if (
            not isinstance(self.allocation_id, str)
            or not isinstance(self.domain, MemoryDomain)
            or not all(_is_uint(value) for value in (*self.steps, self.held, self.required, self.wanted))
        ):
            raise ValueError("an elastic allocation has an id, a MemoryDomain and integer sizes")
        self.domain.validate()
        if not self.allocation_id.strip():
            raise ValueError("an elastic allocation needs an id")
        name = self.allocation_id
        if not self.steps or self.steps[0] == 0 or any(low >= high for low, high in zip(self.steps, self.steps[1:])):
            raise ValueError(f"the steps of {name} must be nonzero and ascending")
        for label, size in (("held", self.held), ("required", self.required), ("wanted", self.wanted)):
            if size not in self.steps:
                raise ValueError(f"{label} of {name} is {size} bytes, which is none of its steps")
        if self.required > self.wanted:
            raise ValueError(f"{name} requires more memory than it wants")

    def to_json(self) -> Dict[str, Any]:
        return {
            "allocation_id": self.allocation_id,
            "domain": self.domain.to_json(),
            "steps": list(self.steps),
            "held": self.held,
            "required": self.required,
            "wanted": self.wanted,
        }


@dataclass(frozen=True)
class Admission:
    """An engine-issued memory grant. A model grant has no request ids; a
    request or batch grant lists exactly the ids of its dispatch. Stay inside
    `limits`; an adapter cannot mint, enlarge or transfer a grant."""

    grant_id: str
    request_ids: Tuple[int, ...]
    limits: MemoryReport

    def validate_for(self, request_ids: Sequence[int]) -> None:
        requested = set(request_ids)
        admitted = set(self.request_ids)
        if (
            not self.grant_id.strip()
            or 0 in requested
            or 0 in admitted
            or len(requested) != len(request_ids)
            or len(admitted) != len(self.request_ids)
            or requested != admitted
        ):
            raise ValueError("managed memory admission has missing, duplicate or foreign ownership")
        self.limits.validate()

    @classmethod
    def from_json(cls, value: Any, what: str = "admission") -> "Admission":
        source = _json.obj(value, what, ("grant_id", "request_ids", "limits"))
        return cls(
            grant_id=_json.string(_json.field(source, "grant_id", what), f"{what} grant_id"),
            request_ids=tuple(
                _json.uint(item, f"{what} request id")
                for item in _json.array(_json.field(source, "request_ids", what), f"{what} request_ids")
            ),
            limits=MemoryReport.from_json(_json.field(source, "limits", what), f"{what} limits"),
        )

    def to_json(self) -> Dict[str, Any]:
        return {
            "grant_id": self.grant_id,
            "request_ids": list(self.request_ids),
            "limits": self.limits.to_json(),
        }
